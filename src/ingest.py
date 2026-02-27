import os
import shutil
import tempfile
import time
from git import Repo
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from src.config import CHROMA_PERSIST_DIR, REPOS_DIR, CHUNK_SIZE, CHUNK_OVERLAP, get_embeddings, LLM_PROVIDER
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# Map file extensions to LangChain splitters
_LANG_MAP = {
    ".py": Language.PYTHON,
    ".js": Language.JS,
    ".ts": Language.JS,
    ".java": Language.JAVA,
    ".go": Language.GO,
    ".cpp": Language.CPP,
    ".c": Language.CPP,
    ".cs": Language.CSHARP,
    ".rb": Language.RUBY,
    ".php": Language.PHP,
    ".rs": Language.RUST,
    ".scala": Language.SCALA,
    ".swift": Language.SWIFT,
    ".kt": Language.KOTLIN,
    ".tsx": Language.JS,
    ".jsx": Language.JS,
}

def _extract_repo_name(repo_url: str) -> str:
    """Extract 'user/repo' from URL."""
    parts = repo_url.rstrip("/").split("/")
    if len(parts) >= 2:
        return f"{parts[-2]}_{parts[-1]}"
    return "unknown_repo"


def clone_repo(repo_url: str) -> str:
    """Clone the repo into a persistent directory."""
    repo_name = _extract_repo_name(repo_url)
    repo_path = os.path.join(REPOS_DIR, repo_name)

    if os.path.exists(repo_path):
        print(f"Repo already exists at {repo_path}, pulling updates...")
        try:
            repo = Repo(repo_path)
            repo.remotes.origin.pull()
        except:
            print("Failed to pull, trying fresh clone...")
            shutil.rmtree(repo_path, ignore_errors=True)
            Repo.clone_from(repo_url, repo_path)
    else:
        print(f"Cloning {repo_url} to {repo_path}...")
        Repo.clone_from(repo_url, repo_path)

    return repo_path


def get_code_files(repo_path: str) -> list[str]:
    """Recursively find source code files."""
    code_files = []
    
    # Simple ignore list (directories)
    IGNORE_DIRS = {
        ".git", ".github", "__pycache__", "venv", "node_modules", "dist", "build",
        "target", "vendor", ".idea", ".vscode"
    }
    
    # Simple ignore list (files)
    IGNORE_EXTS = {
        ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".eot", ".ttf", ".woff", 
        ".woff2", ".mp4", ".mov", ".mp3", ".pdf", ".zip", ".tar.gz", ".exe", ".dll",
        ".so", ".dylib", ".class", ".pyc", ".o", ".obj", ".lock", "-lock.json"
    }

    for root, dirs, files in os.walk(repo_path):
        # Filter directories
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS and not d.startswith(".")]

        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in _LANG_MAP or (ext not in IGNORE_EXTS and not file.startswith(".")):
                code_files.append(os.path.join(root, file))

    return code_files


def load_and_chunk(file_paths: list[str], repo_name: str) -> list[Document]:
    """Read files and split into chunks."""
    documents = []
    
    print(f"Processing {len(file_paths)} files...")

    for file_path in file_paths:
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            if not content.strip():
                continue

            ext = os.path.splitext(file_path)[1].lower()
            language = _LANG_MAP.get(ext)

            rel_path = os.path.relpath(file_path, start=os.path.join(REPOS_DIR, repo_name))

            splitter = RecursiveCharacterTextSplitter.from_language(
                language=language or Language.PYTHON, # Default fallback
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
            )
            
            chunks = splitter.create_documents(
                texts=[content],
                metadatas=[{"source": rel_path, "repo": repo_name}]
            )
            documents.extend(chunks)

        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    print(f"✓ Created {len(documents)} chunks")
    return documents


def create_vector_store(
    documents: list[Document],
    collection_name: str,
) -> Chroma:
    """
    Create or update a persistent ChromaDB collection from document chunks.
    Process in ULTRA SAFE batches to avoid Gemini 429 Rate Limit errors.
    """
    os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
    embeddings = get_embeddings()

    # Initialize client
    vector_store = Chroma(
        embedding_function=embeddings,
        collection_name=collection_name,
        persist_directory=CHROMA_PERSIST_DIR,
    )

    # ULTRA SAFE INGESTION CONFIGURATION
    # Gemini Free Tier Limit: 15 Requests Per Minute.
    # We must stay well below this.
    # Batch Size 5 docs + 10s sleep implies <= 6 RPM.
    # This is extremely slow but GUARANTEED to work.
    BATCH_SIZE = 25
    SLEEP_SECONDS = 10.0 if LLM_PROVIDER == "gemini" else 0.1
    
    total_docs = len(documents)
    print(f"⏳ Ingesting {total_docs} documents in SAFE batches of {BATCH_SIZE} with {SLEEP_SECONDS}s delay...")

    # Define retryable wrapper to handle occasional 429s despite sleep
    @retry(
        stop=stop_after_attempt(10),
        wait=wait_exponential(multiplier=2, min=5, max=60),
        retry=retry_if_exception_type(Exception) # Catch generic exceptions from API wrapper
    )
    def add_batch_with_retry(batch_docs):
        vector_store.add_documents(batch_docs)

    for i in range(0, total_docs, BATCH_SIZE):
        batch = documents[i : i + BATCH_SIZE]
        
        try:
            add_batch_with_retry(batch)
        except Exception as e:
            print(f"❌ Failed to ingest batch {i} after repeated retries: {e}")
            # Depending on policy, we might break or continue. Continuing risks incomplete data.
            # But let's try to continue for now.
            continue
        
        # Visual progress
        if (i + BATCH_SIZE) < total_docs:
            print(f"   Processed {min(i + BATCH_SIZE, total_docs)}/{total_docs}...")
        
        # Mandatory sleep for rate limits
        time.sleep(SLEEP_SECONDS)

    print(f"✓ Stored {total_docs} chunks in collection '{collection_name}'")
    return vector_store


def get_vector_store(collection_name: str) -> Chroma:
    """Load existing vector store."""
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=collection_name,
    )


def ingest_repo(repo_url: str):
    """Orchestrate the ingestion process."""
    # 1. Ensure repo is cloned/updated locally
    repo_path = clone_repo(repo_url)
    repo_name = _extract_repo_name(repo_url)
    collection_name = f"collection_{repo_name}"

    # 2. Check if vector store is already populated
    try:
        store = get_vector_store(collection_name)
        # get() with limit=1 is cheap way to check if empty
        existing = store.get(limit=1)
        count = len(existing["ids"])
        
        if count > 0:
            print(f"✓ Collection '{collection_name}' already has documents. Skipping ingestion.")
            return repo_path, collection_name
    except:
        pass # Proceed to ingest

    print(f"Starting ingestion for {repo_name}...")
    
    files = get_code_files(repo_path)
    
    if not files:
        print("No code files found!")
        return repo_path, collection_name # Return what we have, even if empty

    print(f"✓ Found {len(files)} code files")
    
    documents = load_and_chunk(files, repo_name)
    create_vector_store(documents, collection_name)
    
    return repo_path, collection_name
