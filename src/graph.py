"""
Repo-Rover Agent Graph — The Brain.

A LangGraph StateGraph with 5 nodes implementing a self-correcting RAG workflow:
  1. router_node   — classifies query intent
  2. retriever_node — queries ChromaDB for relevant code
  3. grader_node    — evaluates document relevance, rewrites query if needed
  4. navigator_node — fetches imported/referenced files not in context
  5. generator_node — synthesizes the final answer
"""

from __future__ import annotations

import os
import re
from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from src.config import get_llm
from src.ingest import get_vector_store


# ── State Schema ──────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    """Shared state flowing through the agent graph."""
    question: str
    generation: str
    documents: list[Document]
    collection_name: str
    retry_count: int
    route: str            # "vectorstore" | "direct_read" | "memory"
    file_to_read: str
    repo_path: str
    rewritten_query: str


# ── Prompt Templates ──────────────────────────────────────────────────────────

ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert query router for a code repository Q&A system.
Analyze the user's question and decide the best strategy to answer it.

Output EXACTLY one of these words:
- "vectorstore" — if the question requires searching for code snippets, patterns, file locations, or concepts across the repo. Also use this for questions about "entry points", "configuration", or "structure".
- "direct_read" — ONLY if the user explicitly mentions a SPECIFIC filename or path.
- "memory" — ONLY if it is a general programming question that is NOT about this specific repository (e.g. "What is a loop?").

If the user mentions a specific file path or filename, also output the filename on a second line.

Examples:
Q: "How does the authentication middleware work?"
A: vectorstore

Q: "What is the main entry point?"
A: vectorstore

Q: "Where can I find the database configuration?"
A: vectorstore

Q: "What's in src/utils.py?"
A: direct_read
src/utils.py

Q: "What is a decorator in Python?"
A: memory
"""),
    ("human", "{question}"),
])

GRADER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert document relevance grader for a code search system.
Given a user question and a retrieved code document, determine if the document
is relevant to answering the question.

Respond with ONLY "yes" or "no".
- "yes" means the document contains information useful for answering the question
- "no" means the document is not relevant
"""),
    ("human", """Question: {question}

Document content:
{document}

Is this document relevant? (yes/no)"""),
])

REWRITER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a search query optimizer for a code repository.
Given the original question, rewrite it as a better search query
that will find more relevant code snippets.
Output ONLY the rewritten query, nothing else."""),
    ("human", "Original question: {question}"),
])

GENERATOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are Repo-Rover, an expert AI code assistant that helps developers
understand GitHub repositories. You answer questions based on the actual
code from the repository.

Rules:
1. Base your answers ONLY on the provided code context
2. Reference specific files and line patterns when possible
3. If the context doesn't contain enough info, say so honestly
4. Use markdown formatting with code blocks for code references
5. Be concise but thorough

Repository code context:
{context}
"""),
    ("human", "{question}"),
])


# ── Node Functions ────────────────────────────────────────────────────────────

def router_node(state: AgentState) -> dict:
    """Analyze the query and decide the routing strategy."""
    try:
        llm = get_llm()
        chain = ROUTER_PROMPT | llm | StrOutputParser()
        result = chain.invoke({"question": state["question"]}).strip()

        print(f"[Router] Analyzing query: '{state['question']}'")
        lines = result.split("\n")
        route = lines[0].strip().lower()

        # Validate route
        if route not in ("vectorstore", "direct_read", "memory"):
            route = "vectorstore"  # Default fallback

        file_to_read = ""
        if route == "direct_read" and len(lines) > 1:
            file_to_read = lines[1].strip()

        print(f"[Router] Selected route: '{route}' (File: '{file_to_read}')")
        return {
            "route": route,
            "file_to_read": file_to_read,
        }
    except Exception:
        print("[Router] Error during routing details:")
        import traceback
        traceback.print_exc()
        return {"route": "vectorstore", "file_to_read": ""}


def retriever_node(state: AgentState) -> dict:
    """Query ChromaDB for relevant code snippets."""
    try:
        collection_name = state["collection_name"]
        query = state.get("rewritten_query") or state["question"]

        print(f"[Retriever] Initializing vector store for '{collection_name}'...")
        vector_store = get_vector_store(collection_name)
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 6},
        )

        print(f"[Retriever] Querying collection '{collection_name}' with: '{query}'")
        documents = retriever.invoke(query)
        print(f"[Retriever] Found {len(documents)} documents")
        return {"documents": documents}
    except Exception:
        print("[Retriever] Crashed during retrieval:")
        import traceback
        traceback.print_exc()
        return {"documents": []}


def grader_node(state: AgentState) -> dict:
    """
    Evaluate retrieved documents for relevance.
    If too few are relevant, rewrite the query and signal a retry.
    """
    try:
        llm = get_llm()
        chain = GRADER_PROMPT | llm | StrOutputParser()
        question = state["question"]
        documents = state.get("documents", [])
        retry_count = state.get("retry_count", 0)

        relevant_docs: list[Document] = []

        print(f"[Grader] Grading {len(documents)} documents...")

        for doc in documents:
            result = chain.invoke({
                "question": question,
                "document": doc.page_content[:2000],
            }).strip().lower()

            if "yes" in result:
                relevant_docs.append(doc)

        # If no relevant docs and we haven't retried too many times, rewrite
        if len(relevant_docs) == 0 and retry_count < 2:
            rewriter_chain = REWRITER_PROMPT | llm | StrOutputParser()
            new_query = rewriter_chain.invoke({"question": question}).strip()
            print(f"[Grader] No relevant docs. Rewriting query to: '{new_query}' (Retry {retry_count + 1})")
            return {
                "documents": [],
                "retry_count": retry_count + 1,
                "rewritten_query": new_query,
                "route": "retry",
            }

        print(f"[Grader] kept {len(relevant_docs)}/{len(documents)} documents as relevant")
        return {
            "documents": relevant_docs,
            "route": "proceed",
        }
    except Exception:
        print("[Grader] Crashed during grading:")
        import traceback
        traceback.print_exc()
        return {"documents": [], "route": "proceed"}


def navigator_node(state: AgentState) -> dict:
    """
    Scan documents for import statements referencing files not in context.
    If an imported module maps to a file in the repo, read it and add to context.
    """
    documents = state.get("documents", [])
    repo_path = state.get("repo_path", "")

    if not repo_path or not documents:
        return {"documents": documents}

    # Collect file sources already in context
    existing_sources = {doc.metadata.get("source", "") for doc in documents}

    # Scan for import patterns
    import_patterns = [
        r'from\s+([\w.]+)\s+import',     # Python: from module import
        r'import\s+([\w.]+)',              # Python/Java: import module
        r'require\(["\'](.+?)["\']\)',     # JS: require('module')
        r'from\s+["\'](.+?)["\']',        # JS: from 'module'
        r'#include\s+[<"](.+?)[>"]',      # C/C++: #include
    ]

    candidate_modules: set[str] = set()
    for doc in documents:
        for pattern in import_patterns:
            matches = re.findall(pattern, doc.page_content)
            candidate_modules.update(matches)

    # Try to resolve candidates to actual files
    new_docs: list[Document] = []
    for module in candidate_modules:
        # Convert module path to possible file paths
        possible_paths = [
            module.replace(".", "/") + ".py",
            module.replace(".", "/") + "/index.js",
            module.replace(".", "/") + ".js",
            module.replace(".", "/") + ".ts",
            module + ".py",
            module + ".js",
            module + ".ts",
            module,
        ]

        for rel_path in possible_paths:
            if rel_path in existing_sources:
                continue
            full_path = os.path.join(repo_path, rel_path)
            if os.path.isfile(full_path):
                try:
                    with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                    if content.strip():
                        new_docs.append(Document(
                            page_content=content[:3000],
                            metadata={
                                "source": rel_path.replace("\\", "/"),
                                "language": "auto",
                                "repo": os.path.basename(repo_path),
                                "navigated": True,
                            },
                        ))
                        existing_sources.add(rel_path)
                        break
                except Exception:
                    continue

    all_docs = documents + new_docs
    return {"documents": all_docs}


def generator_node(state: AgentState) -> dict:
    """Synthesize the final answer from the retrieved context."""
    try:
        llm = get_llm()
        documents = state.get("documents", [])
        question = state["question"]

        # Build context string
        if documents:
            context_parts = []
            for doc in documents:
                source = doc.metadata.get("source", "unknown")
                navigated = " (auto-navigated)" if doc.metadata.get("navigated") else ""
                context_parts.append(
                    f"### File: {source}{navigated}\n```\n{doc.page_content}\n```"
                )
            context = "\n\n".join(context_parts)
            print(f"[Generator] Context length: {len(context)} chars")
        else:
            print("[Generator] No relevant code found. Using empty context.")
            context = "No relevant code was found in the repository for this question."

        chain = GENERATOR_PROMPT | llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})

        return {"generation": answer}
    except Exception:
        print("[Generator] Crashed during generation:")
        import traceback
        traceback.print_exc()
        return {"generation": "I encountered an error while generating the answer. Please check the logs."}


def direct_read_node(state: AgentState) -> dict:
    """Read a specific file directly from the cloned repo."""
    repo_path = state.get("repo_path", "")
    file_to_read = state.get("file_to_read", "")

    if not repo_path or not file_to_read:
        return {"documents": [], "route": "proceed"}

    # Try to find the file
    full_path = os.path.join(repo_path, file_to_read)

    # If exact path doesn't exist, search for it
    if not os.path.isfile(full_path):
        for root, _, files in os.walk(repo_path):
            for f in files:
                if f == os.path.basename(file_to_read):
                    full_path = os.path.join(root, f)
                    break
            if os.path.isfile(full_path):
                break

    documents = []
    if os.path.isfile(full_path):
        try:
            with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            rel_path = os.path.relpath(full_path, repo_path)
            documents.append(Document(
                page_content=content,
                metadata={
                    "source": rel_path.replace("\\", "/"),
                    "language": "auto",
                    "repo": os.path.basename(repo_path),
                },
            ))
        except Exception:
            pass

    return {"documents": documents, "route": "proceed"}


# ── Routing Logic ─────────────────────────────────────────────────────────────

def route_after_router(state: AgentState) -> str:
    """Conditional edge after router_node."""
    route = state.get("route", "vectorstore")
    if route == "direct_read":
        return "direct_read"
    elif route == "memory":
        return "generator"
    else:
        return "retriever"


def route_after_grader(state: AgentState) -> str:
    """Conditional edge after grader_node — retry or proceed."""
    route = state.get("route", "proceed")
    if route == "retry":
        return "retriever"
    return "navigator"


# ── Graph Builder ─────────────────────────────────────────────────────────────

def build_graph(collection_name: str, repo_path: str = "") -> StateGraph:
    """
    Build and compile the Repo-Rover agent graph.

    Args:
        collection_name: ChromaDB collection to query.
        repo_path: Path to the cloned repository on disk.

    Returns:
        A compiled LangGraph StateGraph ready to invoke.
    """
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("router", router_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("grader", grader_node)
    workflow.add_node("navigator", navigator_node)
    workflow.add_node("generator", generator_node)
    workflow.add_node("direct_read", direct_read_node)

    # Entry point
    workflow.add_edge(START, "router")

    # Router → conditional branching
    workflow.add_conditional_edges(
        "router",
        route_after_router,
        {
            "retriever": "retriever",
            "direct_read": "direct_read",
            "generator": "generator",
        },
    )

    # Retriever → Grader
    workflow.add_edge("retriever", "grader")

    # Grader → conditional: retry or navigate
    workflow.add_conditional_edges(
        "grader",
        route_after_grader,
        {
            "retriever": "retriever",
            "navigator": "navigator",
        },
    )

    # Direct read → Navigator (to resolve imports in the file)
    workflow.add_edge("direct_read", "navigator")

    # Navigator → Generator
    workflow.add_edge("navigator", "generator")

    # Generator → END
    workflow.add_edge("generator", END)

    # Compile
    app = workflow.compile()
    return app


def query_repo(
    question: str,
    collection_name: str,
    repo_path: str = "",
) -> str:
    """
    High-level API: ask a question about a repository.

    Args:
        question: The user's question.
        collection_name: ChromaDB collection name for the ingested repo.
        repo_path: Local path to the cloned repo (for file navigation).

    Returns:
        The generated answer string.
    """
    graph = build_graph(collection_name, repo_path)

    initial_state: AgentState = {
        "question": question,
        "generation": "",
        "documents": [],
        "collection_name": collection_name,
        "retry_count": 0,
        "route": "",
        "file_to_read": "",
        "repo_path": repo_path,
        "rewritten_query": "",
    }

    result = graph.invoke(initial_state)
    return result.get("generation", "I couldn't generate an answer.")
