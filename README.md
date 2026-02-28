# 🚀 Repo-Rover

> **Chat with any GitHub repository using AI.**

Repo-Rover is a local-first, RAG-based AI agent that lets developers have natural conversations with any GitHub codebase. It clones a repo, processes the code into embeddings, and answers complex questions about architecture, logic, and dependencies using an intelligent graph-based agentic workflow.

---

## ✨ Features

- 🧠 **Agentic RAG Workflow** — Not a simple retrieval chain. A 6-node LangGraph `StateGraph` with self-correction loops
- 🔄 **Self-Correcting Retrieval** — Automatically rewrites search queries when results aren't relevant
- 🧭 **Code Navigation** — Follows `import` statements to fetch referenced files automatically
- 🏠 **Local-First** — Runs entirely on your machine with Ollama (DeepSeek-R1)
- 🐳 **Docker Ready** — Single `docker compose up` to launch everything
- ☁️ **Cloud Fallback** — Optional OpenAI or Google Gemini support via environment config
- 💬 **Chat UI** — Beautiful web interface powered by Chainlit
- 📦 **Persistent Storage** — ChromaDB stores embeddings locally, so re-ingestion isn't needed

---

## 🏗️ Architecture

```mermaid
graph TD
    A[User Query] --> B[🔀 Router Node]
    B -->|Semantic Search| C[🔍 Retriever Node]
    B -->|Specific File| F[📄 Direct Read]
    B -->|General Q| E[✍️ Generator Node]
    C --> D[⚖️ Grader Node]
    D -->|Not Relevant| C
    D -->|Relevant| G[🧭 Navigator Node]
    F --> G
    G --> E
    E --> H[💬 Answer]
```

### Nodes

| Node | Role |
|------|------|
| **Router** | Classifies intent → vector search, direct file read, or LLM memory |
| **Retriever** | Queries ChromaDB for semantically similar code chunks |
| **Grader** | Evaluates retrieved docs for relevance; rewrites query if poor results (up to 2 retries) |
| **Direct Read** | Reads a specific file by path when the user names a file explicitly |
| **Navigator** | Follows `import`/`require` statements to fetch referenced files not in context |
| **Generator** | Synthesizes the final answer with full code context |

---

## 📋 Prerequisites

- **Docker & Docker Compose** (recommended), **OR**
- **Python 3.11+** + **Git** + **Ollama**

---

## 🚀 Quick Start

### Option A: Docker (Recommended)

```bash
git clone https://github.com/your-username/repo-rover.git
cd repo-rover
docker compose up --build
```

That's it! Open **http://localhost:8000** and start chatting.

The Docker setup will:
- Connect to your existing Ollama container
- Launch the Repo-Rover chat UI on port 8000

### Option B: Manual Setup

```bash
# 1. Clone & setup
git clone https://github.com/your-username/repo-rover.git
cd repo-rover
python -m venv venv && venv\Scripts\activate  # or source venv/bin/activate
pip install -r requirements.txt

# 2. Install Ollama & pull models
ollama pull deepseek-r1:8b
ollama pull nomic-embed-text

# 3. Configure & run
cp .env.example .env
chainlit run app.py -w
```

Open **http://localhost:8000** in your browser.

### Chat with a repo!

1. Paste a GitHub URL (e.g., `https://github.com/expressjs/express`)
2. Wait for ingestion to complete
3. Ask questions like:
   - *"What is the main entry point of this project?"*
   - *"How does the middleware pipeline work?"*
   - *"Explain the routing architecture"*
   - *"What are the main dependencies?"*

---

## ⚙️ Configuration

All settings are managed via `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `ollama` | `ollama` (local), `openai`, or `gemini` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API URL (use `http://ollama:11434` in Docker) |
| `OLLAMA_MODEL` | `deepseek-r1:8b` | Ollama model for chat |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Ollama model for embeddings |
| `OPENAI_API_KEY` | — | Required if `LLM_PROVIDER=openai` |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `GEMINI_API_KEY` | — | Required if `LLM_PROVIDER=gemini` |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Google Gemini model name |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage path |
| `REPOS_DIR` | `./repos` | Cloned repositories storage |
| `CHUNK_SIZE` | `1500` | Code chunk size (characters) |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |

---

## 📁 Project Structure

```
repo-rover/
├── app.py                 # Chainlit chat interface (entry point)
├── src/
│   ├── __init__.py
│   ├── config.py          # Centralized configuration & LLM factories
│   ├── ingest.py          # Clone, parse, chunk, embed pipeline
│   └── graph.py           # LangGraph agent with 5 nodes
├── .chainlit/
│   └── config.toml        # Chainlit UI configuration
├── Dockerfile             # App container image
├── docker-compose.yml     # Full stack: Ollama + Repo-Rover
├── .dockerignore
├── .env.example           # Environment template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Orchestration | LangGraph (stateful, cyclic agent workflows) |
| LLM Interface | LangChain + Ollama (local) / OpenAI (cloud) |
| Vector Store | ChromaDB (persistent, local) |
| Chat UI | Chainlit |
| Git Tools | GitPython |
| Language | Python 3.11+ |

---

## 📝 License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">
  Built with ❤️ using LangGraph, Ollama, and ChromaDB
</p>
