# Multi-PDF Conversational RAG Chatbot
### Streamlit + Redis + LangGraph + ChromaDB + Ollama

A production-ready Retrieval-Augmented Generation (RAG) chatbot with **persistent sessions via Redis** and a **Streamlit UI** — rebuilt from the [Vids10/Rag_ChatBot_Eval](https://github.com/Vids10/Rag_ChatBot_Eval) reference project.

---

## Features

| Feature | Detail |
|---|---|
| **Multi-PDF Upload** | Upload multiple PDFs at once; chunks accumulate in Chroma |
| **Persistent Vector Store** | Chroma persisted to `data/chroma/` — survives restarts |
| **Redis Sessions** | Chat history stored in Redis with 24h TTL; falls back to in-memory |
| **LangGraph Pipeline** | `history → rewrite → retrieve (MMR) → rerank (CrossEncoder) → generate` |
| **Inline Citations** | `[Source X]` markers linked to expandable source detail cards |
| **Session Management** | New chat, switch session, clear history from sidebar |
| **Evaluation** | RAGAS + DeepEval tab built into the UI |
| **Docker Compose** | One command spins up Redis + Streamlit app |

---

## Architecture

```
app.py (Streamlit)
│
├── backend/
│   ├── pdf_loader.py       # PyPDFLoader
│   ├── chunker.py          # RecursiveCharacterTextSplitter (500/100)
│   ├── embeddings.py       # HuggingFace all-MiniLM-L6-v2
│   ├── vector_store.py     # Chroma (persistent on disk)
│   ├── retriever.py        # MMR retriever (k=10, fetch_k=30)
│   ├── reranker.py         # CrossEncoder ms-marco-MiniLM-L-6-v2
│   ├── rerank_utils.py     # Reranking helper (attaches scores)
│   ├── prompt_builder.py   # RAG prompt with citation instructions
│   ├── graph_state.py      # LangGraph TypedDict state
│   ├── graph_nodes.py      # history / rewrite / retrieve / rerank / generate
│   ├── graph_builder.py    # StateGraph wiring
│   ├── llm.py              # Ollama (local or cloud via OLLAMA_API_KEY)
│   ├── redis_session.py    # Redis-backed session manager
│   └── run_evaluation.py   # CLI evaluation runner
│
├── data/
│   ├── uploads/            # Uploaded PDFs
│   └── chroma/             # Persisted Chroma vector store
│
├── evaluation_dataset.json # 10 Q&A pairs for RAG evaluation
├── docker-compose.yml      # Redis + App
├── Dockerfile
└── requirements.txt
```

---

## Quick Start

### Option A — Local (no Docker)

```bash
# 1. Start Redis (Windows: use the MSI installer or WSL)
#    https://github.com/tporadowski/redis/releases
redis-server

# 2. Install dependencies
cd Rag_Bot_Streamlit
pip install -r requirements.txt

# 3. Configure environment
copy .env .env.local   # edit OLLAMA_API_KEY if using Ollama Cloud

# 4. Start Ollama locally (if not using cloud)
ollama pull gemma4:31b
ollama serve

# 5. Run the app
streamlit run app.py
```

Open **http://localhost:8501**

### Option B — Docker Compose (recommended)

```bash
cd Rag_Bot_Streamlit

# Edit .env to set OLLAMA_API_KEY (or leave blank for local Ollama)
docker-compose up --build
```

Open **http://localhost:8501**

> **Note:** When using Docker Compose, Ollama must be accessible from within the container.
> Set `OLLAMA_API_KEY` to use Ollama Cloud, or point the `base_url` in `llm.py`
> to `http://host.docker.internal:11434` for local Ollama.

---

## Usage

1. **Upload PDFs** — drag-and-drop in the sidebar, then click **Process PDFs**
2. **Ask questions** — type in the chat input at the bottom
3. **View sources** — click the expandable **Sources** panel under each answer
4. **Switch sessions** — use "New Chat" or pick a previous session from the sidebar
5. **Run evaluation** — click **Open Evaluation Page** in the sidebar, upload a PDF, click **Run Evaluation**

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_API_KEY` | _(empty)_ | Ollama Cloud API key; leave blank for local |
| `REDIS_HOST` | `localhost` | Redis server hostname |
| `REDIS_PORT` | `6379` | Redis port |
| `REDIS_DB` | `0` | Redis database index |
| `REDIS_PASSWORD` | _(empty)_ | Redis password (if set) |
| `SESSION_TTL_SECONDS` | `86400` | Chat session expiry (24 h) |

---

## Evaluation Results (reference)

| Metric | RAGAS | DeepEval |
|---|---|---|
| Faithfulness | 1.00 | 1.00 |
| Answer Relevancy | 0.91 | 0.82 |
| Context Precision | 0.63 | — |
| Context Recall | 0.75 | — |
| Hallucination | — | 0.06 |
