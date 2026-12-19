# Advanced RAG Platform

A modular Retrieval-Augmented Generation (RAG) application. Upload documents, retrieve relevant passages with semantic and keyword search, optionally rerank them, and generate answers grounded in retrieved context.

Built around local-first components and CPU-friendly defaults. No dedicated GPU is required, although embedding and reranking models may run slowly on CPU.

## Features

- Ingest PDF, DOCX, TXT, and CSV documents
- Recursive text chunking with configurable size and overlap
- Sentence Transformers embeddings (`all-MiniLM-L6-v2` by default)
- Persistent Chroma vector database
- Semantic retrieval plus BM25 keyword ranking
- Reciprocal Rank Fusion (RRF)
- Optional CrossEncoder reranking
- Local answer generation through Ollama
- FastAPI endpoints and a Streamlit UI
- Recall@K, reciprocal rank, and MRR evaluation helpers
- Basic chunking tests

## Architecture

```text
Documents
   │
   ▼
Ingestion ──► Chunking ──► Embeddings ──► Chroma
                                          │
Question ──► Semantic + BM25 Retrieval ──► RRF
                                          │
                                  CrossEncoder (optional)
                                          │
                                          ▼
                                  Ollama Generation
                                          │
                                          ▼
                                  Answer + Sources
```

## Repository layout

```text
app/             Core RAG pipeline modules
api/             FastAPI application
frontend/        Streamlit interface
evaluation/      Retrieval evaluation metrics
tests/           Unit tests
data/            Local data workspace (not for private uploads in Git)
storage/         Persistent local Chroma database
.env.example     Environment variable template
```

## Requirements

- Python 3.10+
- Ollama installed and running locally
- At least 8 GB RAM recommended; 16 GB is more comfortable

## Setup

```bash
# Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt

# Copy the template, then edit values if needed
# Windows PowerShell: Copy-Item .env.example .env
# macOS/Linux: cp .env.example .env

ollama pull llama3.2:3b
```

## Run the API

```bash
uvicorn api.main:app --reload
```

Open `http://localhost:8000/docs` for the interactive API documentation.

## Run the UI

In a second terminal:

```bash
streamlit run frontend/streamlit_app.py
```

Upload a supported document in the **Add documents** tab, then ask questions in the **Ask a question** tab.

## API examples

Upload a document:

```bash
curl -X POST http://localhost:8000/documents -F "file=@sample.pdf"
```

Ask a question:

```bash
curl -X POST http://localhost:8000/ask \\
  -H "Content-Type: application/json" \\
  -d '{"question":"Summarize the key points","use_reranker":true}'
```

## Evaluate and test

The `evaluation.metrics` module provides Recall@K, reciprocal rank, and mean reciprocal rank helpers. Run tests with:

```bash
pytest -q
```

## Configuration

See `.env.example` for model, storage, chunking, and retrieval settings. The default generation model is `llama3.2:3b` through Ollama. The embedding and reranking models are downloaded by their respective libraries on first use.

## Security

- Never commit `.env`, API keys, passwords, or private documents.
- `.env` is excluded by `.gitignore`; `.env.example` contains non-secret defaults only.
- If a real credential was ever committed, revoke or rotate it. Removing a file in a later commit does not erase it from Git history.

## Current limitations

- The initial hybrid search combines keyword and semantic rankings over the semantic candidate set; it is a practical baseline, not a full independent BM25 index.
- PDF extraction is text-based and does not perform OCR on scanned pages.
- Retrieval evaluation helpers are provided, but no benchmark dataset or measured scores are bundled yet.

## License

No license is currently included. Add one before redistributing this project.
