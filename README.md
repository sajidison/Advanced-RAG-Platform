# Advanced RAG Platform

A modular Retrieval-Augmented Generation (RAG) application for ingesting documents, retrieving relevant context, reranking results, and generating grounded answers with a local LLM.

> Designed to run on CPU-friendly hardware. The default local generation setup uses Ollama; no dedicated GPU is required.

## Planned architecture

- Document ingestion: PDF, DOCX, TXT, and CSV
- Configurable text chunking
- Sentence Transformer embeddings
- Persistent Chroma vector store
- Hybrid semantic + keyword retrieval
- Reciprocal Rank Fusion
- Optional cross-encoder reranking
- Local answer generation with Ollama
- FastAPI backend and Streamlit interface
- Retrieval evaluation and tests

## Project status

This repository is being reorganized into a package-based structure. See the source folders as they are added.

## Quick start

1. Create and activate a Python virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and configure the local model settings.
4. Start Ollama and pull the configured model.
5. Run the API or Streamlit interface using the commands documented in their respective modules.

## Security

Never commit `.env`, API keys, passwords, or private documents. Keep secrets in local environment variables.

## License

Add a license before redistributing this project.
