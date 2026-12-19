from pathlib import Path
from uuid import uuid4
from app.ingestion import load_document
from app.chunking import split_text
from app.vector_store import add_chunks
from app.config import settings
from app.retrieval import hybrid_search
from app.reranking import rerank
from app.generation import generate_answer

def ingest_file(path: str | Path) -> int:
    source = Path(path)
    text = load_document(source)
    chunks = split_text(text)
    document_id = str(uuid4())
    ids = [str(uuid4()) for _ in chunks]
    metadata = [{'source': source.name, 'document_id': document_id, 'chunk_index': i} for i in range(len(chunks))]
    add_chunks(chunks, metadata, ids)
    return len(chunks)

def answer_question(question: str, use_reranker: bool = True) -> tuple[str, list]:
    docs = hybrid_search(question, settings.retrieval_k)
    if use_reranker and docs:
        docs = rerank(question, docs, settings.rerank_k)
    return generate_answer(question, docs), docs
