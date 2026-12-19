import uuid
from pathlib import Path

from app.ingestion import load_document
from app.chunking import split_text
from app.vector_store import add_documents
from app.retrieval import hybrid_search
from app.generation import generate_answer


def ingest_file(file_path: str):

    text = load_document(file_path)
    chunks = split_text(text)

    filename = Path(file_path).name
    document_id = str(uuid.uuid4())

    ids = [
        f"{document_id}_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "document_id": document_id,
            "filename": filename,
            "chunk_id": ids[i]
        }
        for i in range(len(chunks))
    ]

    add_documents(chunks, metadatas, ids)

    return {
        "document_id": document_id,
        "filename": filename,
        "chunks_created": len(chunks)
    }


def ask_question(query: str):

    contexts = hybrid_search(query)

    answer = generate_answer(query, contexts)

    return {
        "question": query,
        "answer": answer,
        "sources": contexts
    }
