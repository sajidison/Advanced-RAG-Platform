from functools import lru_cache
from langchain_chroma import Chroma
from app.config import settings
from app.embeddings import get_embeddings

@lru_cache
def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=settings.collection_name,
        persist_directory=settings.chroma_path,
        embedding_function=get_embeddings(),
    )

def add_chunks(texts: list[str], metadatas: list[dict], ids: list[str]) -> None:
    if texts:
        get_vector_store().add_texts(texts=texts, metadatas=metadatas, ids=ids)
