from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')
    ollama_base_url: str = 'http://localhost:11434'
    ollama_model: str = 'llama3.2:3b'
    embedding_model: str = 'sentence-transformers/all-MiniLM-L6-v2'
    reranker_model: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
    chroma_path: str = './storage/chroma'
    collection_name: str = 'knowledge_base'
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_k: int = 8
    rerank_k: int = 4

@lru_cache
def get_settings() -> Settings:
    return Settings()

settings = get_settings()
