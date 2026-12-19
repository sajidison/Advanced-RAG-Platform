from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    OLLAMA_MODEL: str = "llama3.2:3b"
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    CHUNK_SIZE: int = 700
    CHUNK_OVERLAP: int = 120

    VECTOR_DB_PATH: str = "data/chroma_db"
    COLLECTION_NAME: str = "documents"

    TOP_K: int = 5
    RETRIEVAL_CANDIDATES: int = 10

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )


settings = Settings()
