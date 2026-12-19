from sentence_transformers import SentenceTransformer
from app.config import settings


class EmbeddingModel:

    def __init__(self):
        self.model = SentenceTransformer(
            settings.EMBEDDING_MODEL,
            device="cpu"
        )

    def encode(self, texts: list[str]):
        return self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        ).tolist()


embedding_model = EmbeddingModel()
