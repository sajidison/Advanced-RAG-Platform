from functools import lru_cache
from sentence_transformers import CrossEncoder
from app.config import settings

@lru_cache
def get_reranker() -> CrossEncoder:
    return CrossEncoder(settings.reranker_model, device='cpu')

def rerank(query: str, documents: list, top_k: int = 4) -> list:
    if not documents:
        return []
    pairs = [(query, doc.page_content) for doc in documents]
    scores = get_reranker().predict(pairs)
    return [doc for _, doc in sorted(zip(scores, documents), key=lambda item: item[0], reverse=True)[:top_k]]
