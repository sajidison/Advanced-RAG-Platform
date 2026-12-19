from rank_bm25 import BM25Okapi
from app.vector_store import get_vector_store


def semantic_search(query: str, k: int = 8):
    store = get_vector_store()
    if store._collection.count() == 0:
        return []
    return store.similarity_search(query, k=k)


def hybrid_search(query: str, k: int = 8):
    candidates = semantic_search(query, k=max(k * 3, 20))
    if not candidates:
        return []

    tokens = query.lower().split()
    corpus = [doc.page_content.lower().split() for doc in candidates]
    bm25 = BM25Okapi(corpus)
    bm25_scores = bm25.get_scores(tokens)
    bm25_order = sorted(range(len(candidates)), key=lambda i: bm25_scores[i], reverse=True)

    # Reciprocal Rank Fusion combines semantic and keyword rankings.
    rrf_scores = {}
    for rank, index in enumerate(range(len(candidates)), start=1):
        rrf_scores[index] = rrf_scores.get(index, 0.0) + 1.0 / (60 + rank)
    for rank, index in enumerate(bm25_order, start=1):
        rrf_scores[index] = rrf_scores.get(index, 0.0) + 1.0 / (60 + rank)

    ordered_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
    return [candidates[i] for i in ordered_indices[:k]]
