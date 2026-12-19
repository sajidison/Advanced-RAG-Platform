from rank_bm25 import BM25Okapi
from app.vector_store import get_vector_store

def semantic_search(query: str, k: int = 8):
    store = get_vector_store()
    if store._collection.count() == 0:
        return []
    return store.similarity_search(query, k=k)

def hybrid_search(query: str, k: int = 8):
    semantic = semantic_search(query, k=max(k * 2, 10))
    if not semantic:
        return []
    # Lightweight keyword score over the same candidate set.
    tokens = query.lower().split()
    corpus = [doc.page_content.lower().split() for doc in semantic]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(tokens)
    ranked = sorted(zip(semantic, scores), key=lambda item: item[1], reverse=True)
    # Reciprocal-rank-style blend keeps semantic order relevant when keyword scores tie.
    semantic_rank = {id(doc): i + 1 for i, doc in enumerate(semantic)}
    fused = sorted(ranked, key=lambda item: 1/(60+semantic_rank[id(item[0])]) + 1/(60+1+max(0, len(ranked)-ranked.index(item))), reverse=True)
    return [doc for doc, _ in fused[:k]]
