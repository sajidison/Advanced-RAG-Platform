from rank_bm25 import BM25Okapi

from app.config import settings
from app.vector_store import semantic_search, collection


def reciprocal_rank_fusion(
    result_lists: list[list[dict]],
    k: int = 60
):
    scores = {}
    documents = {}

    for results in result_lists:
        for rank, item in enumerate(results, start=1):

            doc_id = item["metadata"]["chunk_id"]

            scores[doc_id] = (
                scores.get(doc_id, 0) + 1 / (k + rank)
            )

            documents[doc_id] = item

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        {**documents[doc_id], "rrf_score": score}
        for doc_id, score in ranked
    ]


def hybrid_search(query: str, top_k: int = 5):

    semantic_results = semantic_search(
        query,
        settings.RETRIEVAL_CANDIDATES
    )

    stored = collection.get(include=["documents", "metadatas"])

    documents = stored["documents"] or []
    metadatas = stored["metadatas"] or []

    if not documents:
        return semantic_results[:top_k]

    tokenized_corpus = [
        doc.lower().split()
        for doc in documents
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    scores = bm25.get_scores(query.lower().split())

    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:settings.RETRIEVAL_CANDIDATES]

    bm25_results = [
        {
            "text": documents[i],
            "metadata": metadatas[i],
            "score": float(scores[i])
        }
        for i in top_indices
    ]

    combined = reciprocal_rank_fusion(
        [semantic_results, bm25_results]
    )

    return combined[:top_k]
