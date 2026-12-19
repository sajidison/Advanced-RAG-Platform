from sentence_transformers import CrossEncoder

# Optional: heavier than the embedding model.
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:

    def __init__(self):
        self.model = CrossEncoder(
            RERANKER_MODEL,
            device="cpu"
        )

    def rerank(self, query: str, documents: list[dict], top_k=5):

        if not documents:
            return []

        pairs = [
            (query, document["text"])
            for document in documents
        ]

        scores = self.model.predict(pairs)

        ranked = sorted(
            zip(documents, scores),
            key=lambda item: item[1],
            reverse=True
        )

        return [
            {**document, "rerank_score": float(score)}
            for document, score in ranked[:top_k]
        ]
