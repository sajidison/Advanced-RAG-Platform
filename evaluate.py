def recall_at_k(retrieved_ids, relevant_ids, k=5):

    if not relevant_ids:
        return 0.0

    retrieved = set(retrieved_ids[:k])
    relevant = set(relevant_ids)

    return len(retrieved & relevant) / len(relevant)


def reciprocal_rank(retrieved_ids, relevant_ids):

    relevant = set(relevant_ids)

    for rank, doc_id in enumerate(retrieved_ids, start=1):

        if doc_id in relevant:
            return 1 / rank

    return 0.0


def mean_reciprocal_rank(results):

    if not results:
        return 0.0

    scores = [
        reciprocal_rank(
            item["retrieved_ids"],
            item["relevant_ids"]
        )
        for item in results
    ]

    return sum(scores) / len(scores)
