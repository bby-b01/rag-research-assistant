def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int
) -> float:
    if k <= 0:
        raise ValueError("K value cannot be less than or equal to zero")
    
    top_k_ids = retrieved_ids[:k]

    retrieved_set = set(top_k_ids)

    matches = retrieved_set & relevant_ids

    return len(matches) / k

def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int
) -> float:
    if k <= 0:
        raise ValueError("K value must be greater than zero")

    if not relevant_ids:
        raise ValueError("No relevant IDs found")

    top_k_ids = retrieved_ids[:k]

    retrieved_set = set(top_k_ids)

    matches = retrieved_set & relevant_ids

    return len(matches) / len(relevant_ids)

def reciprocal_rank_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int
) -> float:
    if k <= 0:
        raise ValueError("K value must be greater than zero")

    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0

    