from vector_math import cosine_similarity
from fastembed import TextEmbedding
from embedding import embed_query

def rank_embeddings(
    query_vector: list[float],
    records: list[dict],
    top_k: int = 3
) -> list[dict]:

    if top_k <= 0 or not records:
        return []

    results = []

    for record in records:
        score = cosine_similarity(query_vector, record["embedding"])

        result = {
            **record,
            "score": score
        }

        results.append(result)

    results.sort(key=lambda x: x["score"], reverse=True)

    return results[:top_k]

def semantic_retrieve(
    query: str,
    records: list[dict],
    model: TextEmbedding,
    top_k: int = 3
) -> list[dict]:

    if not query.strip() or top_k <= 0 or not records:
        return []

    query_vector = embed_query(query, model)

    return rank_embeddings(query_vector, records, top_k)