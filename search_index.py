from pathlib import Path

from embedding import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSIONS,
    create_embedding_model,
    embed_query
)
from vector_index import VectorIndex


def main():
    path = Path("indexes/engineering.json")

    if not path.is_file():
        print("Index not found. Run build_index.py first.")
        return

    index = VectorIndex.load(path)

    index.validate_compatibility(
        EMBEDDING_MODEL_NAME,
        EMBEDDING_DIMENSIONS
    )

    print("Loaded chunks:", len(index))

    query = input("Question: ").strip()

    if not query:
        print("Query cannot be empty.")
        return

    document_id = input(
        "Filter document ID (Enter for all): "
    ).strip()

    filters = {"id": document_id} if document_id else None

    model = create_embedding_model()
    query_vector = embed_query(query, model)

    results = index.search(
        query_vector, top_k=3, filters=filters
    )

    if not results:
        print("No matching chunks found.")
        return

    for result in results:
        print()
        print("Chunk ID:", result["chunk_id"])
        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Score:", round(result["score"], 4))
        print("Text:", result["text"])


if __name__ == "__main__":
    main()