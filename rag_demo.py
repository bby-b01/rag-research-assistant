from pathlib import Path

from embedding import create_embedding_model
from vector_index import VectorIndex
from rag import answer_question


def main():
    path = Path("indexes/engineering.json")

    if not path.is_file():
        print("Index not found. Run build_index.py first.")
        return

    try:
        index = VectorIndex.load(path)

        question = input("Question: ").strip()

        if not question:
            print("Question cannot be empty.")
            return

        document_id = input(
            "Filter document ID (Enter for all): "
        ).strip()

        filters = {"id": document_id} if document_id else None

        embedding_model = create_embedding_model()

        response = answer_question(
            question,
            index,
            embedding_model,
            filters=filters
        )

        print("\nAnswer:")
        print(response["answer"])

        if response["sources"]:
            print("\nSources:")

        for source in response["sources"]:
            print()
            print("Chunk ID:", source["chunk_id"])
            print("Title:", source["title"])
            print("Source:", source["source"])
            print("Page:", source["page"])
            print("Evidence:", source["text"])

    except (ValueError, RuntimeError, OSError) as error:
        print("ERROR:", error)


if __name__ == "__main__":
    main()