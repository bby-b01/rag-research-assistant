from ingestion import load_document
from chunking import chunk_documents
from embedding import create_embedding_model, embed_chunks
from retrieval_demo import retrieve
from semantic_retrieval import semantic_retrieve


def print_results(results):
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


def main():
    documents = load_document(
        "fixtures/Embedded Systems.pdf", "DOC-004"
    )

    chunks = chunk_documents(
        documents, chunk_size=8, overlap=2
    )

    model = create_embedding_model()
    records = embed_chunks(chunks, model)

    query = "simultaneous computation"

    print("Loaded chunks:", len(records))
    print("Question:", query)

    print("\nLexical retrieval:")
    print_results(retrieve(query, chunks, top_k=3))

    print("\nSemantic retrieval:")
    print_results(
        semantic_retrieve(query, records, model, top_k=3)
    )


if __name__ == "__main__":
    main()