from ingestion import load_document
from chunking import chunk_documents
from retrieval_demo import retrieve


def print_results(label: str, results: list[dict]):
    print(f"\n{label}")

    if not results:
        print("No matching documents found.")
        return

    for result in results:
        print()
        print("ID:", result.get("chunk_id", result["id"]))
        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Score:", result["score"])
        print("Text:", result["text"])


def main():
    sources = [
        ("fixtures/Arduino GPIO.txt", "DOC-001"),
        ("fixtures/FPGA Architecture.txt", "DOC-002"),
        ("fixtures/PWM Signals.txt", "DOC-003"),
        ("fixtures/Embedded Systems.pdf", "DOC-004")
    ]

    documents = []

    try:
        for path, document_id in sources:
            documents.extend(load_document(path, document_id))

        chunks = chunk_documents(
            documents,
            chunk_size=8,
            overlap=2
        )

    except (OSError, ValueError) as error:
        print("Processing failed:", error)
        return

    print(f"Loaded {len(documents)} document records")
    print(f"Created {len(chunks)} chunks")

    query = input("Question: ")

    document_results = retrieve(query, documents, top_k=3)
    chunk_results = retrieve(query, chunks, top_k=3)

    print_results("Document-level retrieval", document_results)
    print_results("Chunk-level retrieval", chunk_results)


if __name__ == "__main__":
    main()