from ingestion import load_document
from retrieval_demo import retrieve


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

    except (OSError, ValueError) as error:
        print("Ingestion failed:", error)
        return

    print(f"Loaded {len(documents)} document records")

    query = input("Question: ")
    results = retrieve(query, documents, top_k=3)

    if not results:
        print("No matching documents found.")
        return

    for result in results:
        print()
        print("ID:", result["id"])
        print("Title:", result["title"])
        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Score:", result["score"])
        print("Text:", result["text"])


if __name__ == "__main__":
    main()