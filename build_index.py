from pathlib import Path

from ingestion import load_document
from chunking import chunk_documents
from embedding import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSIONS,
    create_embedding_model,
    embed_chunks
)
from vector_index import VectorIndex


def main():
    sources = [
        ("fixtures/Arduino GPIO.txt", "DOC-001"),
        ("fixtures/FPGA Architecture.txt", "DOC-002"),
        ("fixtures/PWM Signals.txt", "DOC-003"),
        ("fixtures/Embedded Systems.pdf", "DOC-004")
    ]

    documents = []

    for path, document_id in sources:
        documents.extend(load_document(path, document_id))

    chunks = chunk_documents(
        documents, chunk_size=8, overlap=2
    )

    model = create_embedding_model()
    records = embed_chunks(chunks, model)

    index = VectorIndex(
        EMBEDDING_DIMENSIONS,
        EMBEDDING_MODEL_NAME
    )

    for record in records:
        index.add_record(record)

    path = Path("indexes/engineering.json")
    index.save(path)

    print("Document records:", len(documents))
    print("Chunks indexed:", len(index))
    print("Model:", index.model_name)
    print("Dimensions:", index.dimensions)
    print("Index saved:", path)
    print("File size:", path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()