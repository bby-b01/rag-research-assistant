def split_text(text: str, chunk_size: int = 100, overlap: int = 0) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be between zero and chunk_size - 1")

    words = text.split()
    chunks = []
    step_size = chunk_size - overlap

    for start in range(0, len(words), step_size):
        chunk_words = words[start:start + chunk_size]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)

        if start + chunk_size >= len(words):
            break

    return chunks

def chunk_document(document: dict, chunk_size: int = 100, overlap: int = 0) -> list[dict]:
    chunks = split_text(document["text"], chunk_size, overlap)

    records = []

    page = document["page"]

    if page is None:
        page_label = "TEXT"
    else:
        page_label = f"P{page:03d}"

    for chunk_number, chunk_text in enumerate(chunks, start=1):
        chunk_id = f"{document['id']}-{page_label}-C{chunk_number:03d}"
        record = {
            **document,
            "chunk_id": chunk_id,
            "chunk_number": chunk_number,
            "text": chunk_text
        }

        records.append(record)

    return records

def chunk_documents(documents: list[dict], chunk_size: int = 100, overlap: int = 0) -> list[dict]:
    records = []

    for document in documents:
        records.extend(chunk_document(document, chunk_size, overlap))

    return records