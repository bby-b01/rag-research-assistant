from pathlib import Path
from fastembed import TextEmbedding

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384

def create_embedding_model() -> TextEmbedding:
    return TextEmbedding(
        model_name=EMBEDDING_MODEL_NAME,
        cache_dir=str(Path.home() / ".cache" / "fastembed"),
        providers=["CPUExecutionProvider"]
    )

def embed_chunks(chunks: list[dict], model: TextEmbedding) -> list[dict]:
    if not chunks:
        return []

    texts = [chunk["text"] for chunk in chunks]

    embeddings = list(model.passage_embed(texts))

    records = []

    for chunk, embedding in zip(chunks, embeddings, strict=True):
        record = {
            **chunk,
            "embedding": embedding.tolist()
        }

        records.append(record)

    return records

def embed_query(query: str, model: TextEmbedding) -> list[float]:
    text = query.strip()

    if not text:
        raise ValueError ("Query is empty")

    embeddings = list(model.query_embed(text))

    return embeddings[0].tolist()