from fastembed import TextEmbedding

from embedding import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSIONS,
    embed_query
)
from vector_index import VectorIndex
from prompting import build_context
from collections.abc import Callable

from prompting import build_messages
from generation import generate
from response_validation import (
    validate_response,
    insufficient_response
)


def answer_from_results(
    question: str,
    results: list[dict],
    generator: Callable[[list[dict[str, str]]], str] = generate
) -> dict:

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty")

    if not results:
        return insufficient_response()

    messages = build_messages(question, results)

    raw_response = generator(messages)

    return validate_response(raw_response, results)

def answer_question(
    question: str,
    index: VectorIndex,
    embedding_model: TextEmbedding,
    top_k: int = 3,
    filters: dict | None = None,
    generator: Callable[[list[dict[str, str]]], str] = generate
) -> dict:

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty")

    index.validate_compatibility(
        EMBEDDING_MODEL_NAME,
        EMBEDDING_DIMENSIONS
    )

    query_vector = embed_query(question, embedding_model)

    results = index.search(
        query_vector,
        top_k=top_k,
        filters=filters
    )

    response = answer_from_results(
        question, results, generator
    )

    source_lookup = {
        evidence["chunk_id"]: evidence
        for evidence in build_context(results)
    }

    sources = [
        source_lookup[citation]
        for citation in response["citations"]
    ]

    return {
        **response,
        "sources": sources
    }