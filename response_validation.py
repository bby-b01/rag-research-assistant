import json

def insufficient_response() -> dict:
    return {
        "answer": "The retrieved documents contain insufficient evidence to answer this question.",
        "citations": [],
        "insufficient_evidence": True
    }

def validate_response(
    raw_response: str,
    results: list[dict]
) -> dict:

    try:
        response = json.loads(raw_response)

    except json.JSONDecodeError as error:
        raise ValueError("Model returned invalid JSON") from error

    if not isinstance(response, dict):
        raise ValueError("Response must be a dictionary")

    required_fields = {
        "answer",
        "citations",
        "insufficient_evidence"
    }

    if set(response) != required_fields:
        raise ValueError("Invalid response fields")

    answer = response["answer"]
    citations = response["citations"]
    insufficient = response["insufficient_evidence"]

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Answer must be a nonempty string")

    if type(insufficient) is not bool:
        raise ValueError("Invalid insufficient evidence flag")

    if not isinstance(citations, list) or not all(
        isinstance(citation, str) and citation.strip()
        for citation in citations
    ):
        raise ValueError("Citations must be a list of strings")

    if insufficient:
        if citations:
            raise ValueError(
                "Insufficient evidence responses cannot contain citations"
            )

        return insufficient_response()

    if not citations:
        raise ValueError(
            "A supported answer requires at least one citation"
        )

    valid_ids = {
        result["chunk_id"] for result in results
    }

    for citation in citations:
        if citation not in valid_ids:
            raise ValueError(f"Invalid citation: {citation}")

    return response