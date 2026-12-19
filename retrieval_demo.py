import re

documents = [
    {
        "id": "DOC-001",
        "title": "Arduino GPIO",
        "text": "Arduino GPIO pins can be configured as digital inputs or outputs."
    },
    {
        "id": "DOC-002",
        "title": "FPGA Architecture",
        "text": "FPGA logic elements implement configurable digital circuits."
    },
    {
        "id": "DOC-003",
        "title": "PWM Signals",
        "text": "PWM duty cycle controls average output voltage."
    }
]


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def relevance_score(query: str, text: str) -> int:
    query_words = tokenize(query)
    document_words = tokenize(text)

    matches = query_words & document_words

    return len(matches)

def retrieve(query: str, documents: list[dict], top_k: int = 3) -> list[dict]:
    if top_k <= 0:
        return []

    results = []

    for document in documents:
        score = relevance_score(query, document["text"])

        if score > 0:
            results.append({
                **document,
                "score": score
            })

    results.sort(
        key=lambda result: result["score"],
        reverse=True
    )

    return results[:top_k]


def main():
    query = "digital circuits"

    results = retrieve(query, documents, top_k=2)

    for result in results:
        print(result["id"], result["title"], result["score"])


if __name__ == "__main__":
    main()