import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


GENERATION_MODEL_NAME = "qwen3:1.7b"

OLLAMA_URL = "http://localhost:11434/api/chat"

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {"type": "string"}
        },
        "insufficient_evidence": {"type": "boolean"}
    },
    "required": [
        "answer",
        "citations",
        "insufficient_evidence"
    ],
    "additionalProperties": False
}

def generate(
    messages: list[dict[str, str]],
    model_name: str = GENERATION_MODEL_NAME
) -> str:

    payload = {
        "model": model_name,
        "messages": messages,
        "format": RESPONSE_SCHEMA,
        "stream": False,
        "think": False,
        "options": {
            "num_ctx": 2048,
            "num_predict": 384,
            "temperature": 0
        },
        "keep_alive": 0
    }

    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urlopen(request, timeout=120) as response:
            response_data = json.loads(
                response.read().decode("utf-8")
            )

    except HTTPError as error:
        raise RuntimeError(
            f"Ollama returned HTTP {error.code}"
        ) from error

    except (URLError, TimeoutError) as error:
        raise RuntimeError(
            "Unable to communicate with Ollama"
        ) from error

    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RuntimeError(
            "Ollama returned an invalid response"
        ) from error

    if not isinstance(response_data, dict):
        raise RuntimeError("Invalid response from Ollama")

    if response_data.get("done") is not True:
        raise RuntimeError("Generation did not complete")

    if response_data.get("done_reason") == "length":
        raise RuntimeError("Generation exceeded the output limit")

    message = response_data.get("message")

    if not isinstance(message, dict):
        raise RuntimeError("Missing generated message")

    content = message.get("content")

    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("Model returned an empty response")

    return content