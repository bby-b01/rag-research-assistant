import json
import unittest

from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from prompting import build_context, build_messages
from generation import generate, OLLAMA_URL, RESPONSE_SCHEMA
from response_validation import (
    validate_response,
    insufficient_response
)
from rag import answer_from_results, answer_question
from vector_index import VectorIndex
from embedding import EMBEDDING_MODEL_NAME, EMBEDDING_DIMENSIONS


RECORD = {
    "chunk_id": "TEST-001",
    "title": "FPGA",
    "source": "synthetic.txt",
    "page": None,
    "text": "FPGAs execute hardware operations in parallel.",
    "embedding": [1.0, 0.0],
    "score": 0.9
}

VALID_RESPONSE = {
    "answer": "FPGAs execute hardware operations in parallel.",
    "citations": ["TEST-001"],
    "insufficient_evidence": False
}


class TestPrompting(unittest.TestCase):

    def test_context_fields(self):
        context = build_context([RECORD])

        self.assertEqual(context[0]["chunk_id"], "TEST-001")
        self.assertEqual(context[0]["text"], RECORD["text"])
        self.assertNotIn("embedding", context[0])
        self.assertNotIn("score", context[0])
        self.assertIn("embedding", RECORD)

    def test_empty_context(self):
        self.assertEqual(build_context([]), [])

    def test_messages(self):
        messages = build_messages("  Test question  ", [RECORD])

        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")

        payload = json.loads(messages[1]["content"])

        self.assertEqual(payload["question"], "Test question")
        self.assertEqual(
            payload["evidence"], build_context([RECORD])
        )

    def test_empty_question(self):
        with self.assertRaises(ValueError):
            build_messages("   ", [RECORD])


class TestGeneration(unittest.TestCase):

    def setUp(self):
        patcher = patch("generation.urlopen")
        self.urlopen = patcher.start()
        self.addCleanup(patcher.stop)

        self.messages = [
            {"role": "user", "content": "Test question"}
        ]

    def set_response(self, payload):
        self.urlopen.return_value.__enter__.return_value.read.return_value = (
            json.dumps(payload).encode("utf-8")
        )

    def test_request_and_response(self):
        content = json.dumps(VALID_RESPONSE)

        self.set_response({
            "done": True,
            "done_reason": "stop",
            "message": {"content": content}
        })

        self.assertEqual(generate(self.messages), content)

        request = self.urlopen.call_args.args[0]
        payload = json.loads(request.data)

        self.assertEqual(request.full_url, OLLAMA_URL)
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(payload["messages"], self.messages)
        self.assertEqual(payload["format"], RESPONSE_SCHEMA)
        self.assertFalse(payload["stream"])

    def test_http_error(self):
        self.urlopen.side_effect = HTTPError(
            OLLAMA_URL, 503, "Unavailable", None, None
        )

        with self.assertRaises(RuntimeError):
            generate(self.messages)

    def test_connection_and_timeout(self):
        for error in [URLError("Offline"), TimeoutError()]:
            with self.subTest(error=error):
                self.urlopen.side_effect = error

                with self.assertRaises(RuntimeError):
                    generate(self.messages)

    def test_invalid_json(self):
        self.urlopen.return_value.__enter__.return_value.read.return_value = (
            b"Invalid JSON"
        )

        with self.assertRaises(RuntimeError):
            generate(self.messages)

    def test_invalid_response(self):
        responses = [
            [],
            {"done": False},
            {"done": True, "done_reason": "length"},
            {"done": True},
            {"done": True, "message": {"content": ""}}
        ]

        for response in responses:
            with self.subTest(response=response):
                self.set_response(response)

                with self.assertRaises(RuntimeError):
                    generate(self.messages)


class TestResponseValidation(unittest.TestCase):

    def validate(self, **changes):
        response = {**VALID_RESPONSE, **changes}

        return validate_response(
            json.dumps(response), [RECORD]
        )

    def test_valid_response(self):
        self.assertEqual(self.validate(), VALID_RESPONSE)

    def test_invalid_json(self):
        with self.assertRaises(ValueError):
            validate_response("Invalid JSON", [RECORD])

    def test_invalid_fields(self):
        with self.assertRaises(ValueError):
            validate_response(
                json.dumps({"answer": "Test"}), [RECORD]
            )

    def test_invalid_types(self):
        cases = [
            {"answer": ""},
            {"insufficient_evidence": "false"},
            {"citations": "TEST-001"},
            {"citations": [123]}
        ]

        for changes in cases:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    self.validate(**changes)

    def test_fabricated_citation(self):
        with self.assertRaises(ValueError):
            self.validate(citations=["FAKE-001"])

    def test_missing_citations(self):
        with self.assertRaises(ValueError):
            self.validate(citations=[])

    def test_insufficient_evidence(self):
        self.assertEqual(
            self.validate(
                citations=[],
                insufficient_evidence=True
            ),
            insufficient_response()
        )

    def test_inconsistent_response(self):
        with self.assertRaises(ValueError):
            self.validate(insufficient_evidence=True)


class TestRAG(unittest.TestCase):

    def setUp(self):
        self.generator = Mock(
            return_value=json.dumps(VALID_RESPONSE)
        )

    def test_empty_question(self):
        with self.assertRaises(ValueError):
            answer_from_results(
                "   ", [RECORD], self.generator
            )

        self.generator.assert_not_called()

    def test_empty_evidence(self):
        response = answer_from_results(
            "Test question", [], self.generator
        )

        self.assertEqual(response, insufficient_response())
        self.generator.assert_not_called()

    def test_valid_answer(self):
        response = answer_from_results(
            "Test question", [RECORD], self.generator
        )

        self.assertEqual(response, VALID_RESPONSE)
        self.generator.assert_called_once()

    def test_invalid_generated_citation(self):
        self.generator.return_value = json.dumps({
            **VALID_RESPONSE,
            "citations": ["FAKE-001"]
        })

        with self.assertRaises(ValueError):
            answer_from_results(
                "Test question", [RECORD], self.generator
            )

    @patch("rag.embed_query")
    def test_answer_with_sources(self, mock_embed_query):
        index = Mock(spec=VectorIndex)
        model = Mock()

        mock_embed_query.return_value = [1.0, 0.0]
        index.search.return_value = [RECORD]

        response = answer_question(
            "Test question",
            index,
            model,
            filters={"id": "DOC-001"},
            generator=self.generator
        )

        self.assertEqual(
            response["sources"], build_context([RECORD])
        )

        index.validate_compatibility.assert_called_once_with(
            EMBEDDING_MODEL_NAME,
            EMBEDDING_DIMENSIONS
        )

        index.search.assert_called_once_with(
            [1.0, 0.0],
            top_k=3,
            filters={"id": "DOC-001"}
        )

    @patch("rag.embed_query")
    def test_no_retrieval_matches(self, mock_embed_query):
        index = Mock(spec=VectorIndex)
        model = Mock()

        mock_embed_query.return_value = [1.0, 0.0]
        index.search.return_value = []

        response = answer_question(
            "Test question",
            index,
            model,
            generator=self.generator
        )

        self.assertTrue(response["insufficient_evidence"])
        self.assertEqual(response["sources"], [])
        self.generator.assert_not_called()