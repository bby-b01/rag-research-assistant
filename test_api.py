import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

import api
from embedding import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL_NAME
from vector_index import VectorIndex
from document_upload import MAX_UPLOAD_BYTES


SOURCE = {
    "chunk_id": "DOC-001-TEXT-C001",
    "title": "PWM Signals",
    "source": "fixtures/PWM Signals.txt",
    "page": None,
    "text": "PWM duty cycle controls average output voltage."
}

ANSWER = {
    "answer": SOURCE["text"],
    "citations": [SOURCE["chunk_id"]],
    "insufficient_evidence": False,
    "sources": [SOURCE]
}

VECTOR = [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)


def fake_embed_chunks(chunks, model):
    return [
        {**chunk, "embedding": VECTOR.copy()}
        for chunk in chunks
    ]


class TestAPI(unittest.TestCase):

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)

        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.index_path = self.root / "indexes" / "test.json"
        self.upload_root = self.root / "uploads"

        index = VectorIndex(
            EMBEDDING_DIMENSIONS,
            EMBEDDING_MODEL_NAME
        )

        index.add_record({
            **SOURCE,
            "id": "DOC-001",
            "embedding": VECTOR.copy()
        })

        index.save(self.index_path)
        self.original_content = self.index_path.read_bytes()

        stack.enter_context(
            patch("api.INDEX_PATH", self.index_path)
        )

        stack.enter_context(
            patch("api.UPLOAD_ROOT", self.upload_root)
        )

        self.model = stack.enter_context(
            patch("api.create_embedding_model")
        ).return_value

        self.embedding_mock = stack.enter_context(
            patch(
                "document_upload.embed_chunks",
                side_effect=fake_embed_chunks
            )
        )

        self.answer_mock = stack.enter_context(
            patch("api.answer_question", return_value=ANSWER)
        )

        self.client = stack.enter_context(TestClient(api.app))
        self.original_index = api.app.state.index

    def assert_index_unchanged(self):
        self.assertEqual(
            self.index_path.read_bytes(),
            self.original_content
        )
        self.assertIs(api.app.state.index, self.original_index)
        self.assertEqual(len(api.app.state.index), 1)
        self.assertEqual(list(self.upload_root.glob("*")), [])

    def test_health(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_query(self):
        response = self.client.post(
            "/query",
            json={"question": "What controls output voltage?"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), ANSWER)

        arguments = self.answer_mock.call_args.kwargs

        self.assertEqual(arguments["top_k"], 3)
        self.assertIsNone(arguments["filters"])
        self.assertIs(arguments["embedding_model"], self.model)

    def test_query_filter(self):
        response = self.client.post(
            "/query",
            json={
                "question": "  What is PWM?  ",
                "top_k": 2,
                "document_id": "DOC-001"
            }
        )

        self.assertEqual(response.status_code, 200)

        arguments = self.answer_mock.call_args.kwargs

        self.assertEqual(arguments["question"], "What is PWM?")
        self.assertEqual(arguments["top_k"], 2)
        self.assertEqual(arguments["filters"], {"id": "DOC-001"})

    def test_invalid_queries(self):
        cases = [
            {"question": " "},
            {"question": "What is PWM?", "top_k": 0},
            {"question": "What is PWM?", "top_k": 6},
            {"question": "What is PWM?", "top_k": "3"},
            {"question": "What is PWM?", "unexpected": True}
        ]

        for payload in cases:
            with self.subTest(payload=payload):
                response = self.client.post("/query", json=payload)
                self.assertEqual(response.status_code, 422)

        self.answer_mock.assert_not_called()

    def test_insufficient_evidence(self):
        self.answer_mock.return_value = {
            "answer": "Insufficient evidence.",
            "citations": [],
            "insufficient_evidence": True,
            "sources": []
        }

        response = self.client.post(
            "/query",
            json={"question": "What is the exact clock frequency?"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["insufficient_evidence"])
        self.assertEqual(response.json()["citations"], [])

    def test_query_failure(self):
        self.answer_mock.side_effect = RuntimeError("Model failure")

        with self.assertLogs("api", level="ERROR"):
            response = self.client.post(
                "/query",
                json={"question": "What is PWM?"}
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json()["detail"],
            "Unable to process the question"
        )

    def test_text_upload(self):
        response = self.client.post(
            "/documents",
            files={
                "file": (
                    "Sensors.txt",
                    b"Thermistors change resistance with temperature.",
                    "text/plain"
                )
            }
        )

        self.assertEqual(response.status_code, 201)

        data = response.json()
        self.assertEqual(data["document_records"], 1)
        self.assertEqual(data["chunks_indexed"], 1)
        self.assertEqual(data["total_chunks"], 2)

        document_id = data["document_id"]

        self.assertTrue(
            (self.upload_root / document_id / "Sensors.txt").is_file()
        )

        restored = VectorIndex.load(self.index_path)
        self.assertEqual(len(restored), 2)
        self.assertEqual(len(api.app.state.index), 2)
        self.assertEqual(len(self.original_index), 1)

        self.client.post(
            "/query",
            json={
                "question": "How do thermistors work?",
                "document_id": document_id
            }
        )

        self.assertIs(
            self.answer_mock.call_args.kwargs["index"],
            api.app.state.index
        )

    def test_pdf_upload(self):
        path = (
            Path(__file__).resolve().parent
            / "fixtures"
            / "Embedded Systems.pdf"
        )

        response = self.client.post(
            "/documents",
            files={
                "file": (
                    path.name,
                    path.read_bytes(),
                    "application/pdf"
                )
            }
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["document_records"], 2)
        self.assertGreater(response.json()["chunks_indexed"], 0)

    def test_unsupported_upload(self):
        response = self.client.post(
            "/documents",
            files={"file": ("example.exe", b"example")}
        )

        self.assertEqual(response.status_code, 415)
        self.assert_index_unchanged()
        self.embedding_mock.assert_not_called()

    def test_invalid_document(self):
        response = self.client.post(
            "/documents",
            files={"file": ("empty.txt", b"   ")}
        )

        self.assertEqual(response.status_code, 400)
        self.assert_index_unchanged()
        self.embedding_mock.assert_not_called()

    def test_oversized_upload(self):
        response = self.client.post(
            "/documents",
            files={
                "file": (
                    "large.txt",
                    b"x" * (MAX_UPLOAD_BYTES + 1)
                )
            }
        )

        self.assertEqual(response.status_code, 413)
        self.assert_index_unchanged()

    def test_missing_upload(self):
        response = self.client.post("/documents")

        self.assertEqual(response.status_code, 422)
        self.assert_index_unchanged()

    def test_persistence_failure(self):

        def failed_save(index, path):
            Path(path).write_text("partial index")
            raise OSError("Simulated disk write failure")

        with patch.object(VectorIndex, "save", failed_save):
            with self.assertLogs("api", level="ERROR"):
                response = self.client.post(
                    "/documents",
                    files={
                        "file": (
                            "Sensors.txt",
                            b"Example sensor document."
                        )
                    }
                )

        self.assertEqual(response.status_code, 500)
        self.assert_index_unchanged()

        self.assertEqual(
            list(self.index_path.parent.iterdir()),
            [self.index_path]
        )


if __name__ == "__main__":
    unittest.main()