import unittest
from copy import deepcopy
from pathlib import Path

from chunking import split_text, chunk_document, chunk_documents
from ingestion import load_document
from retrieval_demo import retrieve


FIXTURES = Path(__file__).resolve().parent / "fixtures"


class TestChunking(unittest.TestCase):

    def setUp(self):
        self.document = {
            "id": "DOC-001",
            "title": "Arduino GPIO",
            "source": "fixtures/Arduino GPIO.txt",
            "page": None,
            "text": "Arduino GPIO pins can be configured as digital inputs or outputs."
        }

    def test_split_without_overlap(self):
        chunks = split_text("one two three four five six", 3)

        self.assertEqual(chunks, [
            "one two three",
            "four five six"
        ])

    def test_split_with_overlap(self):
        chunks = split_text("one two three four five six seven eight", 5, 2)

        self.assertEqual(chunks, [
            "one two three four five",
            "four five six seven eight"
        ])

    def test_empty_text(self):
        self.assertEqual(split_text("", 5, 2), [])
        self.assertEqual(split_text("   ", 5, 2), [])

    def test_short_text(self):
        self.assertEqual(
            split_text("Arduino GPIO", 5, 2),
            ["Arduino GPIO"]
        )

    def test_exact_size(self):
        self.assertEqual(
            split_text("one two three four five", 5, 2),
            ["one two three four five"]
        )

    def test_boundary_no_redundant_tail(self):
        chunks = split_text(
            "one two three four five six seven",
            5,
            2
        )

        self.assertEqual(chunks, [
            "one two three four five",
            "four five six seven"
        ])

    def test_invalid_chunk_size(self):
        for size in [0, -1]:
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    split_text("Example text", size)

    def test_invalid_overlap(self):
        for overlap in [-1, 5, 6]:
            with self.subTest(overlap=overlap):
                with self.assertRaises(ValueError):
                    split_text("Example text", 5, overlap)

    def test_text_chunk_metadata(self):
        chunks = chunk_document(self.document, 5, 1)

        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0]["chunk_id"], "DOC-001-TEXT-C001")
        self.assertEqual(chunks[0]["chunk_number"], 1)
        self.assertEqual(chunks[0]["id"], "DOC-001")
        self.assertEqual(chunks[0]["title"], "Arduino GPIO")
        self.assertEqual(chunks[0]["source"], self.document["source"])
        self.assertIsNone(chunks[0]["page"])
        self.assertEqual(chunks[0]["text"], "Arduino GPIO pins can be")

    def test_pdf_chunk_ids(self):
        documents = load_document(
            FIXTURES / "Embedded Systems.pdf",
            "DOC-004"
        )

        chunks = chunk_documents(documents, 8, 2)

        self.assertEqual([chunk["chunk_id"] for chunk in chunks], [
            "DOC-004-P001-C001",
            "DOC-004-P001-C002",
            "DOC-004-P002-C001",
            "DOC-004-P002-C002",
            "DOC-004-P002-C003"
        ])

    def test_original_document_unchanged(self):
        original = deepcopy(self.document)

        chunk_document(self.document, 5, 1)

        self.assertEqual(self.document, original)

    def test_deterministic_ids(self):
        first = chunk_document(self.document, 5, 1)
        second = chunk_document(self.document, 5, 1)

        self.assertEqual(first, second)

    def test_empty_document(self):
        document = {
            **self.document,
            "text": ""
        }

        self.assertEqual(chunk_document(document, 5, 1), [])

    def test_empty_collection(self):
        self.assertEqual(chunk_documents([], 5, 1), [])

    def test_chunk_retrieval(self):
        documents = load_document(
            FIXTURES / "Embedded Systems.pdf",
            "DOC-004"
        )

        chunks = chunk_documents(documents, 8, 2)
        results = retrieve("hardware operations parallel", chunks)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["chunk_id"], "DOC-004-P002-C003")
        self.assertEqual(results[0]["page"], 2)
        self.assertEqual(results[0]["score"], 3)
        self.assertEqual(results[1]["chunk_id"], "DOC-004-P002-C002")
        self.assertEqual(results[1]["score"], 2)


if __name__ == "__main__":
    unittest.main()