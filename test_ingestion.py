import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pypdf import PdfReader, PdfWriter

from ingestion import (
    load_text_document,
    load_pdf_document,
    load_document
)

from retrieval_demo import retrieve


FIXTURES = Path(__file__).resolve().parent / "fixtures"


class TestIngestion(unittest.TestCase):

    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

    def test_text_document(self):
        path = FIXTURES / "Arduino GPIO.txt"
        document = load_text_document(path, "DOC-001")

        self.assertEqual(document["id"], "DOC-001")
        self.assertEqual(document["title"], "Arduino GPIO")
        self.assertEqual(document["source"], str(path))
        self.assertIsNone(document["page"])
        self.assertIn("digital inputs", document["text"])

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_text_document(self.root / "missing.txt", "DOC-TEST")

    def test_directory(self):
        with self.assertRaisesRegex(ValueError, "Not a file"):
            load_text_document(self.root, "DOC-TEST")

    def test_unsupported_extension(self):
        path = self.root / "example.csv"
        path.write_text("example", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Unsupported file type"):
            load_text_document(path, "DOC-TEST")

    def test_empty_text(self):
        path = self.root / "empty.txt"
        path.write_text("   ", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Document is empty"):
            load_text_document(path, "DOC-TEST")

    def test_invalid_encoding(self):
        path = self.root / "invalid.txt"
        path.write_bytes(b"\xff")

        with self.assertRaisesRegex(ValueError, "valid UTF-8"):
            load_text_document(path, "DOC-TEST")

    def test_pdf_document(self):
        path = FIXTURES / "Embedded Systems.pdf"
        documents = load_pdf_document(path, "DOC-004")

        self.assertEqual(len(documents), 2)
        self.assertEqual([doc["page"] for doc in documents], [1, 2])
        self.assertEqual([doc["id"] for doc in documents],
                         ["DOC-004", "DOC-004"])
        self.assertIn("Microcontrollers", documents[0]["text"])
        self.assertIn("parallel", documents[1]["text"])

    def test_corrupted_pdf(self):
        path = self.root / "corrupted.pdf"
        path.write_bytes(b"This is not a valid PDF")

        with self.assertRaisesRegex(ValueError, "Unable to read PDF"):
            load_pdf_document(path, "DOC-TEST")

    def test_blank_pdf(self):
        path = self.root / "blank.pdf"

        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)

        with path.open("wb") as file:
            writer.write(file)

        with self.assertRaisesRegex(ValueError, "no extractable text"):
            load_pdf_document(path, "DOC-TEST")

    def test_mixed_pdf(self):
        path = self.root / "mixed.pdf"

        reader = PdfReader(FIXTURES / "Embedded Systems.pdf")
        writer = PdfWriter()

        writer.add_blank_page(width=612, height=792)
        writer.add_page(reader.pages[1])

        with path.open("wb") as file:
            writer.write(file)

        documents = load_pdf_document(path, "DOC-TEST")

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0]["page"], 2)

    def test_load_document_txt(self):
        documents = load_document(
            FIXTURES / "Arduino GPIO.txt",
            "DOC-001"
        )

        self.assertEqual(len(documents), 1)

    def test_load_document_pdf(self):
        documents = load_document(
            FIXTURES / "Embedded Systems.pdf",
            "DOC-004"
        )

        self.assertEqual(len(documents), 2)

    def test_load_document_unsupported(self):
        with self.assertRaises(ValueError):
            load_document(self.root / "example.csv", "DOC-TEST")

    def test_ingestion_retrieval(self):
        documents = load_document(
            FIXTURES / "Arduino GPIO.txt",
            "DOC-001"
        )

        documents.extend(load_document(
            FIXTURES / "Embedded Systems.pdf",
            "DOC-004"
        ))

        results = retrieve("GPIO pins", documents)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["id"], "DOC-001")
        self.assertEqual(results[1]["id"], "DOC-004")
        self.assertEqual(results[1]["page"], 1)

        results = retrieve("hardware operations parallel", documents)

        self.assertEqual(results[0]["id"], "DOC-004")
        self.assertEqual(results[0]["page"], 2)


if __name__ == "__main__":
    unittest.main()