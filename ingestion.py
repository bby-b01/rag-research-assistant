from pathlib import Path
from pypdf import PdfReader
from pypdf.errors import PdfReadError

def validate_file(path: str | Path, expected_suffix: str) -> Path:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Not a file: {path}")

    if path.suffix.lower() != expected_suffix:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    return path

def load_text_document(path: str | Path, document_id: str) -> dict:
    path = validate_file(path, ".txt")

    try:
        text = path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError as error:
        raise ValueError("Document must contain valid UTF-8 text") from error

    if not text:
            raise ValueError("Document is empty")

    document = {
        'id': document_id,
        'title': path.stem,
        'source': str(path),
        'page': None,
        'text': text,
    }

    return document

def load_pdf_document(path: str | Path, document_id: str) -> list[dict]:
    path = validate_file(path, ".pdf")

    documents = []

    try:
        with path.open("rb") as pdf_file:
            reader = PdfReader(pdf_file)

            if reader.is_encrypted:
                raise ValueError("Encrypted PDFs are not supported")

            for page_number, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()

                if not text:
                    continue

                document = {
                    "id": document_id,
                    "title": path.stem,
                    "source": str(path),
                    "page": page_number,
                    "text": text
                }

                documents.append(document)

    except PdfReadError as error:
        raise ValueError(f"Unable to read PDF: {path}") from error

    if not documents:
        raise ValueError("PDF contains no extractable text")

    return documents


def load_document(path: str | Path, document_id: str) -> list[dict]:
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".txt":
        return [load_text_document(path, document_id)]

    if suffix == ".pdf":
        return load_pdf_document(path, document_id)

    raise ValueError(f"Unsupported file type: {suffix}")