from pathlib import Path
from uuid import uuid4
from shutil import rmtree
from copy import deepcopy

from fastembed import TextEmbedding

from ingestion import load_document
from chunking import chunk_documents
from embedding import embed_chunks
from vector_index import VectorIndex

MAX_UPLOAD_CHUNKS = 500

MAX_UPLOAD_BYTES = 1024 * 1024

SUPPORTED_EXTENSIONS = {".txt", ".pdf"}

class InvalidUploadError(ValueError):
    pass


class UploadTooLargeError(InvalidUploadError):
    pass


class UnsupportedUploadTypeError(InvalidUploadError):
    pass

def validate_upload(filename: str | None, content: bytes) -> str:
    if not filename or not filename.strip():
        raise InvalidUploadError("Filename cannot be empty")

    if len(filename) > 150:
        raise InvalidUploadError("Filename cannot exceed 150 characters")

    if "/" in filename or "\\" in filename:
        raise InvalidUploadError("Filename cannot contain path separators")

    if any(
    ord(character) < 32 or ord(character) == 127
    for character in filename
    ):
        raise InvalidUploadError("Filename cannot contain control characters")

    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedUploadTypeError("Unsupported file type")

    if not content:
        raise InvalidUploadError("File cannot be empty")

    if len(content) > MAX_UPLOAD_BYTES:
        raise UploadTooLargeError("File exceeds maximum upload size")

    return filename

def save_index_atomically(
    index: VectorIndex,
    path: Path
) -> None:

    temporary_path = path.with_name(
        f".{path.name}.{uuid4().hex}.tmp"
    )

    try:
        index.save(temporary_path)
        temporary_path.replace(path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

def process_upload(
    filename: str | None,
    content: bytes,
    index: VectorIndex,
    embedding_model: TextEmbedding,
    upload_root: Path,
    index_path: Path
) -> tuple[VectorIndex, dict]:

    filename = validate_upload(filename, content)

    document_id = f"DOC-{uuid4().hex}"

    directory = upload_root / document_id
    path = directory / filename

    directory.mkdir(parents=True, exist_ok=False)

    try:
        path.write_bytes(content)

        try:
            documents = load_document(path, document_id)
        except ValueError as error:
            raise InvalidUploadError(
                "Document could not be read or contains no usable text"
            ) from error

        for document in documents:
            document["source"] = str(
                path.relative_to(upload_root.parent)
            )

        chunks = chunk_documents(
            documents,
            chunk_size=8,
            overlap=2
        )

        if not chunks:
            raise InvalidUploadError("Document produced no chunks")

        if len(chunks) > MAX_UPLOAD_CHUNKS:
            raise InvalidUploadError(
                "Exceeded maximum number of chunks"
            )

        records = embed_chunks(chunks, embedding_model)

        updated_index = deepcopy(index)

        for record in records:
            updated_index.add_record(record)

        response = {
            "document_id": document_id,
            "filename": filename,
            "document_records": len(documents),
            "chunks_indexed": len(records),
            "total_chunks": len(updated_index)
        }

        save_index_atomically(updated_index, index_path)

    except Exception:
        rmtree(directory, ignore_errors=True)
        raise

    return updated_index, response