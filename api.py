import logging
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, Request, UploadFile, HTTPException

from schemas import (
    QueryRequest,
    QueryResponse,
    DocumentUploadResponse
)
from embedding import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSIONS,
    create_embedding_model
)
from vector_index import VectorIndex
from rag import answer_question
from document_upload import (
    process_upload,
    MAX_UPLOAD_BYTES,
    InvalidUploadError,
    UploadTooLargeError,
    UnsupportedUploadTypeError
)


logger = logging.getLogger(__name__)

INDEX_PATH = (
    Path(__file__).resolve().parent
    / "indexes"
    / "engineering.json"
)

UPLOAD_ROOT = Path(__file__).resolve().parent / "uploads"


@asynccontextmanager
async def lifespan(app: FastAPI):
    index = VectorIndex.load(INDEX_PATH)

    index.validate_compatibility(
        EMBEDDING_MODEL_NAME,
        EMBEDDING_DIMENSIONS
    )

    app.state.index = index
    app.state.embedding_model = create_embedding_model()
    app.state.operation_lock = Lock()

    print(f"Loaded {len(index)} indexed chunks")
    print("Embedding model initialized")

    try:
        yield
    finally:
        del app.state.index
        del app.state.embedding_model
        del app.state.operation_lock


app = FastAPI(
    title="RAG Research Assistant",
    description="An evidence-based engineering research API",
    version="0.1.0",
    lifespan=lifespan
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest, request: Request):
    document_id = payload.document_id
    filters = {"id": document_id} if document_id else None

    try:
        with request.app.state.operation_lock:
            response = answer_question(
                question=payload.question,
                index=request.app.state.index,
                embedding_model=request.app.state.embedding_model,
                top_k=payload.top_k,
                filters=filters
            )

        return response

    except Exception as error:
        logger.exception("Query processing failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process the question"
        ) from error


@app.post(
    "/documents",
    response_model=DocumentUploadResponse,
    status_code=201
)
def upload_document(file: UploadFile, request: Request):
    try:
        content = file.file.read(MAX_UPLOAD_BYTES + 1)

        with request.app.state.operation_lock:
            updated_index, response = process_upload(
                filename=file.filename,
                content=content,
                index=request.app.state.index,
                embedding_model=request.app.state.embedding_model,
                upload_root=UPLOAD_ROOT,
                index_path=INDEX_PATH
            )

            request.app.state.index = updated_index

        return response

    except UploadTooLargeError as error:
        raise HTTPException(
            status_code=413,
            detail=str(error)
        ) from error

    except UnsupportedUploadTypeError as error:
        raise HTTPException(
            status_code=415,
            detail=str(error)
        ) from error

    except InvalidUploadError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:
        logger.exception("Document upload failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process the document"
        ) from error

    finally:
        file.file.close()