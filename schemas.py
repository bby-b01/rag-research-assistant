from pydantic import BaseModel, Field, ConfigDict

class QueryRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        strict=True
    )

    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=5)
    document_id: str | None = Field(default=None, min_length=1, max_length=100)

class SourceReference(BaseModel):
    chunk_id: str
    title: str
    source: str
    page: int | None
    text: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    insufficient_evidence: bool
    sources: list[SourceReference]

class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    document_records: int
    chunks_indexed: int
    total_chunks: int