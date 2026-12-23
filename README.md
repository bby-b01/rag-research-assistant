# RAG Research Assistant

A Python-based research assistant being developed to answer engineering
questions using retrieved document evidence and traceable source references.

## Current Status

Session 04: Document ingestion, chunking, embeddings and semantic retrieval.

Implemented features:

- UTF-8 text document ingestion
- PDF text extraction and file validation
- Document IDs and source metadata
- PDF page-level provenance
- Configurable word-based chunking and overlap
- Deterministic chunk IDs
- Keyword-overlap relevance scoring
- Dot product, magnitude and vector normalization
- Cosine similarity
- Local document and query embedding generation
- Semantic retrieval and top-k ranking
- Lexical and semantic retrieval comparison
- Automated unit and integration testing

## Technology Stack

- Python 3.12
- pypdf
- FastEmbed
- ONNX Runtime
- BAAI/bge-small-en-v1.5
- pathlib
- venv
- unittest
- Git

## Project Structure

```text
rag-research-assistant/
├── .gitignore
├── README.md
├── requirements.txt
├── ingestion.py
├── ingestion_demo.py
├── chunking.py
├── chunking_demo.py
├── retrieval_demo.py
├── vector_math.py
├── embedding.py
├── embedding_demo.py
├── semantic_retrieval.py
├── semantic_retrieval_demo.py
├── test_ingestion.py
├── test_chunking.py
├── test_retrieval_demo.py
├── test_vector_math.py
├── test_embedding.py
├── test_semantic_retrieval.py
└── fixtures/
    ├── Arduino GPIO.txt
    ├── Embedded Systems.pdf
    ├── FPGA Architecture.txt
    └── PWM Signals.txt
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The embedding model is downloaded on first initialization and
cached in `~/.cache/fastembed`, outside the Git repository.

Embedding inference runs locally using the CPU. No API key or
paid embedding service is required.

## Usage

Original keyword retrieval:

```bash
python retrieval_demo.py
```

File ingestion and retrieval:

```bash
python ingestion_demo.py
```

Document-level and chunk-level retrieval comparison:

```bash
python chunking_demo.py
```

Text embedding and cosine similarity:

```bash
python embedding_demo.py
```

Lexical and semantic retrieval comparison:

```bash
python semantic_retrieval_demo.py
```

## Architecture

### Ingestion Pipeline

```text
Text and PDF documents
          |
          v
Document ingestion
          |
          v
Document records and source metadata
          |
          v
Document chunking
          |
          v
Chunk records and deterministic IDs
          |
          v
Local embedding model
          |
          v
Embedded chunk records
```

### Query Pipeline

```text
User query
    |
    v
Query embedding
    |
    v
Cosine similarity against chunk vectors
    |
    v
Top-k semantic retrieval results
```

The lexical retrieval implementation remains available
for comparison and future hybrid retrieval experiments.

## Source Provenance

Each embedded chunk preserves its document ID, title,
source path, page number, chunk ID and original chunk text.

Example chunk IDs:

- DOC-001-TEXT-C001
- DOC-004-P002-C003

Chunk IDs are deterministic for identical inputs and
chunking configurations.

## Chunking Configuration

Chunk size and overlap are configurable and measured in words.

The step size is calculated as:

step_size = chunk_size - overlap

Chunk size must be positive. Overlap must be nonnegative
and strictly less than chunk size.

## Embedding Configuration

- Model: BAAI/bge-small-en-v1.5
- Embedding dimensions: 384
- Execution provider: CPUExecutionProvider
- Similarity metric: cosine similarity
- Storage: in-memory Python records

Document passages and queries use the same embedding model.

Vector mathematical operations are implemented manually
in Python for educational purposes.

## Retrieval Comparison

Example query: simultaneous computation

Lexical retrieval returned no matching chunks.

Semantic retrieval returned the following results:

| Chunk ID | Similarity | Extract |
|---|---:|---|
| DOC-004-P002-C003 | 0.8075 | hardware operations in parallel. |
| DOC-004-P002-C002 | 0.7002 | configurable logic elements that can execute hardware operations |
| DOC-004-P001-C001 | 0.6609 | Microcontrollers execute instructions sequentially and can interact |

This demonstrates semantic retrieval of related concepts
without exact keyword overlap.

Similarity scores are not probabilities or guarantees
of relevance.

## Testing

```bash
python -m unittest -v
```

Session 04 verification:

- 8 keyword retrieval tests passed
- 14 ingestion tests passed
- 15 chunking tests passed
- 13 vector mathematics tests passed
- 6 embedding tests passed
- 8 semantic retrieval tests passed
- 64 total automated tests passed

Mock objects are used to test embedding-related application
logic without repeatedly loading the real model.

Manual integration tests also verified real embedding
generation and semantic retrieval.

## Limitations

- Word-based chunking may split sentences.
- Overlapping chunks may produce redundant results.
- Document IDs are assigned manually.
- Image-only scanned PDF extraction is not supported.
- Embeddings are stored in memory and are not persisted.
- Retrieval uses a linear scan rather than a vector index.
- No calibrated relevance threshold is implemented.
- Semantic similarity does not guarantee factual relevance.
- No generation model or external database is connected.
- The application remains a local learning prototype.

## Next Milestone

Introduce vector indexing, metadata filtering, persistent
embedding storage and retrieval performance considerations.