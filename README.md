# RAG Research Assistant

A Python-based research assistant being developed to answer engineering
questions using retrieved document evidence and traceable source references.

## Current Status

Session 03: Document ingestion, chunking and lexical retrieval.

Implemented features:

- UTF-8 text document ingestion
- PDF text extraction
- File validation and error handling
- Document IDs and source metadata
- PDF page-level provenance
- Fixed-size word-based chunking
- Configurable chunk size and overlap
- Deterministic chunk IDs
- Keyword-overlap relevance scoring
- Top-K retrieval and ranking
- Document-level and chunk-level retrieval comparison
- Automated unit and integration testing

## Technology Stack

- Python 3.12
- pypdf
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
├── test_ingestion.py
├── test_chunking.py
├── test_retrieval_demo.py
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

## Usage

Original keyword retrieval demonstration:

```bash
python retrieval_demo.py
```

File ingestion and retrieval demonstration:

```bash
python ingestion_demo.py
```

Document-level and chunk-level retrieval comparison:

```bash
python chunking_demo.py
```

## Architecture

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
Chunk records and unique chunk IDs
          |
          v
Keyword retrieval and ranking
```

Each chunk preserves its original document ID, title, source path
and page number.

Example chunk IDs:

- DOC-001-TEXT-C001
- DOC-004-P002-C003

Chunk IDs are deterministic for the same inputs and chunking
configuration.

## Chunking Configuration

The implementation supports configurable chunk size and overlap,
measured in words.

The step size is calculated as:

step_size = chunk_size - overlap

Chunk size must be positive. Overlap must be nonnegative and
strictly less than chunk size.

## Testing

```bash
python -m unittest -v
```

Session 03 verification:

- 8 retrieval tests passed
- 14 ingestion tests passed
- 15 chunking tests passed
- 37 total automated tests passed

## Limitations

- Retrieval relies on exact keyword matches.
- Word-based chunking may split sentences.
- Overlapping chunks may produce redundant retrieval results.
- Document IDs are assigned manually.
- Image-only scanned PDF extraction is not supported.
- Embeddings and vector indexing are not implemented.
- No generation model or external database is connected.
- The application is a local learning prototype.

## Next Milestone

Introduce embeddings, vector mathematics, normalization and cosine
similarity to support semantic retrieval.