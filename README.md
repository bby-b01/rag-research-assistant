# RAG Research Assistant

A Python-based research assistant being developed to answer engineering
questions using retrieved document evidence and traceable source references.

## Current Status

Session 02: Document ingestion and lexical retrieval.

Implemented features:

- UTF-8 text document ingestion
- PDF text extraction
- Document IDs and source metadata
- PDF page-level provenance
- Keyword-overlap relevance scoring
- Document filtering and Top-K ranking
- File validation and exception handling
- Integrated document ingestion and retrieval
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
├── retrieval_demo.py
├── test_ingestion.py
├── test_retrieval_demo.py
└── fixtures/
    ├── Arduino GPIO.txt
    ├── Embedded Systems.pdf
    ├── FPGA Architecture.txt
    └── PWM Signals.txt
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

Run the original retrieval demonstration:

```bash
python retrieval_demo.py
```

Run the integrated document ingestion and retrieval demonstration:

```bash
python ingestion_demo.py
```

The application loads four synthetic engineering documents into five
searchable records and accepts a search query.

## Architecture

Documents are extracted through ingestion.py and converted into
structured records containing:

- Document ID
- Title
- Source
- Page number, where applicable
- Extracted text

Records are passed to the retrieval module for keyword-overlap
scoring, filtering and ranking.

## Testing

```bash
python -m unittest -v
```

Session 02 verification:

- 8 retrieval tests passed
- 14 ingestion and integration tests passed
- 22 total automated tests passed

## Limitations

- Retrieval relies on exact keyword matches.
- Document IDs are assigned manually.
- Image-only scanned PDF extraction is not supported.
- Empty PDF pages are skipped.
- Document chunking and semantic embeddings are not implemented.
- No generation model or external database is connected.
- The application is a local learning prototype, not a production service.

## Next Milestone

Implement document chunking, configurable chunk size and overlap,
stable chunk IDs and source provenance.