# RAG Research Assistant

A Python-based research assistant being developed to answer engineering
questions using retrieved document evidence and traceable source references.

## Current Status

Session 01: Basic lexical retrieval prototype.

The current implementation supports:

- Text tokenization and normalization
- Keyword-overlap relevance scoring
- Document filtering and ranking
- Configurable Top-K retrieval
- Synthetic document metadata
- Automated unit testing

LLM generation, document ingestion, embeddings and vector indexing
have not yet been implemented.

## Technology Stack

- Python 3.12
- Python standard library
- venv
- unittest
- Git

## Project Structure

```text
rag-research-assistant/
├── .gitignore
├── README.md
├── retrieval_demo.py
└── test_retrieval_demo.py
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

No external dependencies are currently required.

## Usage

```bash
python retrieval_demo.py
```

The demonstration ranks three synthetic engineering documents using
keyword overlap.

## Testing

```bash
python -m unittest -v
```

Session 01 verification: all eight automated tests passed.

## Limitations

- Documents are currently hardcoded.
- Retrieval relies on exact word matches.
- Semantic similarity is not supported.
- No generation model or external database is connected.

## Next Milestone

Implement text and PDF document ingestion while preserving
document IDs, titles, page numbers and source metadata.