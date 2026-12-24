# RAG Research Assistant

A Python-based research assistant being developed to answer engineering
questions using retrieved document evidence and traceable source references.

## Current Status

Session 05: Persistent vector indexing and semantic retrieval.

Implemented features:

- UTF-8 text and PDF document ingestion
- File validation and error handling
- Document IDs and page-level provenance
- Configurable word-based chunking and overlap
- Deterministic chunk IDs
- Keyword-based and semantic retrieval
- Vector mathematics and cosine similarity
- Local document and query embeddings
- In-memory flat vector index
- Duplicate chunk ID detection
- Metadata filtering
- Persistent JSON index storage
- Embedding model compatibility validation
- Automated unit and integration testing

## Technology Stack

- Python 3.12
- pypdf
- FastEmbed
- ONNX Runtime
- BAAI/bge-small-en-v1.5
- JSON
- pathlib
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
├── vector_index.py
├── build_index.py
├── search_index.py
├── test_ingestion.py
├── test_chunking.py
├── test_retrieval_demo.py
├── test_vector_math.py
├── test_embedding.py
├── test_semantic_retrieval.py
├── test_vector_index.py
├── indexes/
│   └── engineering.json (generated, ignored by Git)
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
cached in `~/.cache/fastembed`.

Embedding generation runs locally using the CPU.
No API key or paid embedding service is required.

## Usage

Build the persistent document index:

```bash
python build_index.py
```

Search the existing index:

```bash
python search_index.py
```

Enter a question and optionally a document ID to restrict retrieval.

The index must be rebuilt when the source documents, chunking
configuration or embedding model change.

## Additional Demonstrations

```bash
python retrieval_demo.py
python ingestion_demo.py
python chunking_demo.py
python embedding_demo.py
python semantic_retrieval_demo.py
```

## Architecture

### Index Construction

```text
Text and PDF documents
          |
          v
Document ingestion
          |
          v
Document chunking and source metadata
          |
          v
Local passage embedding model
          |
          v
VectorIndex
          |
          v
Persistent JSON index
```

### Query Pipeline

```text
Load persistent JSON index
          |
          v
Validate model compatibility
          |
          v
Generate query embedding
          |
          v
Optional metadata filtering
          |
          v
Exact cosine similarity search
          |
          v
Top-k ranked chunks and source references
```

Document embeddings are generated during index construction rather
than every time a user asks a question.

## Source Provenance

Every indexed chunk preserves its document ID, title,
source path, page number, chunk ID and text.

Example chunk IDs:

- DOC-001-TEXT-C001
- DOC-004-P002-C003

Chunk IDs are deterministic for identical inputs and chunking configurations.

## Chunking Configuration

The implementation uses configurable word-based chunking.

Step size = chunk size - overlap

The current index demonstration uses a chunk size of 8 words
and an overlap of 2 words.

## Embedding and Index Configuration

- Model: BAAI/bge-small-en-v1.5
- Dimensions: 384
- Execution provider: CPUExecutionProvider
- Similarity metric: cosine similarity
- Index type: flat, exhaustive search
- Persistence format: JSON
- Schema version: 1

The saved index includes the embedding model name, dimensions,
schema version and embedded chunk records.

Generated indexes are excluded from Git.

## Retrieval Comparison

Example query: simultaneous computation

Lexical retrieval returned no matching chunks.

Semantic retrieval returned:

| Chunk ID | Similarity | Extract |
|---|---:|---|
| DOC-004-P002-C003 | 0.8075 | hardware operations in parallel. |
| DOC-004-P002-C002 | 0.7002 | configurable logic elements that can execute hardware operations |
| DOC-004-P001-C001 | 0.6609 | Microcontrollers execute instructions sequentially and can interact |

Filtered and unfiltered searches reproduced these results
after loading persisted embeddings.

Similarity scores are not probabilities or guarantees of relevance.

## Performance Benchmark

The original brute-force retrieval implementation was
benchmarked locally using synthetic 384-dimensional vectors.
Measurements represent the median of three search runs.

| Number of vectors | Search time |
|---:|---:|
| 100 | 4.02 ms |
| 1,000 | 37.46 ms |
| 5,000 | 188.17 ms |
| 10,000 | 375.38 ms |

The benchmark excludes embedding generation and demonstrates
approximately linear scoring growth as the collection increases.

These are local measurements, not production performance guarantees.

## Testing

```bash
python -m unittest -v
```

Session 05 verification:

- 8 keyword retrieval tests passed
- 14 ingestion tests passed
- 15 chunking tests passed
- 13 vector mathematics tests passed
- 6 embedding tests passed
- 8 semantic retrieval tests passed
- 20 vector index tests passed
- 84 total automated tests passed

Testing covers input validation, metadata preservation,
ranking, filtering, duplicate records, model compatibility,
serialization and deserialization.

Manual integration testing also verified real embedding
generation, persistent storage and retrieval.

## Limitations

- Word-based chunking may split sentences.
- Overlapping chunks may produce redundant results.
- Document IDs are assigned manually.
- Image-only scanned PDF extraction is unsupported.
- The flat index still uses exhaustive similarity comparisons.
- JSON storage is intended for small local collections.
- Index writes are not transactional.
- Source changes do not automatically trigger reindexing.
- No calibrated relevance threshold is implemented.
- Semantic similarity does not guarantee factual relevance.
- No generation model or external database is connected.
- The application remains a local learning prototype.

## Next Milestone

Integrate a generation model, construct prompts using retrieved
document context, preserve citations and implement
insufficient-evidence responses.