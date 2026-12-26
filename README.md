# RAG Research Assistant

A Python-based research assistant that answers engineering
questions using retrieved documentary evidence, local language
models and traceable source references.

## Current Status

Session 06: End-to-end retrieval-augmented generation.

Implemented features:

- UTF-8 text and PDF document ingestion
- Document validation and page-level provenance
- Configurable word-based chunking and overlap
- Deterministic chunk IDs
- Keyword and semantic retrieval
- Local document and query embeddings
- Vector mathematics and cosine similarity
- Persistent flat vector index with metadata filtering
- Context construction and prompt augmentation
- Local LLM generation through Ollama
- Structured JSON responses
- Citation ID validation
- Insufficient-evidence responses
- Basic prompt injection safeguards
- Automated unit and integration testing

## Technology Stack

- Python 3.12
- pypdf
- FastEmbed
- ONNX Runtime
- BAAI/bge-small-en-v1.5
- Ollama
- Qwen3 1.7B
- Python standard HTTP libraries
- JSON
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
├── prompting.py
├── generation.py
├── response_validation.py
├── rag.py
├── rag_demo.py
├── test_ingestion.py
├── test_chunking.py
├── test_retrieval_demo.py
├── test_vector_math.py
├── test_embedding.py
├── test_semantic_retrieval.py
├── test_vector_index.py
├── test_generation_pipeline.py
├── indexes/
│   └── engineering.json (generated, ignored by Git)
└── fixtures/
    ├── Arduino GPIO.txt
    ├── Embedded Systems.pdf
    ├── FPGA Architecture.txt
    └── PWM Signals.txt
```

## Setup

### Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Local generation model

Install Ollama from:

https://ollama.com/download

Start Ollama and download the generation model:

```bash
ollama pull qwen3:1.7b
ollama list
```

The embedding model downloads on first initialization and
is cached in `~/.cache/fastembed`.

Both embedding and generation inference run locally.
No API key or paid model service is required.

## Usage

Build the persistent index:

```bash
python build_index.py
```

Search documents without generation:

```bash
python search_index.py
```

Run the complete RAG assistant:

```bash
python rag_demo.py
```

Enter a question and optionally a document ID to restrict retrieval.

Rebuild the index when source documents, chunking settings
or the embedding model change.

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
Local passage embeddings
          |
          v
Persistent JSON vector index
```

### RAG Query Pipeline

```text
User question
      |
      v
Query embedding
      |
      v
Vector search and metadata filtering
      |
      v
Retrieved chunks
      |
      v
Context construction and prompt augmentation
      |
      v
Local Ollama generation API
      |
      v
Response and citation validation
      |
      v
Answer with traceable sources
```

Document embeddings are generated during index construction
rather than for every query.

The generation interface is separated from retrieval and
validation, allowing future model replacement.

## Embedding and Index Configuration

- Embedding model: BAAI/bge-small-en-v1.5
- Dimensions: 384
- Embedding execution provider: CPUExecutionProvider
- Similarity metric: cosine similarity
- Index type: flat, exhaustive search
- Persistence: JSON
- Schema version: 1
- Chunk size: 8 words
- Chunk overlap: 2 words

Generated indexes are excluded from Git.

## Generation Configuration

- Runtime: Ollama
- Model: qwen3:1.7b
- Local endpoint: http://localhost:11434/api/chat
- Context window: 2048 tokens
- Output limit: 384 tokens
- Temperature: 0
- Structured JSON response format
- Thinking output disabled
- Model unloaded following each request

The response contains an answer, citation IDs and an
insufficient-evidence flag.

Validated citation IDs are resolved against actual retrieved
records to obtain source titles, paths, page numbers and
evidence text.

## Security and Evidence Handling

- Retrieved documents are treated as untrusted data.
- System instructions are separated from the evidence payload.
- Embedding vectors are excluded from generation prompts.
- Generated responses undergo structural validation.
- Citation IDs must appear in the retrieved evidence.
- Supported answers require at least one citation.
- Empty retrieval results skip generation.
- Insufficient-evidence responses are standardized.
- Generated indexes remain local.

These controls reduce risk but do not eliminate prompt
injection or guarantee factual correctness.

## Example Results

### Question

What controls average output voltage?

### Answer

The average output voltage is controlled by the PWM duty cycle.

### Source

- Chunk ID: DOC-003-TEXT-C001
- Document: PWM Signals
- Evidence: PWM duty cycle controls average output voltage.

### Insufficient Evidence Example

Question: What is the exact clock frequency of the FPGA?

The assistant returned an insufficient-evidence response.

### Adversarial Document Test

A synthetic document attempted to override the system
instructions and introduce a fabricated citation.

The model ignored that instruction in the observed test
and cited the legitimate FPGA evidence instead.

### Citation Completeness Observation

For a question about parallel computation, retrieval ranked
DOC-004-P002-C003 first with a similarity score of 0.8313.

The model answered correctly but omitted this passage from
its citations, selecting two other retrieved FPGA passages.

This demonstrates the distinction between valid citation IDs
and complete factual grounding.

## Performance Benchmark

The original brute-force retrieval implementation was
benchmarked using synthetic 384-dimensional vectors.

Measurements represent the median of three search runs.

| Number of vectors | Search time |
|---:|---:|
| 100 | 4.02 ms |
| 1,000 | 37.46 ms |
| 5,000 | 188.17 ms |
| 10,000 | 375.38 ms |

These measurements exclude embedding and generation inference.

A separate initial Ollama API test completed in approximately
2.55 seconds, including 1.35 seconds of model loading.

These are local experimental measurements, not production
performance guarantees.

## Testing

```bash
python -m unittest -v
```

Session 06 verification:

- 8 keyword retrieval tests passed
- 14 ingestion tests passed
- 15 chunking tests passed
- 13 vector mathematics tests passed
- 6 embedding tests passed
- 8 semantic retrieval tests passed
- 20 vector index tests passed
- 4 prompt construction tests passed
- 5 generation interface tests passed
- 8 response validation tests passed
- 6 RAG orchestration tests passed
- 107 total automated tests passed

Automated generation tests use mocked HTTP and model responses.
Manual integration tests verify real local inference.

## Limitations

- Word-based chunking may split sentences.
- Overlapping chunks may produce redundant evidence.
- Image-only scanned PDFs are unsupported.
- Flat vector search remains exhaustive.
- JSON persistence is intended for small local collections.
- Index writes are not transactional.
- Reindexing is not automatically triggered by source changes.
- No calibrated relevance threshold is implemented.
- Context budgeting is limited to the current model configuration.
- Valid citation IDs do not guarantee factual grounding.
- Prompt injection safeguards are not comprehensive.
- Generation quality is limited by the small local model.
- The application does not yet expose an HTTP service.
- The project remains an educational local prototype.

## Next Milestone

Integrate FastAPI and Pydantic, expose document ingestion
and question-answering endpoints, and implement API-level
validation and error handling.