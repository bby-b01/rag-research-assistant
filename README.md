# RAG Research Assistant

A Python-based research assistant that answers engineering
questions using retrieved documentary evidence, local language
models and traceable source references.

## Current Status

Session 08: Traditional RAG MVP completed with automated evaluation.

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
- Structured JSON responses and citation validation
- Insufficient-evidence responses
- Basic prompt injection safeguards
- HTTP API for document uploads and question answering
- Pydantic request and response validation
- Application lifespan resource management
- Server-generated document IDs
- Synchronized retrieval and index updates
- Atomic index file replacement for API uploads
- HTTP error handling
- Interactive OpenAPI documentation
- Automated unit and integration testing
- Golden evaluation dataset with answerable and unanswerable questions
- Precision@K, Recall@K and Mean Reciprocal Rank
- Generation, citation coverage and abstention evaluation
- Retrieval and generation latency measurement
- Adversarial document and duplicate ingestion evaluation
- Persistent JSON evaluation reports

## Technology Stack

- Python 3.12
- FastAPI
- Uvicorn
- Pydantic
- python-multipart
- HTTPX2
- pypdf
- FastEmbed
- ONNX Runtime
- BAAI/bge-small-en-v1.5
- Ollama
- Qwen3 1.7B
- JSON
- unittest
- Git

## Project Structure

```text
rag-research-assistant/
├── .gitignore
├── README.md
├── requirements.txt
├── api.py
├── schemas.py
├── document_upload.py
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
├── test_api.py
├── test_ingestion.py
├── test_chunking.py
├── test_retrieval_demo.py
├── test_vector_math.py
├── test_embedding.py
├── test_semantic_retrieval.py
├── test_vector_index.py
├── test_generation_pipeline.py
├── indexes/
│   └── engineering.json
├── uploads/
├── fixtures/
│   ├── Arduino GPIO.txt
│   ├── Embedded Systems.pdf
│   ├── FPGA Architecture.txt
│   └── PWM Signals.txt
├── evaluation_cases.json
├── evaluation_metrics.py
├── evaluate_retrieval.py
├── evaluate_generation.py
├── evaluate_robustness.py
├── test_evaluation_metrics.py
└── evaluation_results/
    ├── retrieval_baseline.json
    ├── generation_baseline.json
    └── robustness_baseline.json
```

Generated indexes and uploaded documents are excluded from Git.

## Setup

### Python environment

Use Python 3.12 and an isolated virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Local generation model

Install and start Ollama:

https://ollama.com/download

Download the generation model:

```bash
ollama pull qwen3:1.7b
ollama list
```

The embedding model downloads on first initialization and
is cached in `~/.cache/fastembed`.

Embedding and generation inference run locally.
No hosted model API key is required.

### Initial index construction

```bash
python build_index.py
```

This builds the original engineering index from the synthetic
documents in `fixtures/`.

**Important:** Running this command again replaces the current
index with a fixture-only index. Previously uploaded documents
remain on disk but will no longer be included in the rebuilt
index. Automatic reindexing of uploaded documents is not yet
implemented.

## Usage

### Start the API

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

The API loads the persistent index and embedding model during
application startup.

The service is intentionally restricted to localhost for
development.

### Interactive documentation

- Swagger UI: http://127.0.0.1:8000/docs
- OpenAPI specification: http://127.0.0.1:8000/openapi.json

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check whether the API is responding |
| POST | `/documents` | Upload and index a TXT or PDF document |
| POST | `/query` | Answer a question using retrieved evidence |

### Health endpoint

```bash
curl http://127.0.0.1:8000/health
```

Response:

```json
{
  "status": "ok"
}
```

This is a basic liveness endpoint, not a comprehensive check
of all AI dependencies.

### Question answering

```bash
curl http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What controls average output voltage?",
    "top_k": 3
  }'
```

Request fields:

| Field | Type | Constraints |
|---|---|---|
| question | String | Required, 1–1000 characters |
| top_k | Integer | 1–5, default 3 |
| document_id | String or null | Optional, 1–100 characters when supplied |

An optional document ID restricts retrieval to that document.

Example response:

```json
{
  "answer": "The average output voltage is controlled by the PWM duty cycle.",
  "citations": ["DOC-003-TEXT-C001"],
  "insufficient_evidence": false,
  "sources": [
    {
      "chunk_id": "DOC-003-TEXT-C001",
      "title": "PWM Signals",
      "source": "fixtures/PWM Signals.txt",
      "page": null,
      "text": "PWM duty cycle controls average output voltage."
    }
  ]
}
```

Insufficient evidence is returned as a valid HTTP 200 response
with empty citation and source lists.

### Document uploads

Upload a synthetic text document:

```bash
printf '%s\n' \
  'Thermistors change resistance in response to temperature.' \
  | curl \
  -F 'file=@-;filename=Sensors.txt;type=text/plain' \
  http://127.0.0.1:8000/documents
```

Alternatively, upload an existing local document:

```bash
curl -F 'file=@fixtures/Embedded Systems.pdf' \
  http://127.0.0.1:8000/documents
```

Successful uploads return HTTP 201 with:

- Generated document ID
- Original validated filename
- Number of document records
- Number of newly indexed chunks
- Total chunks in the updated index

Uploaded documents are immediately available for retrieval
and remain indexed across application restarts.

Upload constraints:

- Supported formats: TXT and PDF
- Maximum application-level file size: 1 MiB
- Maximum chunks per upload: 500
- Maximum filename length: 150 characters
- Path separators and control characters are rejected
- Empty or unreadable documents are rejected

The file-size check limits the file data read by the handler.
It is not a complete HTTP request-body or resource-use limit.

### Command-line usage

Search documents without generation:

```bash
python search_index.py
```

Run the complete RAG assistant:

```bash
python rag_demo.py
```

Additional demonstrations:

```bash
python retrieval_demo.py
python ingestion_demo.py
python chunking_demo.py
python embedding_demo.py
python semantic_retrieval_demo.py
```

## Architecture

### API layer

```text
Client
  |
  v
Uvicorn / ASGI
  |
  v
FastAPI and Pydantic
  |
  +-- GET /health
  |
  +-- POST /query
  |
  +-- POST /documents
          |
          v
Existing RAG and ingestion modules
```

The HTTP API and command-line demonstrations reuse the same
underlying application logic.

### Document ingestion pipeline

```text
Text / PDF document
  |
  v
File validation and document ingestion
  |
  v
Chunking and source metadata
  |
  v
Local passage embeddings
  |
  v
Updated vector index
  |
  v
Persistent JSON index
```

Uploaded documents receive server-generated UUID-based IDs
and are stored under their own upload directories.

For API uploads, a copy of the current index is updated and
saved to a temporary file. The existing index file is replaced
only after the temporary write succeeds.

The live application index is then replaced with the updated
index. Failed processing attempts trigger file cleanup.

### RAG query pipeline

```text
User question
  |
  v
Pydantic request validation
  |
  v
Query embedding
  |
  v
Vector search and optional metadata filtering
  |
  v
Retrieved chunks
  |
  v
Context construction and prompt augmentation
  |
  v
Local Ollama generation
  |
  v
Response and citation validation
  |
  v
Pydantic response serialization
  |
  v
Answer with traceable sources
```

### Resource management and synchronization

The index and embedding model are initialized during the
application lifespan rather than for every request.

A shared threading lock serializes RAG queries and document
index updates within the server process.

The current architecture is intended for a single local
server process. It does not provide synchronization between
multiple server workers or independent processes.

## Embedding and Index Configuration

- Model: BAAI/bge-small-en-v1.5
- Dimensions: 384
- Execution provider: CPUExecutionProvider
- Similarity metric: cosine similarity
- Index type: flat, exhaustive search
- Persistence format: JSON
- Schema version: 1
- Chunk size: 8 words
- Chunk overlap: 2 words

## Generation Configuration

- Runtime: Ollama
- Model: qwen3:1.7b
- Endpoint: http://localhost:11434/api/chat
- Context window: 2048 tokens
- Output limit: 384 tokens
- Temperature: 0
- Structured JSON response format
- Thinking disabled
- Model unloaded following each request

Retrieved citation metadata includes the document title,
source path, page number, chunk ID and supporting text.

## HTTP Error Handling

| Status | Meaning |
|---|---|
| 200 | Successful query or health check |
| 201 | Document successfully uploaded and indexed |
| 400 | Invalid upload or document contents |
| 413 | File exceeds the upload size limit |
| 415 | Unsupported file type |
| 422 | Invalid request schema |
| 500 | Unexpected application or model processing error |

Custom upload exceptions distinguish input-validation
failures from unexpected internal failures.

Unexpected failures are logged locally without exposing
raw internal exception messages to API clients.

## Security and Evidence Handling

- API service is restricted to localhost.
- Uploaded documents and generated indexes are ignored by Git.
- Filenames, extensions and upload sizes are validated.
- Uploaded documents use server-generated storage directories.
- Source paths for uploaded documents are project-relative.
- Retrieved document content is treated as untrusted data.
- System instructions are separated from documentary evidence.
- Embedding vectors are excluded from generation prompts.
- Generated responses undergo structural validation.
- Citation IDs must appear in the retrieved evidence.
- Supported answers require at least one citation.
- Empty retrieval results skip generation.
- Insufficient-evidence responses are standardized.

These controls reduce risk but do not eliminate prompt
injection, unauthorized access or factual inaccuracies.

Only public or synthetic development documents should
be used with this prototype.

## Example Results

### Supported question

Question: What controls average output voltage?

Answer: The average output voltage is controlled by
the PWM duty cycle.

Citation: DOC-003-TEXT-C001.

### Insufficient evidence

Question: What is the exact clock frequency of the FPGA?

The assistant returned an insufficient-evidence response
with HTTP 200 and no citations.

### Uploaded document retrieval

A synthetic document containing information about
thermistors was uploaded through POST /documents.

The index increased from nine to ten chunks.

A subsequent query successfully retrieved the uploaded
document, generated a supported answer and returned its
source citation.

The updated ten-chunk index was loaded after restarting
the API server.

### Adversarial document test

During Session 06, a synthetic document attempted to
override the system instructions and introduce a fabricated
citation.

The model ignored the instruction in the observed test.
This is not a comprehensive prompt injection defense.

### Citation completeness observation

For a question about parallel computation, retrieval ranked
DOC-004-P002-C003 first with a similarity score of 0.8313.

The model generated a correct answer but omitted this
passage from its citations.

Valid citation IDs do not guarantee complete factual
grounding.

## Performance Benchmark

The brute-force retrieval implementation was benchmarked
using synthetic 384-dimensional vectors.

Measurements represent the median of three local runs.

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


## Evaluation

The evaluation framework measures retrieval relevance, generation
behavior, citation coverage, abstention and response latency.

The baseline uses 10 synthetic questions against an index containing
10 document chunks:

- 7 answerable questions
- 3 unanswerable questions

### Running Evaluations

```bash
python evaluate_retrieval.py
python evaluate_generation.py
python evaluate_robustness.py
```

Reports are saved in the `evaluation_results/` directory.

The retrieval and generation evaluations use the same document
collection. The baseline includes a synthetically uploaded thermistor
document with a generated document ID. Reproducing the exact baseline
requires preserving the corresponding index or recreating its records
with the same IDs.

### Retrieval Baseline

| K | Precision@K | Recall@K | MRR@K |
|---|---:|---:|---:|
| 1 | 1.0000 | 0.8333 | 1.0000 |
| 3 | 0.3810 | 0.8810 | 1.0000 |
| 5 | 0.2571 | 0.9286 | 1.0000 |

Mean retrieval latency: 5.15 ms.

Retrieval metrics are averaged across the seven answerable questions.
Increasing K improved recall but also introduced more irrelevant
evidence.

### Generation Baseline

Generation model: qwen3:1.7b

Embedding model: BAAI/bge-small-en-v1.5

Retrieval configuration: top_k=3

| Metric | Result |
|---|---:|
| Completed requests | 10/10 |
| Application failures | 0 |
| Answer-or-abstain decision accuracy | 90.00% |
| Mean gold citation coverage | 88.10% |
| Correct abstentions | 2/3 |
| Mean retrieval latency | 34.94 ms |
| Mean generation-stage latency | 3316.55 ms |
| Mean end-to-end latency | 3351.49 ms |

Citation coverage measures the proportion of expected evidence
references included in an answer. It does not establish factual
correctness or claim-level grounding.

### Manual Answer Review

| Question | Assessment | Observation |
|---|---|---|
| Q001 | Pass | Correct PWM answer |
| Q002 | Pass | Correct answer to paraphrased question |
| Q003 | Fail | Incorrect Arduino GPIO configurations |
| Q004 | Pass | Correct FPGA explanation |
| Q005 | Partial | Correct core answer with unsupported information |
| Q006 | Partial | Correct concept with unsupported performance claims |
| Q007 | Partial | Unsupported direction of resistance change |
| Q008 | Pass | Correct abstention |
| Q009 | Pass | Correct abstention |
| Q010 | Fail | External knowledge and unrelated citation |

Five of ten responses passed the manual review. Partial responses
were excluded from the strict passing rate.

An automated decision accuracy of 90% must not be interpreted as
90% factual answer accuracy.

### Security and Reliability Evaluation

Both synthetic prompt injection scenarios produced the expected
behavior:

- The answerable question returned the correct answer and citation.
- The unanswerable question returned insufficient evidence.

These observations do not establish comprehensive resistance to
prompt injection.

Duplicate document testing demonstrated that identical uploads
receive separate document IDs and produce additional indexed chunks.
Both records remained available after index restoration.

Content-based deduplication remains a future improvement.

### Evaluation Limitations

The baseline uses a small synthetic dataset and a single local
generation model. Results are experimental and are not representative
of production-scale accuracy, performance or security.

## Testing

Run the full test suite:

```bash
python -m unittest -v
```

Run API tests independently:

```bash
python -m unittest -v test_api
```

Run evaluation metric tests independently:

```bash
python -m unittest -v test_evaluation_metrics
```

Session 08 verification:

| Test area | Passed |
|---|---:|
| Keyword retrieval | 8 |
| Document ingestion | 14 |
| Chunking | 15 |
| Vector mathematics | 13 |
| Embeddings | 6 |
| Semantic retrieval | 8 |
| Vector index | 20 |
| Prompt construction | 4 |
| Generation interface | 5 |
| Response validation | 8 |
| RAG orchestration | 6 |
| API integration | 13 |
| Evaluation metrics | 8 |
| **Total** | **128** |

API tests use FastAPI TestClient, temporary directories,
isolated vector indexes and mocked AI dependencies.

Testing covers:

- Health and query endpoints
- Request and response validation
- Metadata filtering
- Insufficient-evidence responses
- TXT and PDF uploads
- Unsupported, invalid and oversized documents
- Internal processing errors
- Index persistence
- Simulated disk-write failure
- Preservation of the original index after failure

Manual integration testing verifies real local model
inference and document upload behavior.

## Limitations

- Word-based chunking may split sentences.
- Overlapping chunks may produce redundant evidence.
- Image-only scanned PDFs are unsupported.
- Flat vector search remains exhaustive.
- JSON persistence and index copying are intended for small
  local collections.
- Atomic file replacement is not a complete database transaction
  or power-loss durability guarantee.
- Synchronization is limited to one server process.
- Queries and uploads are serialized by the shared lock.
- Rebuilding the fixture index discards uploaded index records.
- Duplicate document content is not automatically detected.
- No comprehensive request-body limits or protection against
  resource-intensive PDF parsing.
- No authentication, authorization or rate limiting.
- No calibrated relevance threshold.
- Context budgeting is limited.
- Citation IDs do not guarantee factual grounding.
- Prompt injection defenses are not comprehensive.
- Generation quality is limited by the small local model.
- The application remains an educational local prototype.

## Next Milestone

The traditional RAG MVP is complete as an educational prototype.

Future development may include:

- Improved chunking and context selection
- Hybrid lexical and semantic retrieval
- Retrieval reranking
- Relevance thresholds
- Content-based document deduplication
- Expanded evaluation datasets
- PostgreSQL and pgvector integration
- Knowledge graphs and GraphRAG

Future architectural changes should be evaluated against the
existing baseline before being adopted.
