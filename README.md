# Semantic Search Engine (RAG)

A lightweight, async Retrieval-Augmented Generation (RAG) API built with **FastAPI**, **LangChain**, **Google Gemini**, and **Pinecone**. It ingests PDF documents into a vector index and streams grounded, source-cited answers to user queries.

---

## Architecture

The application follows a layered architecture that separates API routing, dependency wiring, business logic, prompt templates, and vector database access:

```text
app/
├── main.py                      # FastAPI app & lifespan (vector DB init, auto-seeding, cleanup)
├── core/
│   └── config.py                # Pydantic Settings (LLM, Embedding, and Vector Store configs)
├── api/
│   ├── dependencies.py          # Cached model singletons & FastAPI Annotated dependencies
│   └── v1/
│       ├── router.py            # V1 API router aggregation
│       └── endpoints/
│           └── query.py         # GET /query streaming endpoint
├── service/
│   ├── document_service.py      # PdfLoader: lazy PDF loading, chunking, rate-limited batch upserts
│   └── search_service.py        # SearchService: retrieval, context formatting, LCEL streaming
├── prompts/
│   └── system.py                # Grounded system prompt with inline citation rules
└── database/
    └── vector/
        ├── base.py              # BaseVectorRepository (ABC)
        └── pinecone.py          # AsyncPineconeRepository implementation
```

### Request & Data Flow

1. **Startup (Lifespan)** — `app/main.py`
   - Initializes `AsyncPineconeRepository` and stores it on `app.state.vector_db`.
   - Calls `vector_db.is_empty()`. If the Pinecone index has `0` vectors, it automatically runs `PdfLoader.load_document()` on `data/sample.pdf`.
   - Cleanly closes the vector store connection on shutdown.

2. **Ingestion Pipeline** — `app/service/document_service.py`
   - Streams PDF pages lazily with `PyPDFLoader.alazy_load()` to keep memory usage low.
   - Offloads CPU-bound `RecursiveCharacterTextSplitter.split_documents()` to a worker thread via `asyncio.to_thread()`.
   - Groups chunks into batches (`BATCH_SIZE`) and upserts them concurrently under an `asyncio.Semaphore(MAX_CONCURRENT_EMBEDDING_MODEL_REQUESTS)` with a configurable `DELAY_BETWEEN_REQUESTS` sleep.

3. **Query & Streaming Pipeline** — `app/api/v1/endpoints/query.py` & `app/service/search_service.py`
   - `GET /query?query=...` invokes `SearchService.search(query)`.
   - `SearchService` retrieves top-$k$ relevant chunks via `vector_store.as_retriever().ainvoke(query)`.
   - `format_context()` formats each chunk with its `doc.id` and source filename, then streams tokens from the LCEL chain (`prompt | llm | StrOutputParser()`) directly through FastAPI's `StreamingResponse`.

---

## Key Architectural Insights

- **Repository Abstraction over Vector DBs**: `BaseVectorRepository` (`app/database/vector/base.py`) defines a clean async contract (`upsert`, `search`, `delete`, `as_retriever`, `is_empty`, `close`). `SearchService` and `PdfLoader` depend only on this interface, making it straightforward to swap Pinecone for another vector store (e.g., Qdrant, pgvector, or Chroma) without touching service logic.
- **Rate-Limit-Resilient Ingestion**: Embedding APIs enforce strict Requests-Per-Minute (RPM) and Tokens-Per-Minute (TPM) quotas. `PdfLoader` combines bounded batching (`BATCH_SIZE`), concurrency throttling (`Semaphore`), and inter-request pacing (`DELAY_BETWEEN_REQUESTS`) to avoid `429` bursts during large PDF ingestion.
- **Non-Blocking Async Execution**: Even though `RecursiveCharacterTextSplitter` is synchronous, wrapping it in `asyncio.to_thread()` keeps the FastAPI event loop responsive while PDF pages are being streamed and embedded.
- **End-to-End Token Streaming**: Combining LangChain's `.astream()` with FastAPI's `StreamingResponse` minimizes time-to-first-token (TTFT) for the client instead of buffering the full LLM response.
- **Strict Grounding & Hallucination Guardrails**: `SYSTEM_PROMPT` (`app/prompts/system.py`) wraps retrieved chunks in a `<context>` block, forbids outside knowledge, requires `[Source ID]` citations, and defines an explicit fallback response when the answer is missing from the retrieved documents.
- **Singleton Resource Reuse**: `get_llm()` and `get_embedding_model()` in `app/api/dependencies.py` use `@lru_cache(maxsize=1)` so model clients are instantiated once and reused across requests, while `AsyncPineconeRepository` is managed once in the FastAPI lifespan.

---

## Setup & Running

### 1. Prerequisites
- Python `3.12.3` (see `pyproject.toml`)
- A Google Gemini API key
- A Pinecone account & serverless index

### 2. Environment Configuration
Create a `.env` file in the project root with the variables expected by `app/core/config.py`:

```env
# LLM & Embeddings (Google Gemini)
LLM_MODEL=gemini-2.5-flash
LLM_API_KEY=your_google_api_key
EMBEDDING_MODEL=models/gemini-embedding-001
OUTPUT_DIMENSIONALITY=1024

# Chunking & Rate Limiting
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
BATCH_SIZE=20
MAX_CONCURRENT_EMBEDDING_MODEL_REQUESTS=1
DELAY_BETWEEN_REQUESTS=2

# Vector Store (Pinecone)
VECTOR_STORE_NAME=semantic-search-engine
VECTOR_STORE_API_KEY=your_pinecone_api_key
INDEX_HOST=your_pinecone_index_host
```

### 3. Create the Pinecone Index (Optional)
If you haven't created an index yet, update `setup_pinecone.py` to use your API key from the environment and run:

```bash
python setup_pinecone.py
```

### 4. Start the API Server

**Locally:**
```bash
fastapi dev app/main.py
```

**With Docker:**
```bash
docker build -t semantic-search-engine .
docker run -d --name semantic-search-engine-container -p 8000:8000 --env-file .env semantic-search-engine:latest
```

### 5. Query the Engine
```bash
curl "http://localhost:8000/query?query=What+is+this+document+about%3F"
```
