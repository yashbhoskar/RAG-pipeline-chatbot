# DocuGPT — RAG Document Q&A Microservice Design

**Date:** 2026-06-29  
**Stack:** FastAPI · Qdrant · Postgres · MinIO · OpenAI · Docling  
**Scope:** Standalone microservice, Docker Compose, later patched into eSign workflow

---

## Overview

A RAG-based document Q&A microservice for the eSign platform. Counterparties and internal users can upload PDFs and ask precise, grounded questions. Answers are strictly sourced from the uploaded documents — no outside knowledge.

Scale: ~1000 users, 2-3 docs per session, 60-70 pages max.

---

## Infrastructure

For development, DocuGPT runs its own Postgres and MinIO instances via Docker Compose. Will be patched to share eSign's instances later via env vars.

| Service | Purpose |
|---|---|
| `docugpt-api` | FastAPI application |
| `qdrant` | Vector DB (dense + sparse hybrid search) |
| `postgres` | Metadata, sessions, chat history, eval logs |
| `minio` | Raw PDFs + Docling-parsed artifacts |

---

## Project Structure

```
docugpt/
├── api/
│   ├── routes/         # upload, chat, session, eval
│   └── middleware/     # auth (session-token + JWT)
├── services/
│   ├── parser/         # Docling + OCR (multilingual)
│   ├── storage/        # MinIO + Postgres clients
│   ├── embedding/      # OpenAI text-embedding-3-large
│   ├── chunking/       # Semantic chunker (500-800 tokens, 100 overlap)
│   ├── retrieval/      # Qdrant hybrid search + cross-encoder reranker
│   ├── generation/     # GPT-4.1 streaming client
│   ├── context/        # Context assembler + citation builder
│   └── evaluation/     # RAGAS + Recall@k / Precision@k
├── models/
│   ├── db.py           # SQLAlchemy ORM
│   └── schemas.py      # Pydantic schemas
├── core/
│   └── config.py       # pydantic-settings
└── docker-compose.yml
```

---

## Database Schema (Postgres)

```sql
documents       (doc_id, session_id, user_id, filename, page_count, minio_path, status, created_at)
document_chunks (chunk_id, doc_id, qdrant_id, page_num, section, chunk_text)
chat_sessions   (session_id, user_id, doc_ids[], token_hash, expires_at, created_at)
chat_history    (turn_id, session_id, question, answer, retrieved_chunk_ids[], created_at)
evaluation_logs (eval_id, turn_id, faithfulness, answer_relevancy, context_recall,
                 context_precision, recall_at_k, precision_at_k, created_at)
```

---

## Data Flow

### Upload
1. PDF → MinIO (`docugpt-raw` bucket)
2. Docling parses → Markdown + JSON + Images (OCR for scanned, Tesseract with Indian lang packs)
3. Images → MinIO (`docugpt-artifacts` bucket)
4. Semantic chunker → chunks (500-800 tokens, 100 overlap; tables kept whole)
5. OpenAI `text-embedding-3-large` → dense vectors
6. FastEmbed BM25 → sparse vectors
7. Upsert to Qdrant (payload: doc_id, page_num, section, chunk_text)
8. Postgres: insert `documents` + `document_chunks` rows

### Query
1. Auth middleware → `SessionContext(user_id, doc_ids)`
2. Fetch last 5 turns from `chat_history` for multi-turn context
3. Qdrant hybrid search (dense + BM25, filtered by doc_ids, RRF score merge)
4. Cross-encoder reranker (`cross-encoder/mmarco-mMiniLMv2-L12-H384`) → top 5 chunks
5. Context assembler → chunks + page refs + citation map
6. GPT-4.1 with strict grounding prompt → SSE stream to client
7. Async: store turn in `chat_history`, trigger evaluation

---

## API Endpoints

```
POST /sessions                      Create session, register doc_ids
POST /documents/upload              Upload + parse + index PDF
GET  /documents/{doc_id}/status     Parsing/indexing progress

POST /chat                          Q&A — streaming SSE (configurable via stream: bool)
     Body: { session_id, question, stream }
     Response: SSE { token } stream → final { answer, citations, confidence }

GET  /sessions/{session_id}/history Conversation turns
GET  /eval/{session_id}             Aggregated eval metrics
GET  /eval/{turn_id}/detail         Per-turn eval breakdown
```

---

## Auth

| User | Mechanism | How |
|---|---|---|
| Counterparty | `session_token` (UUID, 24hr expiry) | eSign calls `POST /sessions` to register token + doc_ids |
| Internal | JWT Bearer | Validated against shared secret / eSign auth service |

Both resolve to `SessionContext(user_id, doc_ids, expires_at)` before hitting any route.

---

## Evaluation (Async, Non-Blocking)

Runs after each Q&A turn. Results stored in `evaluation_logs`.

| Metric | Method |
|---|---|
| Faithfulness | RAGAS — answer claims grounded in context |
| Answer Relevancy | RAGAS — answer addresses the question |
| Context Recall | RAGAS — ground truth coverage by retrieved chunks |
| Context Precision | RAGAS — retrieved chunk relevance ratio |
| Recall@k | Custom — relevant chunks retrieved / total relevant |
| Precision@k | Custom — relevant chunks in top-k / k |

"Relevant" threshold: cross-encoder score ≥ 0.5 (configurable).

---

## Key Constraints

- Answers must be strictly grounded — system prompt forbids outside knowledge
- Documents: PDF only (native + scanned), multilingual including Indian languages
- Embeddings: OpenAI `text-embedding-3-large`
- LLM: GPT-4.1 (streaming, configurable)
- Chunking: 500-800 tokens, 100 token overlap, tables preserved whole
- Retrieval: top-5 after reranking
- Dev infra: standalone Postgres + MinIO in Docker Compose, swappable via env vars
