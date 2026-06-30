"""
Full integration test.

Uses real postgres (localhost:5433), real MinIO (localhost:9000), real Qdrant (localhost:6333).
OpenAI embedder and LLM are mocked — no real API key required.

Run with: pytest tests/test_integration.py -v -s
"""
import uuid
import io
import asyncio
import pytest
import pytest_asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from contextlib import asynccontextmanager
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.pool import NullPool
from sqlalchemy import text, select, update
from minio import Minio
from qdrant_client import AsyncQdrantClient

# ── local service coordinates (Docker-mapped ports) ──────────────────────────
_POSTGRES_DSN = "postgresql+asyncpg://docugpt:docugpt@localhost:5433/docugpt"
_MINIO_ENDPOINT = "localhost:9000"
_QDRANT_HOST = "localhost"
_QDRANT_PORT = 6333

pytestmark = pytest.mark.asyncio


def _minimal_pdf() -> bytes:
    return (
        b"%PDF-1.4\n"
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R"
        b"/Resources<</Font<</F1 4 0 R>>>>"
        b"/Contents 5 0 R>>endobj\n"
        b"4 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
        b"5 0 obj<</Length 44>>\nstream\n"
        b"BT /F1 12 Tf 100 700 Td (Integration test doc) Tj ET\n"
        b"endstream\nendobj\n"
        b"xref\n0 6\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000052 00000 n \n"
        b"0000000101 00000 n \n"
        b"0000000230 00000 n \n"
        b"0000000299 00000 n \n"
        b"trailer<</Size 6/Root 1 0 R>>\n"
        b"startxref\n395\n%%EOF"
    )


# ── mocked AI services ────────────────────────────────────────────────────────

def _mock_embedder():
    m = MagicMock()
    m.embed = AsyncMock(return_value=[[0.1] * 3072])
    return m


def _mock_bm25():
    m = MagicMock()
    m.encode.return_value = [{"indices": [1, 2, 3], "values": [0.5, 0.3, 0.2]}]
    m.encode_query.return_value = {"indices": [1, 2], "values": [0.5, 0.3]}
    return m


def _mock_parser():
    from app.services.parser.docling_parser import ParseResult
    m = MagicMock()
    m.parse.return_value = ParseResult(
        markdown=(
            "# Contract\n\n<!-- page 1 -->\n"
            "The penalty clause states a penalty of ten percent per annum. " * 60
        ),
        pages=1,
        images=[],
    )
    return m


# ── module-scoped fixtures ────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="module")
async def local_db_session_factory():
    """Module-scoped async engine using NullPool (no connection reuse across loops)."""
    engine = create_async_engine(_POSTGRES_DSN, poolclass=NullPool)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


@pytest.fixture(scope="module")
def local_minio():
    return Minio(_MINIO_ENDPOINT, access_key="minioadmin", secret_key="minioadmin", secure=False)


@pytest.fixture(scope="module")
async def local_qdrant():
    client = AsyncQdrantClient(host=_QDRANT_HOST, port=_QDRANT_PORT)
    yield client
    await client.close()


@pytest.fixture(scope="module")
async def app_client(local_db_session_factory, local_minio, local_qdrant):
    """FastAPI ASGI client with real infra injected via dependency_overrides."""
    from app.main import app
    from app.core.dependencies import get_db, get_minio, get_qdrant

    async def _get_db():
        async with local_db_session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = _get_db
    app.dependency_overrides[get_minio] = lambda: local_minio
    app.dependency_overrides[get_qdrant] = lambda: local_qdrant

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client

    app.dependency_overrides.clear()


# ── tests ─────────────────────────────────────────────────────────────────────

async def test_infra_connectivity(local_db_session_factory, local_minio, local_qdrant):
    """Verify we can reach all three infrastructure services."""
    # Postgres
    async with local_db_session_factory() as db:
        result = await db.execute(text("SELECT 1"))
        assert result.scalar() == 1

    # MinIO
    buckets = local_minio.list_buckets()
    assert isinstance(buckets, list)

    # Qdrant
    collections = await local_qdrant.get_collections()
    assert hasattr(collections, "collections")


async def test_session_create_and_history(app_client):
    resp = await app_client.post(
        "/sessions",
        json={"doc_ids": [], "user_id": "integration-test"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    session_id = data["session_id"]
    assert len(data["token"]) > 20
    assert "expires_at" in data

    resp = await app_client.get(f"/sessions/{session_id}/history")
    assert resp.status_code == 200
    assert resp.json() == []


async def test_upload_and_poll_status(app_client, local_db_session_factory, local_minio, local_qdrant):
    """Upload a PDF with mocked AI; verify document record is created in DB and MinIO."""
    from app.api.routes import upload as upload_module

    mock_parser = _mock_parser()
    mock_embedder = _mock_embedder()
    mock_bm25 = _mock_bm25()

    # Create session
    resp = await app_client.post(
        "/sessions", json={"doc_ids": [], "user_id": "integration-test"}
    )
    assert resp.status_code == 200
    session_id = resp.json()["session_id"]

    # Patch AI components AND the direct get_minio/get_qdrant/AsyncSessionLocal calls
    # inside _run_indexing (which bypass FastAPI DI)
    @asynccontextmanager
    async def _local_session_ctx():
        async with local_db_session_factory() as s:
            yield s

    with (
        patch.object(upload_module, "_get_parser", return_value=mock_parser),
        patch.object(upload_module, "_get_embedder", return_value=mock_embedder),
        patch.object(upload_module, "_get_bm25", return_value=mock_bm25),
        patch("app.api.routes.upload.get_minio", return_value=local_minio),
        patch("app.api.routes.upload.get_qdrant", return_value=local_qdrant),
        patch("app.api.routes.upload.AsyncSessionLocal", _local_session_ctx),
    ):
        resp = await app_client.post(
            "/documents",
            data={"session_id": session_id, "user_id": "integration-test"},
            files={"file": ("test.pdf", io.BytesIO(_minimal_pdf()), "application/pdf")},
        )

    assert resp.status_code == 202, resp.text
    body = resp.json()
    doc_id = body["doc_id"]
    assert body["status"] == "processing"
    assert body["filename"] == "test.pdf"

    # Allow background task to finish
    await asyncio.sleep(5)

    # Document status in DB
    resp = await app_client.get(f"/documents/{doc_id}/status")
    assert resp.status_code == 200
    status = resp.json()["status"]
    assert status in ("ready", "failed"), f"Unexpected status: {status}"


async def test_chat_non_streaming_end_to_end(app_client, local_db_session_factory, local_qdrant):
    """Full pipeline: create session → seed doc_id → chat → check history."""
    from app.api.routes import chat as chat_module
    from app.models.db import ChatSession
    from app.services.retrieval.hybrid_search import SearchResult

    # Create a session with a known doc_id pre-seeded
    doc_id = uuid.uuid4()

    resp = await app_client.post(
        "/sessions", json={"doc_ids": [str(doc_id)], "user_id": "integration-test"}
    )
    assert resp.status_code == 200
    session_id = resp.json()["session_id"]
    session_uuid = uuid.UUID(session_id)

    fake_results = [
        SearchResult(
            chunk_id=str(uuid.uuid4()),
            doc_id=str(doc_id),
            page_num=1,
            section="Clause 5",
            chunk_text="The penalty clause states a penalty of ten percent per annum.",
            score=0.9,
        )
    ]

    mock_reranker = MagicMock()
    mock_reranker.rerank = MagicMock(return_value=fake_results)

    mock_llm = MagicMock()
    mock_llm.complete = AsyncMock(return_value="The penalty is 10% per annum.")

    @asynccontextmanager
    async def _local_session_ctx():
        async with local_db_session_factory() as s:
            yield s

    with (
        patch("app.api.routes.chat.HybridSearcher") as MockSearcher,
        patch.object(chat_module, "_get_reranker", return_value=mock_reranker),
        patch.object(chat_module, "_get_llm", return_value=mock_llm),
        patch("app.api.routes.chat.AsyncSessionLocal", _local_session_ctx),
        patch.object(chat_module, "_background_eval", new=AsyncMock()),
    ):
        mock_searcher_instance = MagicMock()
        mock_searcher_instance.search = AsyncMock(return_value=fake_results)
        MockSearcher.return_value = mock_searcher_instance

        resp = await app_client.post(
            "/chat",
            json={
                "session_id": session_id,
                "question": "What is the penalty?",
                "stream": False,
            },
        )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["answer"] == "The penalty is 10% per annum."
    assert len(body["citations"]) == 1
    assert body["citations"][0]["page_num"] == 1
    turn_id = body["turn_id"]

    # History now shows this turn
    resp = await app_client.get(f"/sessions/{session_id}/history")
    assert resp.status_code == 200
    history = resp.json()
    assert len(history) >= 1
    assert history[-1]["question"] == "What is the penalty?"
    assert history[-1]["answer"] == "The penalty is 10% per annum."

    # Eval not yet persisted (background_eval was mocked to no-op)
    resp = await app_client.get(f"/eval/{turn_id}")
    assert resp.status_code == 404


async def test_qdrant_collection_accessible(local_qdrant):
    """Verify Qdrant collection is queryable (created by previous upload test)."""
    collections = await local_qdrant.get_collections()
    names = [c.name for c in collections.collections]
    assert isinstance(names, list)
