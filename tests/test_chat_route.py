import uuid
import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from httpx import AsyncClient, ASGITransport
from app.main import app
from app.core.dependencies import get_db
from app.services.retrieval.hybrid_search import SearchResult


SESSION_ID = uuid.uuid4()
DOC_ID = uuid.uuid4()


def _mock_session(doc_ids=None):
    s = MagicMock()
    s.session_id = SESSION_ID
    # Use explicit None check so empty list is preserved
    s.doc_ids = [DOC_ID] if doc_ids is None else doc_ids
    return s


def _search_result():
    return SearchResult(
        chunk_id=str(uuid.uuid4()),
        doc_id=str(DOC_ID),
        page_num=3,
        section="Clause 5",
        chunk_text="The penalty is 10% per annum as per clause 5.",
        score=0.92,
    )


def _setup_db(session_obj, history_rows=None):
    async def fake_get_db():
        mock_result_session = MagicMock()
        mock_result_session.scalar_one_or_none.return_value = session_obj

        mock_result_history = MagicMock()
        mock_result_history.scalars.return_value.all.return_value = history_rows or []

        call_count = 0

        async def execute_side_effect(query):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return mock_result_session
            return mock_result_history

        mock_db = AsyncMock()
        mock_db.execute = AsyncMock(side_effect=execute_side_effect)
        mock_db.add = MagicMock()

        async def fake_refresh(obj):
            if not getattr(obj, "turn_id", None):
                obj.turn_id = uuid.uuid4()

        mock_db.commit = AsyncMock()
        mock_db.refresh = AsyncMock(side_effect=fake_refresh)
        yield mock_db

    return fake_get_db


@pytest.mark.asyncio
async def test_chat_no_stream_returns_json():
    from app.api.routes import chat as chat_module

    mock_results = [_search_result()]
    mock_complete = AsyncMock(return_value="The penalty is 10% per annum.")

    app.dependency_overrides[get_db] = _setup_db(_mock_session())

    with pytest.MonkeyPatch().context() as mp:
        # Patch HybridSearcher where chat.py resolves it
        class FakeSearcher:
            def __init__(self, *a, **kw):
                pass
            async def search(self, *a, **kw):
                return mock_results

        mp.setattr("app.api.routes.chat.HybridSearcher", FakeSearcher)

        mock_reranker = MagicMock()
        mock_reranker.rerank = MagicMock(return_value=mock_results)
        mp.setattr(chat_module, "_get_reranker", lambda: mock_reranker)

        mock_llm = MagicMock()
        mock_llm.complete = mock_complete
        mp.setattr(chat_module, "_get_llm", lambda: mock_llm)

        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.post(
                    "/chat",
                    json={
                        "session_id": str(SESSION_ID),
                        "question": "What is the penalty?",
                        "stream": False,
                    },
                )
        finally:
            app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "The penalty is 10% per annum."
    assert len(body["citations"]) == 1
    assert body["citations"][0]["page_num"] == 3


@pytest.mark.asyncio
async def test_chat_session_not_found_returns_404():
    app.dependency_overrides[get_db] = _setup_db(None)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/chat",
                json={"session_id": str(uuid.uuid4()), "question": "Q", "stream": False},
            )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_chat_no_docs_returns_400():
    app.dependency_overrides[get_db] = _setup_db(_mock_session(doc_ids=[]))
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/chat",
                json={"session_id": str(SESSION_ID), "question": "Q", "stream": False},
            )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_chat_stream_returns_sse_events():
    from app.api.routes import chat as chat_module

    mock_results = [_search_result()]

    async def fake_stream(ctx, q):
        for token in ["The ", "penalty ", "is ", "10%."]:
            yield token

    app.dependency_overrides[get_db] = _setup_db(_mock_session())

    with pytest.MonkeyPatch().context() as mp:
        class FakeSearcher:
            def __init__(self, *a, **kw):
                pass
            async def search(self, *a, **kw):
                return mock_results

        mp.setattr("app.api.routes.chat.HybridSearcher", FakeSearcher)

        mock_reranker = MagicMock()
        mock_reranker.rerank = MagicMock(return_value=mock_results)
        mp.setattr(chat_module, "_get_reranker", lambda: mock_reranker)

        mock_llm = MagicMock()
        mock_llm.stream = fake_stream
        mp.setattr(chat_module, "_get_llm", lambda: mock_llm)

        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                async with client.stream(
                    "POST",
                    "/chat",
                    json={"session_id": str(SESSION_ID), "question": "Q", "stream": True},
                ) as resp:
                    assert resp.status_code == 200
                    assert "text/event-stream" in resp.headers["content-type"]
                    body = await resp.aread()
        finally:
            app.dependency_overrides.clear()

    lines = body.decode().split("\n")
    data_lines = [l for l in lines if l.startswith("data:") and l != "data: [DONE]"]
    events = [json.loads(l[len("data: "):]) for l in data_lines]

    token_events = [e for e in events if "token" in e]
    done_events = [e for e in events if e.get("done")]

    assert len(token_events) == 4
    assert "".join(e["token"] for e in token_events) == "The penalty is 10%."
    assert len(done_events) == 1
    assert "citations" in done_events[0]
    assert "turn_id" in done_events[0]
