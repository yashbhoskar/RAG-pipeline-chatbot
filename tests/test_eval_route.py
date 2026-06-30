import uuid
import pytest
from unittest.mock import AsyncMock, MagicMock, patch, AsyncMock as AM
from contextlib import asynccontextmanager
from httpx import AsyncClient, ASGITransport
from app.main import app
from app.core.dependencies import get_db
from app.models.db import EvaluationLog, ChatHistory
from app.services.evaluation.evaluator import EvalResult


def _mock_eval_log(turn_id: uuid.UUID):
    log = MagicMock(spec=EvaluationLog)
    log.turn_id = turn_id
    log.faithfulness = 0.9
    log.answer_relevancy = 0.85
    log.context_recall = None
    log.context_precision = None
    log.recall_at_k = None
    log.precision_at_k = 1.0
    return log


def _setup_db_for_get(log_obj):
    async def fake_get_db():
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = log_obj
        mock_db = AsyncMock()
        mock_db.execute = AsyncMock(return_value=mock_result)
        yield mock_db
    return fake_get_db


@pytest.mark.asyncio
async def test_get_eval_returns_metrics():
    turn_id = uuid.uuid4()
    app.dependency_overrides[get_db] = _setup_db_for_get(_mock_eval_log(turn_id))
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(f"/eval/{turn_id}")
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert body["faithfulness"] == 0.9
    assert body["answer_relevancy"] == 0.85
    assert body["context_recall"] is None
    assert body["precision_at_k"] == 1.0


@pytest.mark.asyncio
async def test_get_eval_not_found_returns_404():
    app.dependency_overrides[get_db] = _setup_db_for_get(None)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(f"/eval/{uuid.uuid4()}")
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 404


def _setup_db_for_trigger(turn_obj):
    async def fake_get_db():
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = turn_obj
        mock_db = AsyncMock()
        mock_db.execute = AsyncMock(return_value=mock_result)
        yield mock_db
    return fake_get_db


@pytest.mark.asyncio
async def test_trigger_eval_returns_202():
    turn_id = uuid.uuid4()
    mock_turn = MagicMock(spec=ChatHistory)
    mock_turn.turn_id = turn_id
    mock_turn.question = "What is the penalty?"
    mock_turn.answer = "10% per annum."

    # Build a mock DB session that also handles the upsert inside _run_and_persist
    async def fake_get_db():
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_turn
        mock_db = AsyncMock()
        mock_db.execute = AsyncMock(return_value=mock_result)
        yield mock_db

    # Mock the async session used inside the background task
    mock_bg_session = AsyncMock()
    mock_bg_result = MagicMock()
    mock_bg_result.scalar_one_or_none.return_value = None
    mock_bg_session.execute = AsyncMock(return_value=mock_bg_result)
    mock_bg_session.add = MagicMock()
    mock_bg_session.commit = AsyncMock()
    mock_bg_session.flush = AsyncMock()

    @asynccontextmanager
    async def fake_session_local():
        yield mock_bg_session

    fake_eval_result = EvalResult(faithfulness=0.9, answer_relevancy=0.8)

    app.dependency_overrides[get_db] = fake_get_db
    with (
        patch("app.api.routes.eval.run_evaluation", return_value=fake_eval_result),
        patch("app.api.routes.eval.AsyncSessionLocal", fake_session_local),
    ):
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.post(f"/eval/{turn_id}/trigger")
        finally:
            app.dependency_overrides.clear()

    assert resp.status_code == 202
    body = resp.json()
    # Returns empty EvalMetrics immediately while eval runs in background
    assert body["faithfulness"] is None


@pytest.mark.asyncio
async def test_trigger_eval_turn_not_found_returns_404():
    app.dependency_overrides[get_db] = _setup_db_for_trigger(None)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(f"/eval/{uuid.uuid4()}/trigger")
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 404
