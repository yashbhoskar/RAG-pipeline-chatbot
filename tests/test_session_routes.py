import uuid
import pytest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock
from httpx import AsyncClient, ASGITransport
from app.main import app
from app.core.dependencies import get_db
from app.models.db import ChatSession


def _mock_db_for_create(session_id: uuid.UUID):
    """Returns a mock DB that simulates a successful session insert."""
    async def fake_get_db():
        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        async def fake_refresh(obj):
            obj.session_id = session_id

        mock_db.refresh = AsyncMock(side_effect=fake_refresh)
        yield mock_db

    return fake_get_db


def _mock_db_for_history(turns: list):
    async def fake_get_db():
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = turns
        mock_db = AsyncMock()
        mock_db.execute = AsyncMock(return_value=mock_result)
        yield mock_db

    return fake_get_db


@pytest.mark.asyncio
async def test_create_session_returns_token_and_session_id():
    session_id = uuid.uuid4()
    app.dependency_overrides[get_db] = _mock_db_for_create(session_id)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/sessions",
                json={"doc_ids": [str(uuid.uuid4())], "user_id": "test-user"},
            )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert "token" in body
    assert "session_id" in body
    assert "expires_at" in body
    assert len(body["token"]) > 20


@pytest.mark.asyncio
async def test_create_session_default_expiry_24h():
    session_id = uuid.uuid4()
    app.dependency_overrides[get_db] = _mock_db_for_create(session_id)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/sessions", json={"doc_ids": []})
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    expires = datetime.fromisoformat(body["expires_at"])
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    diff = expires - now
    assert timedelta(hours=23) < diff < timedelta(hours=25)


@pytest.mark.asyncio
async def test_get_history_empty_returns_empty_list():
    app.dependency_overrides[get_db] = _mock_db_for_history([])
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(f"/sessions/{uuid.uuid4()}/history")
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.asyncio
async def test_get_history_returns_turns():
    mock_turn = MagicMock()
    mock_turn.turn_id = uuid.uuid4()
    mock_turn.question = "What is the penalty?"
    mock_turn.answer = "10% per month."
    mock_turn.created_at = datetime.now(timezone.utc).replace(tzinfo=None)

    app.dependency_overrides[get_db] = _mock_db_for_history([mock_turn])
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(f"/sessions/{uuid.uuid4()}/history")
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    turns = resp.json()
    assert len(turns) == 1
    assert turns[0]["question"] == "What is the penalty?"
    assert turns[0]["answer"] == "10% per month."
