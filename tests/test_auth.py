import uuid
import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock
from fastapi import HTTPException
from jose import jwt
from app.api.middleware.auth import get_session_context, hash_token, SessionContext
from app.core.config import settings


def _make_db_session(token_hash: str, doc_ids=None, user_id="user-123"):
    s = MagicMock()
    s.token_hash = token_hash
    s.expires_at = datetime.utcnow() + timedelta(hours=1)
    s.user_id = user_id
    s.doc_ids = doc_ids or [uuid.uuid4()]
    s.session_id = uuid.uuid4()
    return s


def _make_db(session_obj):
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = session_obj
    mock_db = MagicMock()
    mock_db.execute = AsyncMock(return_value=mock_result)
    return mock_db


@pytest.mark.asyncio
async def test_session_token_valid_returns_context():
    token = "valid-test-token"
    db_session = _make_db_session(hash_token(token))
    db = _make_db(db_session)

    ctx = await get_session_context(x_session_token=token, authorization=None, db=db)

    assert isinstance(ctx, SessionContext)
    assert ctx.user_id == "user-123"
    assert ctx.session_id == db_session.session_id


@pytest.mark.asyncio
async def test_session_token_invalid_raises_401():
    db = _make_db(None)  # token not found in DB
    with pytest.raises(HTTPException) as exc:
        await get_session_context(x_session_token="bad-token", authorization=None, db=db)
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_jwt_valid_returns_context():
    session_id = uuid.uuid4()
    db_session = MagicMock()
    db_session.session_id = session_id
    db_session.doc_ids = [uuid.uuid4()]
    db = _make_db(db_session)

    token = jwt.encode(
        {"sub": "internal-user", "session_id": str(session_id)},
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )

    ctx = await get_session_context(
        x_session_token=None,
        authorization=f"Bearer {token}",
        db=db,
    )

    assert ctx.user_id == "internal-user"
    assert ctx.session_id == session_id


@pytest.mark.asyncio
async def test_jwt_invalid_signature_raises_401():
    db = _make_db(None)
    with pytest.raises(HTTPException) as exc:
        await get_session_context(
            x_session_token=None,
            authorization="Bearer bad.jwt.token",
            db=db,
        )
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_jwt_missing_claims_raises_401():
    db = _make_db(None)
    # JWT with no session_id claim
    token = jwt.encode({"sub": "user"}, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    with pytest.raises(HTTPException) as exc:
        await get_session_context(
            x_session_token=None,
            authorization=f"Bearer {token}",
            db=db,
        )
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_no_auth_raises_401():
    db = _make_db(None)
    with pytest.raises(HTTPException) as exc:
        await get_session_context(x_session_token=None, authorization=None, db=db)
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_session_token_takes_priority_over_jwt():
    token = "counterparty-token"
    db_session = _make_db_session(hash_token(token), user_id="counterparty")
    db = _make_db(db_session)

    # Both headers present — session token should win
    ctx = await get_session_context(
        x_session_token=token,
        authorization="Bearer some.jwt.token",
        db=db,
    )
    assert ctx.user_id == "counterparty"
