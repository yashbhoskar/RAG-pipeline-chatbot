import uuid
import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from fastapi import HTTPException, Header, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from jose import JWTError, jwt
from app.core.config import settings
from app.core.dependencies import get_db
from app.models.db import ChatSession


@dataclass
class SessionContext:
    user_id: str
    doc_ids: list[uuid.UUID]
    session_id: uuid.UUID


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


async def get_session_context(
    x_session_token: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
    db: AsyncSession = Depends(get_db),
) -> SessionContext:
    # --- Counterparty: session token ---
    if x_session_token:
        token_hash = hash_token(x_session_token)
        result = await db.execute(
            select(ChatSession).where(
                ChatSession.token_hash == token_hash,
                ChatSession.expires_at > datetime.now(timezone.utc).replace(tzinfo=None),
            )
        )
        session = result.scalar_one_or_none()
        if not session:
            raise HTTPException(status_code=401, detail="Invalid or expired session token")
        return SessionContext(
            user_id=session.user_id or "counterparty",
            doc_ids=session.doc_ids or [],
            session_id=session.session_id,
        )

    # --- Internal: JWT Bearer ---
    if authorization and authorization.startswith("Bearer "):
        token = authorization.split(" ", 1)[1]
        try:
            payload = jwt.decode(
                token, settings.jwt_secret, algorithms=[settings.jwt_algorithm]
            )
        except JWTError:
            raise HTTPException(status_code=401, detail="Invalid JWT token")

        user_id = payload.get("sub")
        session_id_str = payload.get("session_id")
        if not user_id or not session_id_str:
            raise HTTPException(status_code=401, detail="JWT missing required claims: sub, session_id")

        try:
            session_id = uuid.UUID(session_id_str)
        except ValueError:
            raise HTTPException(status_code=401, detail="Invalid session_id in JWT")

        result = await db.execute(
            select(ChatSession).where(ChatSession.session_id == session_id)
        )
        session = result.scalar_one_or_none()
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        return SessionContext(
            user_id=user_id,
            doc_ids=session.doc_ids or [],
            session_id=session_id,
        )

    raise HTTPException(status_code=401, detail="No authentication provided")
