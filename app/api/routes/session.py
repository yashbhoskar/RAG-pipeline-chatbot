import uuid
import secrets
from datetime import datetime, timedelta, timezone
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.core.dependencies import get_db
from app.models.db import ChatSession, ChatHistory
from app.models.schemas import SessionCreate, SessionResponse, HistoryTurn
from app.api.middleware.auth import hash_token

router = APIRouter()


@router.post("", response_model=SessionResponse)
async def create_session(
    payload: SessionCreate,
    db: AsyncSession = Depends(get_db),
):
    token = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    expires_at = now + timedelta(hours=payload.expires_in_hours)

    session = ChatSession(
        doc_ids=payload.doc_ids,
        user_id=payload.user_id,
        token_hash=hash_token(token),
        expires_at=expires_at,
    )
    db.add(session)
    await db.commit()
    await db.refresh(session)

    return SessionResponse(
        session_id=session.session_id,
        token=token,
        expires_at=expires_at,
    )


@router.get("/{session_id}/history", response_model=list[HistoryTurn])
async def get_history(
    session_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(ChatHistory)
        .where(ChatHistory.session_id == session_id)
        .order_by(ChatHistory.created_at)
    )
    turns = result.scalars().all()
    if not turns:
        # Return empty list — session may exist but have no turns yet
        return []
    return [
        HistoryTurn(
            turn_id=t.turn_id,
            question=t.question,
            answer=t.answer,
            created_at=t.created_at,
        )
        for t in turns
    ]
