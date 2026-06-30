import uuid
from datetime import datetime
from typing import Optional
from pydantic import BaseModel


class SessionCreate(BaseModel):
    doc_ids: list[uuid.UUID]
    user_id: Optional[str] = None
    expires_in_hours: int = 24


class SessionResponse(BaseModel):
    session_id: uuid.UUID
    token: str
    expires_at: datetime


class UploadResponse(BaseModel):
    doc_id: uuid.UUID
    status: str
    filename: str


class DocumentStatus(BaseModel):
    doc_id: uuid.UUID
    status: str
    page_count: Optional[int]


class ChatRequest(BaseModel):
    session_id: uuid.UUID
    question: str
    stream: bool = True


class Citation(BaseModel):
    chunk_id: uuid.UUID
    doc_id: uuid.UUID
    page_num: int
    excerpt: str


class ChatResponse(BaseModel):
    turn_id: uuid.UUID
    answer: str
    citations: list[Citation]
    confidence: float


class HistoryTurn(BaseModel):
    turn_id: uuid.UUID
    question: str
    answer: str
    created_at: datetime


class EvalMetrics(BaseModel):
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_recall: Optional[float] = None
    context_precision: Optional[float] = None
    recall_at_k: Optional[float] = None
    precision_at_k: Optional[float] = None
