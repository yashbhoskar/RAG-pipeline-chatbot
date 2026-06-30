import uuid
from datetime import datetime
from sqlalchemy import Column, String, Integer, Float, DateTime, ForeignKey, Text, ARRAY
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "docugpt_documents"

    doc_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    user_id = Column(String, nullable=False)
    filename = Column(String, nullable=False)
    page_count = Column(Integer, nullable=True)
    minio_path = Column(String, nullable=False)
    status = Column(String, default="processing")  # processing | ready | failed
    created_at = Column(DateTime, default=datetime.utcnow)

    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete")


class DocumentChunk(Base):
    __tablename__ = "docugpt_document_chunks"

    chunk_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    doc_id = Column(UUID(as_uuid=True), ForeignKey("docugpt_documents.doc_id"), nullable=False, index=True)
    qdrant_id = Column(String, nullable=False)
    page_num = Column(Integer, nullable=False)
    section = Column(String, nullable=True)
    chunk_text = Column(Text, nullable=False)

    document = relationship("Document", back_populates="chunks")


class ChatSession(Base):
    __tablename__ = "docugpt_chat_sessions"

    session_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String, nullable=True)
    doc_ids = Column(ARRAY(UUID(as_uuid=True)), nullable=False)
    token_hash = Column(String, nullable=True, unique=True, index=True)
    expires_at = Column(DateTime, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    history = relationship("ChatHistory", back_populates="session", cascade="all, delete")


class ChatHistory(Base):
    __tablename__ = "docugpt_chat_history"

    turn_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(UUID(as_uuid=True), ForeignKey("docugpt_chat_sessions.session_id"), nullable=False, index=True)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    retrieved_chunk_ids = Column(ARRAY(UUID(as_uuid=True)), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    session = relationship("ChatSession", back_populates="history")
    evaluation = relationship("EvaluationLog", back_populates="turn", uselist=False)


class EvaluationLog(Base):
    __tablename__ = "docugpt_evaluation_logs"

    eval_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    turn_id = Column(UUID(as_uuid=True), ForeignKey("docugpt_chat_history.turn_id"), nullable=False, unique=True)
    faithfulness = Column(Float, nullable=True)
    answer_relevancy = Column(Float, nullable=True)
    context_recall = Column(Float, nullable=True)
    context_precision = Column(Float, nullable=True)
    recall_at_k = Column(Float, nullable=True)
    precision_at_k = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    turn = relationship("ChatHistory", back_populates="evaluation")
