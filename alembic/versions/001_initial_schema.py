"""initial schema

Revision ID: 001
Revises:
Create Date: 2026-06-30
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "docugpt_documents",
        sa.Column("doc_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("filename", sa.String(), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=True),
        sa.Column("minio_path", sa.String(), nullable=False),
        sa.Column("status", sa.String(), server_default="processing"),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_table(
        "docugpt_document_chunks",
        sa.Column("chunk_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("doc_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("docugpt_documents.doc_id"), nullable=False),
        sa.Column("qdrant_id", sa.String(), nullable=False),
        sa.Column("page_num", sa.Integer(), nullable=False),
        sa.Column("section", sa.String(), nullable=True),
        sa.Column("chunk_text", sa.Text(), nullable=False),
    )
    op.create_table(
        "docugpt_chat_sessions",
        sa.Column("session_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", sa.String(), nullable=True),
        sa.Column("doc_ids", postgresql.ARRAY(postgresql.UUID(as_uuid=True)), nullable=False),
        sa.Column("token_hash", sa.String(), nullable=True, unique=True),
        sa.Column("expires_at", sa.DateTime(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_table(
        "docugpt_chat_history",
        sa.Column("turn_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("session_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("docugpt_chat_sessions.session_id"), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column("retrieved_chunk_ids", postgresql.ARRAY(postgresql.UUID(as_uuid=True)), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_table(
        "docugpt_evaluation_logs",
        sa.Column("eval_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("turn_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("docugpt_chat_history.turn_id"), nullable=False, unique=True),
        sa.Column("faithfulness", sa.Float(), nullable=True),
        sa.Column("answer_relevancy", sa.Float(), nullable=True),
        sa.Column("context_recall", sa.Float(), nullable=True),
        sa.Column("context_precision", sa.Float(), nullable=True),
        sa.Column("recall_at_k", sa.Float(), nullable=True),
        sa.Column("precision_at_k", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_docugpt_documents_session_id", "docugpt_documents", ["session_id"])
    op.create_index("ix_docugpt_document_chunks_doc_id", "docugpt_document_chunks", ["doc_id"])
    op.create_index("ix_docugpt_chat_sessions_token_hash", "docugpt_chat_sessions", ["token_hash"])
    op.create_index("ix_docugpt_chat_history_session_id", "docugpt_chat_history", ["session_id"])


def downgrade() -> None:
    op.drop_index("ix_docugpt_chat_history_session_id", "docugpt_chat_history")
    op.drop_index("ix_docugpt_chat_sessions_token_hash", "docugpt_chat_sessions")
    op.drop_index("ix_docugpt_document_chunks_doc_id", "docugpt_document_chunks")
    op.drop_index("ix_docugpt_documents_session_id", "docugpt_documents")
    op.drop_table("docugpt_evaluation_logs")
    op.drop_table("docugpt_chat_history")
    op.drop_table("docugpt_chat_sessions")
    op.drop_table("docugpt_document_chunks")
    op.drop_table("docugpt_documents")
