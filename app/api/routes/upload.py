import uuid
from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update
from app.core.dependencies import get_db, AsyncSessionLocal, get_minio, get_qdrant
from app.models.db import Document, ChatSession
from app.models.schemas import UploadResponse, DocumentStatus
from app.services.storage.minio_client import MinioStorage
from app.services.parser.docling_parser import DoclingParser
from app.services.chunking.semantic_chunker import SemanticChunker
from app.services.embedding.openai_embedder import OpenAIEmbedder, BM25Encoder
from app.services.retrieval.qdrant_store import QdrantStore
from app.services.indexing import index_document

router = APIRouter()

_parser: DoclingParser | None = None
_chunker: SemanticChunker | None = None
_embedder: OpenAIEmbedder | None = None
_bm25: BM25Encoder | None = None


def _get_parser() -> DoclingParser:
    global _parser
    if _parser is None:
        _parser = DoclingParser()
    return _parser


def _get_chunker() -> SemanticChunker:
    global _chunker
    if _chunker is None:
        _chunker = SemanticChunker()
    return _chunker


def _get_embedder() -> OpenAIEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = OpenAIEmbedder()
    return _embedder


def _get_bm25() -> BM25Encoder:
    global _bm25
    if _bm25 is None:
        _bm25 = BM25Encoder()
    return _bm25


async def _run_indexing(
    doc_id: uuid.UUID,
    pdf_bytes: bytes,
    filename: str,
    session_id: uuid.UUID,
    user_id: str,
) -> None:
    minio_client = get_minio()
    storage = MinioStorage(minio_client)
    storage.ensure_buckets()
    qdrant_client = get_qdrant()
    qdrant_store = QdrantStore(qdrant_client)
    await qdrant_store.ensure_collection()

    async with AsyncSessionLocal() as db:
        await index_document(
            doc_id=doc_id,
            pdf_bytes=pdf_bytes,
            filename=filename,
            session_id=session_id,
            user_id=user_id,
            db=db,
            storage=storage,
            parser=_get_parser(),
            chunker=_get_chunker(),
            embedder=_get_embedder(),
            bm25=_get_bm25(),
            qdrant=qdrant_store,
        )

    # Append doc_id to the session's doc_ids list after successful indexing
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(ChatSession).where(ChatSession.session_id == session_id)
        )
        session = result.scalar_one_or_none()
        if session:
            existing = list(session.doc_ids or [])
            if doc_id not in existing:
                existing.append(doc_id)
            await db.execute(
                update(ChatSession)
                .where(ChatSession.session_id == session_id)
                .values(doc_ids=existing)
            )
            await db.commit()


@router.post("", response_model=UploadResponse, status_code=202)
async def upload_document(
    session_id: uuid.UUID = Form(...),
    user_id: str = Form(default="anonymous"),
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: AsyncSession = Depends(get_db),
):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    result = await db.execute(
        select(ChatSession).where(ChatSession.session_id == session_id)
    )
    if not result.scalar_one_or_none():
        raise HTTPException(status_code=404, detail="Session not found")

    doc_id = uuid.uuid4()
    pdf_bytes = await file.read()

    doc = Document(
        doc_id=doc_id,
        session_id=session_id,
        user_id=user_id,
        filename=file.filename,
        minio_path=f"{doc_id}/{file.filename}",
        status="processing",
    )
    db.add(doc)
    await db.commit()

    background_tasks.add_task(
        _run_indexing,
        doc_id=doc_id,
        pdf_bytes=pdf_bytes,
        filename=file.filename,
        session_id=session_id,
        user_id=user_id,
    )

    return UploadResponse(doc_id=doc_id, status="processing", filename=file.filename)


@router.get("/{doc_id}/status", response_model=DocumentStatus)
async def document_status(
    doc_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Document).where(Document.doc_id == doc_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return DocumentStatus(doc_id=doc.doc_id, status=doc.status, page_count=doc.page_count)
