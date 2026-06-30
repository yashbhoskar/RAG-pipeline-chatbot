import uuid
import logging
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import update
from app.services.parser.docling_parser import DoclingParser
from app.services.chunking.semantic_chunker import SemanticChunker
from app.services.embedding.openai_embedder import OpenAIEmbedder, BM25Encoder
from app.services.retrieval.qdrant_store import QdrantStore, ChunkWithVectors
from app.services.storage.minio_client import MinioStorage
from app.models.db import Document, DocumentChunk

log = logging.getLogger(__name__)


async def index_document(
    doc_id: uuid.UUID,
    pdf_bytes: bytes,
    filename: str,
    session_id: uuid.UUID,
    user_id: str,
    db: AsyncSession,
    storage: MinioStorage,
    parser: DoclingParser,
    chunker: SemanticChunker,
    embedder: OpenAIEmbedder,
    bm25: BM25Encoder,
    qdrant: QdrantStore,
) -> None:
    try:
        storage.upload_pdf(str(doc_id), filename, pdf_bytes)
        parse_result = parser.parse(pdf_bytes)
        log.info("[index] doc=%s pages=%d markdown_chars=%d", doc_id, parse_result.pages, len(parse_result.markdown))

        for img in parse_result.images:
            storage.upload_artifact(
                str(doc_id), f"page_{img.page_num}.png", img.data, "image/png"
            )
        storage.upload_artifact(
            str(doc_id), "content.md",
            parse_result.markdown.encode("utf-8"), "text/markdown",
        )

        chunks = chunker.chunk(parse_result.markdown)
        log.info("[index] doc=%s chunks=%d", doc_id, len(chunks))
        if not chunks:
            log.warning("[index] doc=%s produced 0 chunks — markdown may be empty", doc_id)
            await db.execute(
                update(Document)
                .where(Document.doc_id == doc_id)
                .values(status="ready", page_count=parse_result.pages)
            )
            await db.commit()
            return

        chunk_texts = [c.text for c in chunks]
        dense_vecs = await embedder.embed(chunk_texts)
        sparse_vecs = bm25.encode(chunk_texts)

        qdrant_chunks = []
        chunk_records = []
        for chunk, dense, sparse in zip(chunks, dense_vecs, sparse_vecs):
            cid = uuid.uuid4()
            qdrant_chunks.append(ChunkWithVectors(
                chunk_id=str(cid),
                doc_id=str(doc_id),
                page_num=chunk.page_num,
                section=chunk.section,
                chunk_text=chunk.text,
                dense=dense,
                sparse=sparse,
            ))
            chunk_records.append(DocumentChunk(
                chunk_id=cid,
                doc_id=doc_id,
                qdrant_id=str(cid),
                page_num=chunk.page_num,
                section=chunk.section,
                chunk_text=chunk.text,
            ))

        await qdrant.upsert_chunks(qdrant_chunks)

        for cr in chunk_records:
            db.add(cr)

        await db.execute(
            update(Document)
            .where(Document.doc_id == doc_id)
            .values(status="ready", page_count=parse_result.pages)
        )
        await db.commit()

    except Exception:
        await db.execute(
            update(Document)
            .where(Document.doc_id == doc_id)
            .values(status="failed")
        )
        await db.commit()
        raise
