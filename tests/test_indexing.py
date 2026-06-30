import uuid
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from app.services.indexing import index_document


def _make_parse_result(pages=5, chunks=2):
    from app.services.parser.docling_parser import ParseResult, ImageArtifact
    img = ImageArtifact(page_num=1, data=b"fakepng")
    return ParseResult(
        markdown="# Doc\n\nSome text here " * 50,
        pages=pages,
        images=[img],
    )


def _make_chunk(text="chunk text " * 40, page_num=1):
    from app.services.chunking.semantic_chunker import Chunk
    return Chunk(text=text, page_num=page_num, section=None, token_count=len(text.split()))


@pytest.mark.asyncio
async def test_index_document_full_flow():
    doc_id = uuid.uuid4()
    session_id = uuid.uuid4()

    mock_storage = MagicMock()
    mock_storage.upload_pdf = MagicMock()
    mock_storage.upload_artifact = MagicMock()

    mock_parser = MagicMock()
    mock_parser.parse.return_value = _make_parse_result()

    chunk = _make_chunk()
    mock_chunker = MagicMock()
    mock_chunker.chunk.return_value = [chunk, chunk]

    mock_embedder = MagicMock()
    mock_embedder.embed = AsyncMock(return_value=[[0.1] * 3072, [0.2] * 3072])

    mock_bm25 = MagicMock()
    mock_bm25.encode.return_value = [
        {"indices": [1, 2], "values": [0.5, 0.3]},
        {"indices": [3, 4], "values": [0.6, 0.2]},
    ]

    mock_qdrant = MagicMock()
    mock_qdrant.upsert_chunks = AsyncMock()

    mock_db = AsyncMock()
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.execute = AsyncMock()

    await index_document(
        doc_id=doc_id,
        pdf_bytes=b"%PDF-fake",
        filename="test.pdf",
        session_id=session_id,
        user_id="user1",
        db=mock_db,
        storage=mock_storage,
        parser=mock_parser,
        chunker=mock_chunker,
        embedder=mock_embedder,
        bm25=mock_bm25,
        qdrant=mock_qdrant,
    )

    mock_storage.upload_pdf.assert_called_once()
    mock_parser.parse.assert_called_once_with(b"%PDF-fake")
    mock_chunker.chunk.assert_called_once()
    mock_embedder.embed.assert_awaited_once()
    mock_bm25.encode.assert_called_once()
    mock_qdrant.upsert_chunks.assert_awaited_once()
    assert mock_db.add.call_count == 2  # two chunks
    mock_db.commit.assert_awaited()


@pytest.mark.asyncio
async def test_index_document_marks_failed_on_error():
    doc_id = uuid.uuid4()
    session_id = uuid.uuid4()

    mock_storage = MagicMock()
    mock_storage.upload_pdf = MagicMock(side_effect=RuntimeError("minio down"))

    mock_db = AsyncMock()
    mock_db.add = MagicMock()
    mock_db.execute = AsyncMock()
    mock_db.commit = AsyncMock()

    with pytest.raises(RuntimeError, match="minio down"):
        await index_document(
            doc_id=doc_id,
            pdf_bytes=b"%PDF",
            filename="bad.pdf",
            session_id=session_id,
            user_id="u1",
            db=mock_db,
            storage=mock_storage,
            parser=MagicMock(),
            chunker=MagicMock(),
            embedder=MagicMock(),
            bm25=MagicMock(),
            qdrant=MagicMock(),
        )

    # Should have set status=failed
    mock_db.execute.assert_awaited()
    mock_db.commit.assert_awaited()


@pytest.mark.asyncio
async def test_index_document_empty_chunks():
    doc_id = uuid.uuid4()
    session_id = uuid.uuid4()

    mock_storage = MagicMock()
    mock_storage.upload_pdf = MagicMock()
    mock_storage.upload_artifact = MagicMock()

    from app.services.parser.docling_parser import ParseResult
    mock_parser = MagicMock()
    mock_parser.parse.return_value = ParseResult(markdown="", pages=1, images=[])

    mock_chunker = MagicMock()
    mock_chunker.chunk.return_value = []  # no chunks

    mock_db = AsyncMock()
    mock_db.add = MagicMock()
    mock_db.execute = AsyncMock()
    mock_db.commit = AsyncMock()

    mock_qdrant = MagicMock()

    await index_document(
        doc_id=doc_id,
        pdf_bytes=b"%PDF",
        filename="empty.pdf",
        session_id=session_id,
        user_id="u1",
        db=mock_db,
        storage=mock_storage,
        parser=mock_parser,
        chunker=mock_chunker,
        embedder=MagicMock(),
        bm25=MagicMock(),
        qdrant=mock_qdrant,
    )

    # Should mark ready without calling qdrant
    mock_qdrant.upsert_chunks.assert_not_called()
    mock_db.commit.assert_awaited()
