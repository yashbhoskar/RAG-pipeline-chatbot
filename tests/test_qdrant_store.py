import pytest
from unittest.mock import AsyncMock, MagicMock
from app.services.retrieval.qdrant_store import QdrantStore, ChunkWithVectors, COLLECTION


def _make_chunk(chunk_id: str = "abc-123") -> ChunkWithVectors:
    return ChunkWithVectors(
        chunk_id=chunk_id,
        doc_id="doc-1",
        page_num=1,
        section="Intro",
        chunk_text="hello world",
        dense=[0.1] * 3072,
        sparse={"indices": [1, 2], "values": [0.5, 0.5]},
    )


@pytest.mark.asyncio
async def test_ensure_collection_creates_when_missing():
    mock_client = MagicMock()
    mock_collections = MagicMock()
    mock_collections.collections = []
    mock_client.get_collections = AsyncMock(return_value=mock_collections)
    mock_client.create_collection = AsyncMock()

    store = QdrantStore(mock_client)
    await store.ensure_collection()
    mock_client.create_collection.assert_called_once()
    call_kwargs = mock_client.create_collection.call_args[1]
    assert call_kwargs["collection_name"] == COLLECTION
    assert "dense" in call_kwargs["vectors_config"]
    assert "bm25" in call_kwargs["sparse_vectors_config"]


@pytest.mark.asyncio
async def test_ensure_collection_skips_if_exists():
    mock_client = MagicMock()
    existing_col = MagicMock()
    existing_col.name = COLLECTION
    mock_collections = MagicMock()
    mock_collections.collections = [existing_col]
    mock_client.get_collections = AsyncMock(return_value=mock_collections)
    mock_client.create_collection = AsyncMock()

    store = QdrantStore(mock_client)
    await store.ensure_collection()
    mock_client.create_collection.assert_not_called()


@pytest.mark.asyncio
async def test_upsert_chunks_calls_qdrant_with_correct_structure():
    mock_client = MagicMock()
    mock_client.upsert = AsyncMock()

    store = QdrantStore(mock_client)
    await store.upsert_chunks([_make_chunk("abc-123")])

    mock_client.upsert.assert_called_once()
    call_kwargs = mock_client.upsert.call_args[1]
    assert call_kwargs["collection_name"] == COLLECTION
    point = call_kwargs["points"][0]
    assert point.id == "abc-123"
    assert "dense" in point.vector
    assert "bm25" in point.vector
    assert point.payload["doc_id"] == "doc-1"
    assert point.payload["page_num"] == 1


@pytest.mark.asyncio
async def test_upsert_multiple_chunks():
    mock_client = MagicMock()
    mock_client.upsert = AsyncMock()

    store = QdrantStore(mock_client)
    chunks = [_make_chunk(f"id-{i}") for i in range(5)]
    await store.upsert_chunks(chunks)

    call_kwargs = mock_client.upsert.call_args[1]
    assert len(call_kwargs["points"]) == 5


@pytest.mark.asyncio
async def test_delete_by_doc_id():
    mock_client = MagicMock()
    mock_client.delete = AsyncMock()

    store = QdrantStore(mock_client)
    await store.delete_by_doc_id("doc-xyz")

    mock_client.delete.assert_called_once()
    call_kwargs = mock_client.delete.call_args[1]
    assert call_kwargs["collection_name"] == COLLECTION
