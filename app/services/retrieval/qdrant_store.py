from dataclasses import dataclass
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    SparseIndexParams,
    PointStruct,
    SparseVector,
)
from app.core.config import settings

COLLECTION = "docugpt_chunks"


@dataclass
class ChunkWithVectors:
    chunk_id: str
    doc_id: str
    page_num: int
    section: str
    chunk_text: str
    dense: list[float]
    sparse: dict  # {"indices": [...], "values": [...]}


class QdrantStore:
    def __init__(self, client: AsyncQdrantClient):
        self.client = client

    async def ensure_collection(self) -> None:
        existing = await self.client.get_collections()
        names = [c.name for c in existing.collections]
        if COLLECTION not in names:
            await self.client.create_collection(
                collection_name=COLLECTION,
                vectors_config={
                    "dense": VectorParams(
                        size=settings.embedding_dims,
                        distance=Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "bm25": SparseVectorParams(
                        index=SparseIndexParams(on_disk=False)
                    )
                },
            )

    async def upsert_chunks(self, chunks: list[ChunkWithVectors]) -> None:
        points = [
            PointStruct(
                id=c.chunk_id,
                vector={
                    "dense": c.dense,
                    "bm25": SparseVector(
                        indices=c.sparse["indices"],
                        values=c.sparse["values"],
                    ),
                },
                payload={
                    "doc_id": c.doc_id,
                    "page_num": c.page_num,
                    "section": c.section,
                    "chunk_text": c.chunk_text,
                },
            )
            for c in chunks
        ]
        await self.client.upsert(collection_name=COLLECTION, points=points)

    async def delete_by_doc_id(self, doc_id: str) -> None:
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        await self.client.delete(
            collection_name=COLLECTION,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
        )
