import logging
from dataclasses import dataclass
from qdrant_client import AsyncQdrantClient

log = logging.getLogger(__name__)
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchAny,
    Prefetch,
    FusionQuery,
    Fusion,
    SparseVector,
)
from app.services.embedding.openai_embedder import OpenAIEmbedder, BM25Encoder
from app.services.retrieval.qdrant_store import COLLECTION
from app.core.config import settings


@dataclass
class SearchResult:
    chunk_id: str
    doc_id: str
    page_num: int
    section: str
    chunk_text: str
    score: float


class HybridSearcher:
    def __init__(self, client: AsyncQdrantClient, embedder: OpenAIEmbedder, bm25: BM25Encoder):
        self.client = client
        self.embedder = embedder
        self.bm25 = bm25

    async def search(
        self,
        query: str,
        doc_ids: list[str],
        top_k: int | None = None,
    ) -> list[SearchResult]:
        top_k = top_k or settings.top_k_retrieval

        doc_filter = Filter(
            must=[FieldCondition(key="doc_id", match=MatchAny(any=doc_ids))]
        )

        dense_vec = (await self.embedder.embed([query]))[0]
        sparse_vec = self.bm25.encode_query(query)

        log.info("[search] query=%r doc_ids=%s top_k=%d", query[:60], doc_ids, top_k)
        response = await self.client.query_points(
            collection_name=COLLECTION,
            prefetch=[
                Prefetch(
                    query=dense_vec,
                    using="dense",
                    filter=doc_filter,
                    limit=top_k,
                ),
                Prefetch(
                    query=SparseVector(
                        indices=sparse_vec["indices"],
                        values=sparse_vec["values"],
                    ),
                    using="bm25",
                    filter=doc_filter,
                    limit=top_k,
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=top_k,
        )

        log.info("[search] qdrant returned %d points", len(response.points))
        return [
            SearchResult(
                chunk_id=str(p.id),
                doc_id=p.payload["doc_id"],
                page_num=p.payload["page_num"],
                section=p.payload.get("section", ""),
                chunk_text=p.payload["chunk_text"],
                score=p.score,
            )
            for p in response.points
        ]
