from openai import AsyncOpenAI
from fastembed.sparse.bm25 import Bm25
from app.core.config import settings


class OpenAIEmbedder:
    def __init__(self):
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = settings.embedding_model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        response = await self.client.embeddings.create(
            input=texts,
            model=self.model,
        )
        return [item.embedding for item in response.data]


class BM25Encoder:
    def __init__(self):
        self._model = Bm25("Qdrant/bm25")

    def encode(self, texts: list[str]) -> list[dict]:
        results = []
        for sparse in self._model.passage_embed(texts):
            results.append({
                "indices": sparse.indices.tolist(),
                "values": sparse.values.tolist(),
            })
        return results

    def encode_query(self, query: str) -> dict:
        sparse = next(iter(self._model.query_embed([query])))
        return {
            "indices": sparse.indices.tolist(),
            "values": sparse.values.tolist(),
        }
