from typing import AsyncIterator
from openai import AsyncOpenAI
from app.core.config import settings

_SYSTEM_PROMPT = """\
You are a precise document Q&A assistant. Your job is to answer the user's question \
using ONLY the information provided in the RETRIEVED CONTEXT below. \
Do not use any external knowledge or make up any information. \
If the answer cannot be determined from the context, say so explicitly. \
When citing information, reference the source labels (e.g., "Source 1") in your answer. \
Keep your answer concise, accurate, and fully grounded in the provided context."""


class LLMClient:
    def __init__(self) -> None:
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        self._model = settings.llm_model

    def _build_messages(self, context_str: str, question: str) -> list[dict]:
        return [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"{context_str}\n\n"
                    f"=== QUESTION ===\n{question}"
                ),
            },
        ]

    async def stream(self, context_str: str, question: str) -> AsyncIterator[str]:
        messages = self._build_messages(context_str, question)
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=0.0,
            stream=True,
        )
        async for chunk in response:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

    async def complete(self, context_str: str, question: str) -> str:
        messages = self._build_messages(context_str, question)
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=0.0,
        )
        return response.choices[0].message.content or ""
