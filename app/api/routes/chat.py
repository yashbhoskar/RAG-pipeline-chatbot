import uuid
import json
import asyncio
import logging
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks

log = logging.getLogger(__name__)
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.core.dependencies import get_db, get_qdrant, AsyncSessionLocal
from app.models.db import ChatHistory, ChatSession, EvaluationLog
from app.models.schemas import ChatRequest, ChatResponse, Citation
from app.services.embedding.openai_embedder import OpenAIEmbedder, BM25Encoder
from app.services.retrieval.hybrid_search import HybridSearcher
from app.services.retrieval.reranker import CrossEncoderReranker
from app.services.context.assembler import assemble_context
from app.services.generation.llm_client import LLMClient
from app.services.evaluation.evaluator import EvalInput, run_evaluation

router = APIRouter()

_embedder: OpenAIEmbedder | None = None
_bm25: BM25Encoder | None = None
_reranker: CrossEncoderReranker | None = None
_llm: LLMClient | None = None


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


def _get_reranker() -> CrossEncoderReranker:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoderReranker()
    return _reranker


def _get_llm() -> LLMClient:
    global _llm
    if _llm is None:
        _llm = LLMClient()
    return _llm


async def _fetch_history(db: AsyncSession, session_id: uuid.UUID, turns: int = 5) -> list[dict]:
    result = await db.execute(
        select(ChatHistory)
        .where(ChatHistory.session_id == session_id)
        .order_by(ChatHistory.created_at.desc())
        .limit(turns)
    )
    rows = result.scalars().all()
    history = []
    for row in reversed(rows):
        history.append({"role": "user", "content": row.question})
        history.append({"role": "assistant", "content": row.answer})
    return history


async def _retrieve_and_rerank(
    question: str,
    doc_ids: list[uuid.UUID],
    db: AsyncSession,
):
    qdrant_client = get_qdrant()
    searcher = HybridSearcher(
        client=qdrant_client,
        embedder=_get_embedder(),
        bm25=_get_bm25(),
    )
    doc_id_strs = [str(d) for d in doc_ids]
    results = await searcher.search(question, doc_id_strs)
    if not results:
        return []
    reranked = _get_reranker().rerank(question, results)
    return reranked


async def _persist_turn(
    db: AsyncSession,
    session_id: uuid.UUID,
    question: str,
    answer: str,
    chunk_ids: list[uuid.UUID],
) -> uuid.UUID:
    turn = ChatHistory(
        session_id=session_id,
        question=question,
        answer=answer,
        retrieved_chunk_ids=chunk_ids,
    )
    db.add(turn)
    await db.commit()
    await db.refresh(turn)
    return turn.turn_id


async def _background_eval(
    turn_id: uuid.UUID,
    question: str,
    answer: str,
    retrieved_contexts: list[str],
    retrieved_scores: list[float],
) -> None:
    try:
        eval_input = EvalInput(
            question=question,
            answer=answer,
            retrieved_contexts=retrieved_contexts,
            retrieved_scores=retrieved_scores,
        )
        eval_result = await run_evaluation(eval_input)

        async with AsyncSessionLocal() as eval_db:
            eval_db.add(EvaluationLog(
                turn_id=turn_id,
                faithfulness=eval_result.faithfulness,
                answer_relevancy=eval_result.answer_relevancy,
                context_recall=eval_result.context_recall,
                context_precision=eval_result.context_precision,
                recall_at_k=eval_result.recall_at_k,
                precision_at_k=eval_result.precision_at_k,
            ))
            await eval_db.commit()
            log.info("[eval] persisted for turn %s faith=%.3f rel=%.3f",
                     turn_id, eval_result.faithfulness or 0, eval_result.answer_relevancy or 0)
    except Exception as e:
        log.error("[eval] background evaluation failed for turn %s: %s", turn_id, e, exc_info=True)


@router.post("")
async def chat(
    req: ChatRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    # Validate session and get doc_ids
    result = await db.execute(
        select(ChatSession).where(ChatSession.session_id == req.session_id)
    )
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    doc_ids: list[uuid.UUID] = session.doc_ids or []
    if not doc_ids:
        raise HTTPException(status_code=400, detail="No documents attached to this session")

    history = await _fetch_history(db, req.session_id)
    results = await _retrieve_and_rerank(req.question, doc_ids, db)

    if not results:
        raise HTTPException(
            status_code=422,
            detail="No relevant context found for the question in the uploaded documents",
        )

    assembled = assemble_context(results, history)

    citations = [
        Citation(
            chunk_id=uuid.UUID(c["chunk_id"]),
            doc_id=uuid.UUID(c["doc_id"]),
            page_num=c["page_num"],
            excerpt=c["excerpt"],
        )
        for c in assembled.citations
    ]
    chunk_ids = [uuid.UUID(c["chunk_id"]) for c in assembled.citations]

    ctx_texts = [r.chunk_text for r in results]
    ctx_scores = [r.score for r in results]

    if req.stream:
        async def _event_stream():
            full_answer = []
            llm = _get_llm()
            async for token in llm.stream(assembled.context_str, req.question):
                full_answer.append(token)
                yield f"data: {json.dumps({'token': token})}\n\n"

            answer_text = "".join(full_answer)
            turn_id = await _persist_turn(db, req.session_id, req.question, answer_text, chunk_ids)

            # Fire eval in background (non-blocking)
            asyncio.ensure_future(
                _background_eval(turn_id, req.question, answer_text, ctx_texts, ctx_scores)
            )

            citation_dicts = [c.model_dump(mode="json") for c in citations]
            yield f"data: {json.dumps({'done': True, 'turn_id': str(turn_id), 'citations': citation_dicts})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_event_stream(), media_type="text/event-stream")

    # Non-streaming path
    llm = _get_llm()
    answer_text = await llm.complete(assembled.context_str, req.question)
    turn_id = await _persist_turn(db, req.session_id, req.question, answer_text, chunk_ids)

    background_tasks.add_task(
        _background_eval, turn_id, req.question, answer_text, ctx_texts, ctx_scores
    )

    return ChatResponse(
        turn_id=turn_id,
        answer=answer_text,
        citations=citations,
        confidence=results[0].score if results else 0.0,
    )
