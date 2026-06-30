import logging
import uuid
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.core.dependencies import get_db, AsyncSessionLocal
from app.models.db import ChatHistory, DocumentChunk, EvaluationLog
from app.models.schemas import EvalMetrics
from app.services.evaluation.evaluator import EvalInput, run_evaluation, EvalResult

router = APIRouter()
log = logging.getLogger(__name__)


@router.get("/{turn_id}", response_model=EvalMetrics)
async def get_eval(
    turn_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(EvaluationLog).where(EvaluationLog.turn_id == turn_id)
    )
    eval_log = result.scalar_one_or_none()
    if not eval_log:
        raise HTTPException(status_code=404, detail="Evaluation not found for this turn")

    return EvalMetrics(
        faithfulness=eval_log.faithfulness,
        answer_relevancy=eval_log.answer_relevancy,
        context_recall=eval_log.context_recall,
        context_precision=eval_log.context_precision,
        recall_at_k=eval_log.recall_at_k,
        precision_at_k=eval_log.precision_at_k,
    )


@router.post("/{turn_id}/trigger", status_code=202)
async def trigger_eval(
    turn_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    reference_answer: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    """Manually re-trigger evaluation for a turn. Supply reference_answer to get context_recall/precision."""
    result = await db.execute(
        select(ChatHistory).where(ChatHistory.turn_id == turn_id)
    )
    turn = result.scalar_one_or_none()
    if not turn:
        raise HTTPException(status_code=404, detail="Turn not found")

    # Extract values now while the session is open — avoids DetachedInstanceError in background
    question = turn.question
    answer = turn.answer
    chunk_ids = list(turn.retrieved_chunk_ids or [])

    async def _run_and_persist():
        try:
            # Fetch actual chunk texts from DB
            retrieved_contexts: list[str] = []
            if chunk_ids:
                async with AsyncSessionLocal() as sess:
                    rows = await sess.execute(
                        select(DocumentChunk).where(DocumentChunk.chunk_id.in_(chunk_ids))
                    )
                    retrieved_contexts = [r.chunk_text for r in rows.scalars().all()]

            eval_input = EvalInput(
                question=question,
                answer=answer,
                retrieved_contexts=retrieved_contexts,
                reference_answer=reference_answer,
            )
            eval_result: EvalResult = await run_evaluation(eval_input)

            async with AsyncSessionLocal() as sess:
                # Upsert: delete old log if exists, insert new
                old = await sess.execute(
                    select(EvaluationLog).where(EvaluationLog.turn_id == turn_id)
                )
                old_log = old.scalar_one_or_none()
                if old_log:
                    await sess.delete(old_log)
                    await sess.flush()

                sess.add(EvaluationLog(
                    turn_id=turn_id,
                    faithfulness=eval_result.faithfulness,
                    answer_relevancy=eval_result.answer_relevancy,
                    context_recall=eval_result.context_recall,
                    context_precision=eval_result.context_precision,
                    recall_at_k=eval_result.recall_at_k,
                    precision_at_k=eval_result.precision_at_k,
                ))
                await sess.commit()
                log.info("[eval] trigger persisted for turn %s", turn_id)

        except Exception as e:
            log.error("[eval] trigger failed for turn %s: %s", turn_id, e, exc_info=True)

    background_tasks.add_task(_run_and_persist)
    return {"status": "triggered", "turn_id": str(turn_id)}
