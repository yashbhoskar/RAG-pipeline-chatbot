import uuid
from app.models.schemas import ChatRequest, SessionCreate, EvalMetrics


def test_chat_request_defaults():
    req = ChatRequest(session_id=uuid.uuid4(), question="What is this doc about?")
    assert req.stream is True


def test_session_create():
    s = SessionCreate(doc_ids=[uuid.uuid4()])
    assert s.expires_in_hours == 24


def test_eval_metrics_optional():
    m = EvalMetrics(
        faithfulness=None,
        answer_relevancy=0.9,
        context_recall=None,
        context_precision=None,
        recall_at_k=0.8,
        precision_at_k=0.75,
    )
    assert m.faithfulness is None
    assert m.recall_at_k == 0.8
