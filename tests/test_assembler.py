import pytest
from app.services.context.assembler import assemble_context
from app.services.retrieval.hybrid_search import SearchResult


def _make_result(page_num=1, doc_id=None, text="some chunk text about contracts"):
    return SearchResult(
        chunk_id="c1",
        doc_id=doc_id or "aaaaaaaa-0000-0000-0000-000000000001",
        page_num=page_num,
        section="Section 1",
        chunk_text=text,
        score=0.9,
    )


def test_assemble_context_single_chunk_no_history():
    results = [_make_result()]
    ctx = assemble_context(results, history=[])

    assert "[SOURCE 1" in ctx.context_str
    assert "some chunk text" in ctx.context_str
    assert len(ctx.citations) == 1
    assert ctx.citations[0]["page_num"] == 1
    assert len(ctx.citations[0]["excerpt"]) > 0


def test_assemble_context_sorted_by_page():
    r1 = _make_result(page_num=5, text="page 5 content")
    r2 = _make_result(page_num=2, text="page 2 content")
    r3 = _make_result(page_num=10, text="page 10 content")

    ctx = assemble_context([r1, r2, r3], history=[])

    # Sources appear in page order
    idx2 = ctx.context_str.index("page 2 content")
    idx5 = ctx.context_str.index("page 5 content")
    idx10 = ctx.context_str.index("page 10 content")
    assert idx2 < idx5 < idx10


def test_assemble_context_with_history():
    results = [_make_result()]
    history = [
        {"role": "user", "content": "What is the notice period?"},
        {"role": "assistant", "content": "It is 30 days."},
    ]
    ctx = assemble_context(results, history=history)

    assert "CONVERSATION HISTORY" in ctx.context_str
    assert "notice period" in ctx.context_str
    assert "30 days" in ctx.context_str
    assert "RETRIEVED CONTEXT" in ctx.context_str


def test_assemble_context_history_capped_at_5_turns():
    results = [_make_result()]
    # 10 user-assistant pairs = 20 messages
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"}
        for i in range(20)
    ]
    ctx = assemble_context(results, history=history, max_history_turns=5)

    # Only last 5 turns (10 messages) should appear
    assert "msg 0" not in ctx.context_str
    assert "msg 10" in ctx.context_str


def test_assemble_context_excerpt_truncated():
    long_text = "word " * 200
    results = [_make_result(text=long_text)]
    ctx = assemble_context(results, history=[])

    assert len(ctx.citations[0]["excerpt"]) <= 200


def test_assemble_multiple_docs_sorted_by_doc_then_page():
    r1 = SearchResult("c1", "doc-b", 1, None, "doc-b p1", 0.8)
    r2 = SearchResult("c2", "doc-a", 3, None, "doc-a p3", 0.7)
    r3 = SearchResult("c3", "doc-a", 1, None, "doc-a p1", 0.9)

    ctx = assemble_context([r1, r2, r3], history=[])

    # doc-a before doc-b (lexicographic), within doc-a: p1 before p3
    idx_a1 = ctx.context_str.index("doc-a p1")
    idx_a3 = ctx.context_str.index("doc-a p3")
    idx_b1 = ctx.context_str.index("doc-b p1")
    assert idx_a1 < idx_a3 < idx_b1
