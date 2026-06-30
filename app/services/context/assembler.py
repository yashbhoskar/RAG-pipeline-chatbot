from dataclasses import dataclass
from app.services.retrieval.hybrid_search import SearchResult


@dataclass
class AssembledContext:
    context_str: str
    citations: list[dict]  # {chunk_id, doc_id, page_num, excerpt}


def assemble_context(
    results: list[SearchResult],
    history: list[dict],  # [{"role": "user"|"assistant", "content": str}, ...]
    max_history_turns: int = 5,
) -> AssembledContext:
    # Sort by doc_id then page for a natural reading order
    sorted_results = sorted(results, key=lambda r: (r.doc_id, r.page_num))

    context_parts = []
    citations = []
    for i, r in enumerate(sorted_results, start=1):
        label = f"[SOURCE {i} | doc:{r.doc_id[:8]}... | page:{r.page_num}]"
        context_parts.append(f"{label}\n{r.chunk_text.strip()}")
        citations.append({
            "chunk_id": r.chunk_id,
            "doc_id": r.doc_id,
            "page_num": r.page_num,
            "excerpt": r.chunk_text[:200].strip(),
            "source_label": f"Source {i}",
        })

    context_str = "\n\n---\n\n".join(context_parts)

    # Inject recent history as a reference block
    recent = history[-(max_history_turns * 2):]
    if recent:
        history_lines = []
        for msg in recent:
            role = "User" if msg["role"] == "user" else "Assistant"
            history_lines.append(f"{role}: {msg['content']}")
        context_str = (
            "=== CONVERSATION HISTORY ===\n"
            + "\n".join(history_lines)
            + "\n\n=== RETRIEVED CONTEXT ===\n"
            + context_str
        )

    return AssembledContext(context_str=context_str, citations=citations)
