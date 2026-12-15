"""Voyage AI reranker (cross-encoder) for the top-30 -> top-5 (or 8) step.

Enabled when RERANKER=voyage, or RERANKER=auto (the default) and VOYAGE_API_KEY is set.
retrieval.select_top falls back to the heuristic reranker if this raises.
"""
from typing import List, Optional, Tuple

from .config import config
from .tokens import truncate_to_tokens

_client = None
_DOC_TOKENS = 1500  # chunks are ~300 tokens; this only guards against unusually long ones


def enabled() -> bool:
    mode = config.RERANKER
    if mode == "heuristic":
        return False
    if mode == "voyage":
        return True
    return bool(config.VOYAGE_API_KEY)  # auto


def _get_client():
    global _client
    if _client is None:
        import voyageai

        _client = voyageai.Client(
            api_key=config.VOYAGE_API_KEY or None,
            max_retries=2,
            timeout=20,
            base_url=config.VOYAGE_BASE_URL or None,
        )
    return _client


def document_text(chunk: dict) -> str:
    title = chunk.get("title") or ""
    text = " ".join((chunk.get("text") or "").split())
    return truncate_to_tokens(f"{title}\n{text}" if title else text, _DOC_TOKENS)


def voyage_rerank(question: str, chunks: List[dict], k: int) -> Tuple[List[Tuple[int, float]], Optional[int]]:
    """Return [(index into chunks, relevance_score)] best first, at most k, and the tokens billed."""
    result = _get_client().rerank(
        question,
        [document_text(c) for c in chunks],
        model=config.VOYAGE_RERANK_MODEL,
        top_k=min(k, len(chunks)),
        truncation=True,
    )
    order = [(int(r.index), float(r.relevance_score)) for r in result.results]
    return order, getattr(result, "total_tokens", None)
