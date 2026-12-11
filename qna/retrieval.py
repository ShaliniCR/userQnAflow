"""Retrieval: Gemini embedding -> MongoDB vector search (top 10) -> rerank (top 5).

HyDE: the question and the planner's hypothetical abstract are embedded in one batch call and their
vectors averaged. A passage written like an answer sits closer to real answering passages than a short
question does, which improves recall. Reranking then scores candidates against the *question* vector
alone, so a hypothetical passage that drifted from the question cannot push off-topic chunks to the top.

Relevance gate: chunks whose cosine similarity to the question is below MIN_SIMILARITY are dropped, so an
out-of-library question gets "not found" rather than a forced answer.

Reranking the rest to the top 5:
  * Voyage AI reranker (rerank-2.5 by default) when VOYAGE_API_KEY is set: a cross-encoder that reads the
    question and each chunk together, so it judges whether the chunk answers the question, not just whether
    it is on the same topic.
  * Heuristic fallback (no key, or the Voyage call fails): 0.75 x cosine + 0.25 x keyword overlap, then
    maximal marginal relevance (MMR) so the five are diverse rather than near-copies.
"""
import logging
import re
from typing import List, Optional, Tuple

import numpy as np

from . import db, reranker
from .config import config
from .embeddings import embed, normalize

logger = logging.getLogger(__name__)

_PROJECTION = {"text": 1, "title": 1, "doi": 1, "pmid": 1, "page": 1, "metadata": 1, "publication_id": 1, "embedding": 1}
_LOCAL_SCAN_LIMIT = 50000
_STOP = set(
    "a an and are as at be by can do does for from has have how in is it its of on or that the their them "
    "these this those to was were what when where which who why will with about into than then there".split()
)


def query_vectors(question: str, hyde_passage: str = "") -> Tuple[List[float], List[float], bool]:
    """Return (question vector, search vector, hyde_used). One embedding API call either way."""
    use_hyde = config.HYDE_ENABLED and bool(hyde_passage.strip())
    texts = [question, hyde_passage] if use_hyde else [question]
    vecs = embed(texts, "RETRIEVAL_QUERY")
    qvec = vecs[0]
    if not use_hyde:
        return qvec, qvec, False
    w = min(max(config.HYDE_WEIGHT, 0.0), 1.0)
    fused = normalize((1 - w) * np.asarray(qvec) + w * np.asarray(vecs[1]))
    return qvec, fused, True


def _clean(doc: dict) -> dict:
    doc["_id"] = str(doc["_id"])
    return doc


def vector_search(search_vec: List[float], k: Optional[int] = None) -> Tuple[List[dict], dict]:
    """Top-k chunks by cosine similarity. Atlas $vectorSearch when its index is ready, else in-app."""
    k = k or config.RETRIEVE_K
    if db.vector_index_ready():
        stage = {"$vectorSearch": {
            "index": config.VECTOR_INDEX, "path": "embedding", "queryVector": search_vec,
            "numCandidates": max(config.NUM_CANDIDATES, k * 10), "limit": k,
        }}
        try:
            rows = list(db.publications().aggregate([
                stage, {"$project": {**_PROJECTION, "score": {"$meta": "vectorSearchScore"}}},
            ]))
            for r in rows:  # Atlas reports cosine as (1 + cos) / 2; convert back to cosine
                r["vector_score"] = 2 * float(r.pop("score")) - 1
            return [_clean(r) for r in rows], {"method": "atlas_vector_search", "index": config.VECTOR_INDEX}
        except Exception as e:
            logger.warning("$vectorSearch failed, falling back to in-app cosine: %s", e)
    return _local_search(search_vec, k), {"method": "in_app_cosine"}


def _local_search(search_vec: List[float], k: int) -> List[dict]:
    docs = list(db.publications().find({"embedding": {"$exists": True}}, _PROJECTION).limit(_LOCAL_SCAN_LIMIT))
    if not docs:
        return []
    mat = np.asarray([d["embedding"] for d in docs], dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1)
    norms[norms == 0] = 1.0
    sims = (mat / norms[:, None]) @ np.asarray(search_vec, dtype=np.float32)
    order = np.argsort(-sims)[:k]
    out = []
    for i in order:
        d = docs[int(i)]
        d["vector_score"] = float(sims[int(i)])
        out.append(_clean(d))
    return out


def _terms(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9\-]+", text.lower()) if w not in _STOP}


def _keyword_overlap(question_terms: set, text: str) -> float:
    if not question_terms:
        return 0.0
    return len(question_terms & _terms(text)) / len(question_terms)


def _gate(candidates: List[dict], qvec: List[float], question: str) -> List[dict]:
    """Score every candidate against the question; drop those below MIN_SIMILARITY (the relevance gate)."""
    q = np.asarray(qvec, dtype=np.float32)
    qterms = _terms(question)
    pool = []
    for c in candidates:
        emb = np.asarray(c.get("embedding") or [], dtype=np.float32)
        if emb.shape != q.shape:
            continue
        n = float(np.linalg.norm(emb)) or 1.0
        emb = emb / n
        sim = float(emb @ q)
        if sim < config.MIN_SIMILARITY:
            continue
        kw = _keyword_overlap(qterms, f"{c.get('title', '')} {c.get('text', '')}")
        pool.append({**c, "_vec": emb, "similarity": sim, "keyword": kw, "relevance": 0.75 * sim + 0.25 * kw})
    return pool


def _strip_vectors(chunks: List[dict]) -> List[dict]:
    for s in chunks:
        s.pop("_vec", None)
        s.pop("embedding", None)
    return chunks


def _mmr_select(pool: List[dict], k: int, mmr_lambda: float) -> List[dict]:
    pool = list(pool)
    selected: List[dict] = []
    while pool and len(selected) < k:
        def mmr(c):
            redundancy = max((float(c["_vec"] @ s["_vec"]) for s in selected), default=0.0)
            return mmr_lambda * c["relevance"] - (1 - mmr_lambda) * redundancy
        best = max(pool, key=mmr)
        pool.remove(best)
        selected.append(best)
    return selected


def rerank(candidates: List[dict], qvec: List[float], question: str, k: Optional[int] = None,
           mmr_lambda: float = 0.75) -> List[dict]:
    """Heuristic reranker: similarity + keyword overlap, then MMR for diversity. No model call."""
    k = k or config.RERANK_K
    return _strip_vectors(_mmr_select(_gate(candidates, qvec, question), k, mmr_lambda))


def select_top(candidates: List[dict], qvec: List[float], question: str, k: Optional[int] = None) -> Tuple[List[dict], dict]:
    """Top 10 -> top 5. Voyage reranker when enabled, the heuristic otherwise or if Voyage fails.

    Both share the relevance gate, so an out-of-library question is still answered "not found"
    without spending a rerank call.
    """
    k = k or config.RERANK_K
    pool = _gate(candidates, qvec, question)
    if not pool:
        return [], {"method": "none", "reason": "no chunk passed the relevance threshold"}
    if reranker.enabled():
        try:
            order, tokens = reranker.voyage_rerank(question, pool, k)
            chosen = []
            for idx, score in order:
                chosen.append({**pool[idx], "rerank_score": score, "relevance": score})
            return _strip_vectors(chosen), {"method": "voyage", "model": config.VOYAGE_RERANK_MODEL, "tokens": tokens}
        except Exception as e:  # network, auth, quota: never fail the answer because of the reranker
            logger.warning("Voyage rerank failed, using heuristic reranker: %s", e)
            return _strip_vectors(_mmr_select(pool, k, 0.75)), {"method": "heuristic", "fallback_reason": str(e)[:200]}
    return _strip_vectors(_mmr_select(pool, k, 0.75)), {"method": "heuristic"}


def retrieve(standalone_question: str, hyde_passage: str = "") -> dict:
    qvec, svec, hyde_used = query_vectors(standalone_question, hyde_passage)
    candidates, info = vector_search(svec)
    top, rerank_info = select_top(candidates, qvec, standalone_question)
    for c in candidates:
        c.pop("embedding", None)
    return {
        "candidates": candidates,
        "chunks": top,
        "hyde_used": hyde_used,
        "search": info,
        "rerank": rerank_info,
        "dimensions": len(qvec),
    }
