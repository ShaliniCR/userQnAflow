"""Voyage reranker: selection, ordering, fallback to the heuristic, and how it shows in traces and meta."""
from types import SimpleNamespace

import pytest

from qna import reranker, retrieval
from qna.config import config
from qna.pipeline import answer_question

from .conftest import fake_embed


class FakeVoyage:
    """Stands in for voyageai.Client: ranks documents by a scripted preference (or raises)."""

    def __init__(self, prefer=None, error=None):
        self.calls = []
        self.prefer = prefer  # substring: documents containing it rank first
        self.error = error

    def rerank(self, query, documents, model, top_k=None, truncation=True):
        self.calls.append({"query": query, "documents": documents, "model": model, "top_k": top_k})
        if self.error:
            raise self.error
        scored = [(i, (0.9 if self.prefer and self.prefer in d else 0.5) - i * 0.01) for i, d in enumerate(documents)]
        scored.sort(key=lambda x: -x[1])
        results = [SimpleNamespace(index=i, document=documents[i], relevance_score=s) for i, s in scored[:top_k]]
        return SimpleNamespace(results=results, total_tokens=321)


@pytest.fixture
def voyage(monkeypatch):
    fake = FakeVoyage()
    monkeypatch.setattr(config, "RERANKER", "voyage")
    monkeypatch.setattr(reranker, "_client", fake)
    return fake


@pytest.mark.parametrize("mode,key,expected", [
    ("auto", "", False), ("auto", "vk-test", True), ("heuristic", "vk-test", False), ("voyage", "", True),
])
def test_enabled_modes(monkeypatch, mode, key, expected):
    monkeypatch.setattr(config, "RERANKER", mode)
    monkeypatch.setattr(config, "VOYAGE_API_KEY", key)
    assert reranker.enabled() is expected


def _candidates(library, q):
    qvec = fake_embed([q])[0]
    cands, _ = retrieval.vector_search(qvec)
    return cands, qvec


def test_voyage_orders_top_5_and_reports_tokens(library, voyage):
    q = "GLP-1 weight loss trials semaglutide"
    cands, qvec = _candidates(library, q)
    voyage.prefer = "SURMOUNT-1"
    top, info = retrieval.select_top(cands, qvec, q)
    assert info == {"method": "voyage", "model": config.VOYAGE_RERANK_MODEL, "tokens": 321}
    assert 1 <= len(top) <= 5
    assert "SURMOUNT-1" in top[0]["text"]  # Voyage's choice wins, not cosine order
    assert top[0]["rerank_score"] > top[-1]["rerank_score"]
    assert all("embedding" not in t and "_vec" not in t for t in top)
    call = voyage.calls[0]
    assert call["query"] == q and call["model"] == config.VOYAGE_RERANK_MODEL
    assert call["top_k"] == min(5, len(call["documents"]))
    assert call["documents"][0].startswith(top[0]["title"].split(":")[0])  # title is sent with the text


def test_gate_runs_before_voyage(library, voyage, monkeypatch):
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.99)
    q = "GLP-1 weight loss"
    cands, qvec = _candidates(library, q)
    top, info = retrieval.select_top(cands, qvec, q)
    assert top == [] and info["method"] == "none"
    assert voyage.calls == []  # no rerank call spent on an out-of-library question


def test_voyage_failure_falls_back_to_heuristic(library, voyage):
    voyage.error = RuntimeError("401 invalid key")
    q = "GLP-1 weight loss trials"
    cands, qvec = _candidates(library, q)
    top, info = retrieval.select_top(cands, qvec, q)
    assert info["method"] == "heuristic" and "401" in info["fallback_reason"]
    assert 1 <= len(top) <= 5 and all("rerank_score" not in t for t in top)


def test_heuristic_is_default_without_key(library, monkeypatch):
    monkeypatch.setattr(config, "RERANKER", "auto")
    monkeypatch.setattr(config, "VOYAGE_API_KEY", "")
    q = "sleep memory consolidation"
    cands, qvec = _candidates(library, q)
    _, info = retrieval.select_top(cands, qvec, q)
    assert info == {"method": "heuristic"}


def test_document_text_is_trimmed():
    long = {"title": "T", "text": "word " * 20000}
    assert len(reranker.document_text(long)) < 1500 * 4 + 50


def test_pipeline_records_voyage_in_trace_meta_and_sources(qa, voyage):
    r = answer_question("How do GLP-1 receptor agonists cause weight loss?")
    step = next(s for s in r["trace"] if s["step"] == "rerank")
    assert step["detail"]["method"] == "voyage" and step["detail"]["tokens"] == 321
    assert "Voyage" in step["label"]
    meta = r["message"]["meta"]
    assert meta["reranker"] == "voyage"
    assert meta["models"]["reranker"] == config.VOYAGE_RERANK_MODEL
    assert all(s["rerank_score"] is not None for s in r["message"]["sources"])


def test_pipeline_survives_voyage_outage(qa, voyage):
    voyage.error = ConnectionError("timeout")
    r = answer_question("How do GLP-1 receptor agonists cause weight loss?")
    step = next(s for s in r["trace"] if s["step"] == "rerank")
    assert step["detail"]["method"] == "heuristic" and "timeout" in step["detail"]["fallback_reason"]
    assert r["message"]["meta"].get("error") is None
    assert "reranker" not in r["message"]["meta"]["models"]
    assert r["message"]["sources"]
