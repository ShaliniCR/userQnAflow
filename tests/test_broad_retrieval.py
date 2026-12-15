"""Broad (list / overview) questions: more chunks, spread across papers, and a longer word target."""
from qna import retrieval
from qna.answer import build_answer_prompt
from qna.config import config
from qna.pipeline import answer_question
from qna.planner import PLANNER_SCHEMA, plan_question

from .conftest import fake_embed


def _c(doi, n, score):
    return {"doi": doi, "text": f"{doi}-{n}", "rerank_score": score}


def test_spread_caps_each_paper():
    ranked = [_c("A", i, 0.9 - i * 0.01) for i in range(5)] + [_c("B", 0, 0.7), _c("C", 0, 0.6), _c("B", 1, 0.5)]
    out = retrieval.spread_across_papers(ranked, 5, 2)
    assert [c["text"] for c in out] == ["A-0", "A-1", "B-0", "C-0", "B-1"]


def test_spread_backfills_when_few_papers_qualify():
    ranked = [_c("A", i, 0.9 - i * 0.01) for i in range(6)] + [_c("B", 0, 0.5)]
    out = retrieval.spread_across_papers(ranked, 5, 2)
    assert len(out) == 5  # never fewer chunks than without the cap
    assert [c["text"] for c in out] == ["A-0", "A-1", "B-0", "A-2", "A-3"]


def test_spread_without_cap_is_plain_top_k():
    ranked = [_c("A", i, 0.9) for i in range(6)]
    assert retrieval.spread_across_papers(ranked, 5, 0) == ranked[:5]


def test_select_top_broad_spreads_papers(library):
    q = "GLP-1 weight loss trials semaglutide sleep memory microbiome"
    qvec = fake_embed([q])[0]
    cands, _ = retrieval.vector_search(qvec)
    top, info = retrieval.select_top(cands, qvec, q, k=5, per_paper=2)
    assert info["per_paper"] == 2 and len(top) == 5
    counts = {}
    for c in top:
        counts[c["doi"]] = counts.get(c["doi"], 0) + 1
    assert len(counts) >= 2 and max(counts.values()) <= 2 or len(counts) == 1  # cap holds unless backfilled
    assert all("_vec" not in c and "embedding" not in c for c in top)


def test_broad_question_gets_more_chunks_and_broad_word_target(qa):
    r = answer_question("What are the mechanisms of GLP-1 weight loss, sleep and memory, and microbiome immunotherapy?")
    rr = next(s for s in r["trace"] if s["step"] == "rerank")
    assert rr["detail"]["scope"] == "broad" and rr["detail"]["k"] == config.RERANK_K_BROAD
    assert rr["detail"]["per_paper"] == config.MAX_CHUNKS_PER_PAPER
    assert len(rr["detail"]["results"]) <= config.RERANK_K_BROAD
    assert r["message"]["meta"]["scope"] == "broad"
    prompt = qa["llm"].of("answer")[0]["prompt"]
    assert "broad question" in prompt


def test_focused_question_keeps_five_without_cap(qa):
    r = answer_question("How do GLP-1 receptor agonists cause weight loss?")
    rr = next(s for s in r["trace"] if s["step"] == "rerank")
    assert rr["detail"]["scope"] == "focused" and rr["detail"]["k"] == config.RERANK_K
    assert rr["detail"]["per_paper"] is None
    assert "broad question" not in qa["llm"].of("answer")[0]["prompt"]


def test_broad_word_target_only_replaces_simple_tier():
    chunks = [{"title": "T", "text": "x", "doi": "d", "page": 1}]
    assert "broad question" in build_answer_prompt("q", "q", chunks, "", "simple", "broad")
    assert "broad question" not in build_answer_prompt("q", "q", chunks, "", "complex", "broad")


def test_planner_reads_scope_and_defaults_to_focused(fake_llm):
    assert "scope" in PLANNER_SCHEMA["required"]
    base = {"intent": "research", "is_follow_up": False, "topic_shift": False, "standalone_question": "q",
            "topic": "t", "hyde_passage": "", "complexity": "simple", "reply": ""}
    fake_llm.planner_override = {**base, "scope": "broad"}
    assert plan_question("What are the targets in PAH?", {}).scope == "broad"
    fake_llm.planner_override = {**base, "scope": "weird"}
    assert plan_question("What is X?", {}).scope == "focused"
    fake_llm.planner_override = dict(base)
    assert plan_question("What is X?", {}).scope == "focused"
