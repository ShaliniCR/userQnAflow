"""Answer generation: routing, prompt contents and budgets, citations."""
from qna import answer
from qna.config import config


def _chunks(n=5, text="Semaglutide reduced weight. " * 10):
    return [{"_id": str(i), "title": f"Paper {i}", "doi": f"10.5555/x.{i}", "pmid": "123" if i == 1 else "",
             "page": i, "text": text, "metadata": {"journal": "J", "year": 2026}, "similarity": 0.8}
            for i in range(1, n + 1)]


def test_model_routing():
    assert answer.route_model("simple") == config.MODEL_ANSWER
    assert answer.route_model("complex") == config.MODEL_ANSWER_COMPLEX


def test_citation_parsing():
    assert answer.cited_numbers("A [1]. B [2, 3]. C [4-5]. D [9].", 5) == [1, 2, 3, 4, 5]
    assert answer.cited_numbers("No citations.", 5) == []


def test_invalid_citations_are_removed():
    assert answer.strip_invalid_citations("Fact [7]. Other [2, 9].", 5) == "Fact . Other [2]."


def test_prompt_includes_metadata_memory_and_both_questions():
    prompt = answer.build_answer_prompt("what about it?", "What about semaglutide safety?", _chunks(),
                                        "User: earlier question", "simple")
    assert "<conversation_memory>" in prompt and "earlier question" in prompt
    assert "[1] Paper 1 | J | 2026 | DOI 10.5555/x.1 | PMID 123 | p. 1" in prompt
    assert "<standalone_question>What about semaglutide safety?</standalone_question>" in prompt
    assert "80-200 words" in prompt


def test_prompt_omits_memory_and_duplicate_question_when_not_needed():
    prompt = answer.build_answer_prompt("Q?", "Q?", _chunks(2), "", "complex")
    assert "<conversation_memory>" not in prompt and "<standalone_question>" not in prompt
    assert "200-400 words" in prompt


def test_source_text_is_trimmed_to_budget(monkeypatch):
    monkeypatch.setattr(config, "SOURCE_TOKEN_BUDGET", 1000)
    block = answer.build_sources_block(_chunks(5, text="word " * 5000))
    assert len(block) < 1000 * 4 + 1500


def test_generate_answer_routes_and_marks_cited_sources(fake_llm):
    out = answer.generate_answer("Q?", "Q?", _chunks(), "", "complex")
    call = fake_llm.of("answer")[0]
    assert call["model"] == config.MODEL_ANSWER_COMPLEX and call["effort"] == "medium"
    assert [s["n"] for s in out["sources"] if s["cited"]] == [1, 2]
    assert out["sources"][0]["doi"] == "10.5555/x.1" and out["sources"][0]["pmid"] == "123"


def test_truncated_answer_gets_a_note(fake_llm):
    fake_llm.answer_stop = "max_tokens"
    out = answer.generate_answer("Q?", "Q?", _chunks(), "", "simple")
    assert "cut short" in out["text"]


def test_refused_answer_is_replaced(fake_llm):
    fake_llm.answer_stop = "refusal"
    out = answer.generate_answer("Q?", "Q?", _chunks(), "", "simple")
    assert "can't provide" in out["text"]
    assert not any(s["cited"] for s in out["sources"])


def test_answer_system_prompt_guards_against_injection():
    assert "data, not" in answer.ANSWER_SYSTEM and "Never invent" in answer.ANSWER_SYSTEM
