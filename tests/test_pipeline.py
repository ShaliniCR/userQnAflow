"""The whole Question Answering Flow, branch by branch, as drawn in the workflow diagram."""
import pytest

from qna import db
from qna.config import config
from qna.pipeline import ConversationFull, ConversationNotFound, NO_EVIDENCE_REPLY, answer_question


def steps(result):
    return [s["step"] for s in result["trace"]]


def test_new_conversation_full_flow(qa):
    r = answer_question("How do GLP-1 receptor agonists cause weight loss?")
    assert r["is_new"] is True
    assert steps(r) == ["conversation", "planner", "context", "embedding", "vector_search", "rerank", "answer", "save"]
    vs = next(s for s in r["trace"] if s["step"] == "vector_search")
    rr = next(s for s in r["trace"] if s["step"] == "rerank")
    assert len(vs["detail"]["results"]) == min(config.RETRIEVE_K, db.publications().count_documents({}))
    assert 1 <= len(rr["detail"]["results"]) <= 5
    # Question and answer saved with the conversation ID
    doc = db.conversations().find_one({"_id": r["conversation_id"]})
    assert [m["role"] for m in doc["messages"]] == ["user", "assistant"]
    assert doc["messages"][1]["id"] == r["message"]["id"]
    assert doc["messages"][1]["meta"]["trace"]  # trace kept for reopened conversations
    assert doc["active_context"]["topic"] == "glp-1"
    assert doc["stats"]["turns"] == 1 and doc["stats"]["input_tokens"] == 200
    # Sources carry publication metadata and citation flags
    src = r["message"]["sources"]
    assert src and all({"title", "doi", "pmid", "page", "cited"} <= set(s) for s in src)
    assert any(s["cited"] for s in src)
    # The answer prompt got the top chunks and their metadata
    prompt = qa["llm"].of("answer")[0]["prompt"]
    assert "DOI 10.5555/researchos.draft.001" in prompt and "<sources>" in prompt


def test_follow_up_uses_memory_and_contextualized_question(qa):
    first = answer_question("How do GLP-1 receptor agonists cause weight loss?")
    cid = first["conversation_id"]
    r = answer_question("What side effects do they have?", cid)
    assert r["is_new"] is False
    assert steps(r)[0] == "memory"
    mem_step = r["trace"][0]["detail"]
    assert mem_step["recent_turns"] == 1 and mem_step["active_topic"] == "glp-1"
    plan = next(s for s in r["trace"] if s["step"] == "planner")["detail"]
    assert plan["is_follow_up"] is True and plan["topic_shift"] is False
    assert "GLP-1 receptor agonists" in plan["standalone_question"]
    # Retrieval embedded the standalone question, not the vague follow-up
    assert "GLP-1 receptor agonists" in qa["embed"].calls[-1][0][0]
    # The answer prompt includes the earlier turn
    prompt = qa["llm"].of("answer")[-1]["prompt"]
    assert "How do GLP-1 receptor agonists cause weight loss?" in prompt
    assert r["message"]["meta"]["is_follow_up"] is True


def test_topic_shift_prevents_context_bleeding(qa):
    first = answer_question("How do GLP-1 receptor agonists cause weight loss?")
    r = answer_question("Which sleep stage supports memory consolidation?", first["conversation_id"])
    plan = next(s for s in r["trace"] if s["step"] == "planner")["detail"]
    assert plan["topic_shift"] is True
    ctx = next(s for s in r["trace"] if s["step"] == "context")["detail"]
    assert ctx["turns_included"] == 0
    prompt = qa["llm"].of("answer")[-1]["prompt"]
    assert "GLP-1 receptor agonists cause weight loss" not in prompt
    doc = db.conversations().find_one({"_id": first["conversation_id"]})
    assert doc["active_context"]["topic"] == "sleep and memory"
    assert all("GLP-1" not in p["title"] for p in doc["active_context"]["publications"])


def test_off_topic_query_is_skipped(qa):
    r = answer_question("Can you give me a pasta recipe?")
    assert steps(r) == ["conversation", "planner", "skip", "save"]
    assert qa["embed"].calls == [] and qa["llm"].of("answer") == []
    assert "research" in r["message"]["content"]
    assert r["message"]["meta"]["intent"] == "off_topic"


def test_greeting_costs_no_model_calls(qa):
    r = answer_question("hello")
    assert qa["llm"].calls == [] and qa["embed"].calls == []
    assert r["message"]["meta"]["usage"] == {}
    assert r["message"]["meta"]["intent"] == "smalltalk"


def test_conversational_question_answered_from_memory(qa):
    first = answer_question("How do GLP-1 receptor agonists cause weight loss?")
    r = answer_question("What did I ask first?", first["conversation_id"])
    assert "embedding" not in steps(r)
    call = qa["llm"].of("conversational")[0]
    assert call["model"] == config.MODEL_FAST
    assert "GLP-1" in call["prompt"]


def test_no_evidence_skips_answer_model(qa, monkeypatch):
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.99)
    r = answer_question("How do GLP-1 receptor agonists cause weight loss?")
    assert r["message"]["content"] == NO_EVIDENCE_REPLY
    assert qa["llm"].of("answer") == []
    assert r["message"]["meta"]["no_evidence"] is True


def test_no_evidence_keeps_previous_active_topic(qa, monkeypatch):
    first = answer_question("How do GLP-1 receptor agonists cause weight loss?")
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.99)
    answer_question("Which sleep stage supports memory consolidation?", first["conversation_id"])
    doc = db.conversations().find_one({"_id": first["conversation_id"]})
    assert doc["active_context"]["topic"] == "glp-1"


def test_complex_question_routes_to_most_capable_model(qa):
    r = answer_question("Compare GLP-1 agonists semaglutide and tirzepatide weight loss")
    assert qa["llm"].of("answer")[0]["model"] == config.MODEL_ANSWER_COMPLEX
    assert r["message"]["meta"]["models"]["answer"] == config.MODEL_ANSWER_COMPLEX


def test_model_failure_is_saved_and_kept_out_of_memory(qa):
    qa["llm"].raise_on = {"answer"}
    r = answer_question("How do GLP-1 receptor agonists cause weight loss?")
    assert r["message"]["meta"]["error"] is True
    assert "busy" in r["message"]["content"]
    assert r["trace"][-2]["status"] == "error"
    from qna.memory import load_memory
    assert load_memory(r["conversation_id"])["recent_turns"] == []


def test_unexpected_error_returns_generic_message(qa, monkeypatch):
    monkeypatch.setattr("qna.pipeline.retrieve", lambda *a, **k: 1 / 0)
    r = answer_question("How do GLP-1 receptor agonists cause weight loss?")
    assert r["message"]["meta"]["error"] is True
    assert "went wrong" in r["message"]["content"]


def test_unknown_conversation_raises(qa):
    with pytest.raises(ConversationNotFound):
        answer_question("Q about sleep?", "0" * 32)
    with pytest.raises(ConversationNotFound):
        answer_question("Q about sleep?", "not-an-id")


def test_full_conversation_raises(qa, monkeypatch):
    first = answer_question("How do GLP-1 receptor agonists cause weight loss?")
    monkeypatch.setattr(config, "MAX_MESSAGES_PER_CONVERSATION", 2)
    with pytest.raises(ConversationFull):
        answer_question("And their side effects?", first["conversation_id"])
