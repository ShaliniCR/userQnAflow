"""Planner sub-agent: relevance gate, contextualization, topic shift, routing input."""
import pytest

from qna.config import config
from qna.llm import LLMError, LLMResult
from qna.planner import PLANNER_SCHEMA, build_planner_prompt, plan_question, rule_based_plan


@pytest.mark.parametrize("q", ["hi", "Hello!", "thanks", "thank you so much", "ok", "good morning"])
def test_greetings_are_answered_without_a_model_call(q, fake_llm):
    plan = plan_question(q, {})
    assert plan.intent == "smalltalk" and plan.source == "rule"
    assert plan.reply and not plan.needs_retrieval
    assert fake_llm.calls == []


@pytest.mark.parametrize("q", ["???", "123 456", "!!!"])
def test_text_without_words_is_skipped(q, fake_llm):
    plan = plan_question(q, {})
    assert plan.intent == "smalltalk" and plan.source == "rule"
    assert fake_llm.calls == []


def test_real_questions_go_to_the_model():
    assert rule_based_plan("hi, how do GLP-1 drugs work?") is None


def test_planner_uses_fast_model_with_structured_output(fake_llm):
    plan = plan_question("How do GLP-1 agonists reduce weight?", {})
    call = fake_llm.of("planner")[0]
    assert call["model"] == config.MODEL_FAST
    assert call["schema"] == PLANNER_SCHEMA
    assert call["effort"] == "low"
    assert plan.intent == "research" and plan.needs_retrieval
    assert "hyde_passage" not in PLANNER_SCHEMA["properties"]  # no invented passage is generated


def test_follow_up_and_topic_shift_ignored_without_memory(fake_llm):
    fake_llm.planner_override = {
        "intent": "research", "is_follow_up": True, "topic_shift": True, "standalone_question": "Q",
        "topic": "t", "complexity": "simple", "reply": "",
    }
    plan = plan_question("what about it?", {"recent_turns": [], "summary": ""})
    assert plan.is_follow_up is False and plan.topic_shift is False


def test_invalid_planner_output_raises(fake_llm):
    fake_llm.planner_override = {"intent": "banana"}
    with pytest.raises(LLMError):
        plan_question("How does sleep affect memory?", {})


def test_planner_refusal_becomes_off_topic(monkeypatch, fake_llm):
    def refuse(**kw):
        return LLMResult(text="", model=kw["model"], stop_reason="refusal", usage={})
    monkeypatch.setattr(fake_llm, "complete", refuse)
    plan = plan_question("Some disallowed request", {})
    assert plan.intent == "off_topic" and plan.reply


def test_empty_standalone_question_falls_back_to_original(fake_llm):
    fake_llm.planner_override = {
        "intent": "research", "is_follow_up": False, "topic_shift": False, "standalone_question": "  ",
        "topic": "sleep", "complexity": "unknown", "reply": "",
    }
    plan = plan_question("Does REM sleep matter?", {})
    assert plan.standalone_question == "Does REM sleep matter?"
    assert plan.complexity == "simple"


def test_planner_prompt_is_trimmed_to_what_it_needs():
    memory = {
        "summary": "word " * 2000,
        "active_context": {"topic": "GLP-1"},
        "recent_turns": [{"question": f"q{i}", "answer": "a " * 1000} for i in range(4)],
    }
    prompt = build_planner_prompt("What about side effects?", memory)
    assert "<active_topic>GLP-1</active_topic>" in prompt
    assert "q0" not in prompt and "q1" not in prompt  # only the last two turns
    assert "q2" in prompt and "q3" in prompt
    assert len(prompt) < 4000  # summary and answers are truncated
    assert prompt.endswith("<question>What about side effects?</question>")
