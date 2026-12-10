"""Conversation memory: short-term window, long-term summary snapshot, active context, effective window."""
from qna import db
from qna import memory as mem
from qna.config import config


def _turn(cid, q, a, intent="research", **meta):
    mem.append_user_message(cid, q)
    mem.append_assistant_message(cid, a, sources=[], meta={"intent": intent, **meta})


def test_new_conversation_saves_id_and_question(mongo):
    cid = mem.new_conversation_id()
    assert mem.valid_id(cid)
    mem.create_conversation(cid, "How do GLP-1 agonists work?")
    doc = db.conversations().find_one({"_id": cid})
    assert doc["messages"][0]["role"] == "user"
    assert doc["messages"][0]["content"] == "How do GLP-1 agonists work?"
    assert doc["message_count"] == 1 and doc["title"] == "How do GLP-1 agonists work?"


def test_valid_id_rejects_garbage():
    assert not mem.valid_id("")
    assert not mem.valid_id("../etc/passwd")
    assert not mem.valid_id("ABC")


def test_load_memory_pairs_turns_and_skips_noise(mongo):
    cid = mem.new_conversation_id()
    mem.create_conversation(cid, "q1")
    mem.append_assistant_message(cid, "a1", sources=[], meta={"intent": "research"})
    _turn(cid, "hi", "Hello!", intent="smalltalk")
    _turn(cid, "q2", "Sorry, something went wrong.", intent="research", error=True)
    _turn(cid, "q3", "a3")
    m = mem.load_memory(cid)
    assert [t["question"] for t in m["recent_turns"]] == ["q1", "q3"]


def test_load_memory_reads_only_the_window(mongo, monkeypatch):
    monkeypatch.setattr(config, "MEMORY_WINDOW_TURNS", 2)
    cid = mem.new_conversation_id()
    mem.create_conversation(cid, "q0")
    mem.append_assistant_message(cid, "a0", sources=[], meta={"intent": "research"})
    for i in range(1, 10):
        _turn(cid, f"q{i}", f"a{i}")
    m = mem.load_memory(cid)
    assert [t["question"] for t in m["recent_turns"]] == ["q8", "q9"]
    assert m["message_count"] == 20


def test_effective_window_respects_budget_and_keeps_newest():
    memory = {"summary": "", "recent_turns": [{"question": f"q{i}", "answer": "x " * 300} for i in range(4)]}
    ctx = mem.build_memory_context(memory, topic_shift=False, budget=400)
    assert ctx["tokens"] <= 400
    assert ctx["turns_included"] < 4
    assert "q3" in ctx["text"] and "q0" not in ctx["text"]


def test_effective_window_strips_citation_marks():
    memory = {"summary": "", "recent_turns": [{"question": "q", "answer": "Effect is large [1, 2]. Also [3]."}]}
    ctx = mem.build_memory_context(memory, topic_shift=False)
    assert "[1" not in ctx["text"] and "[3]" not in ctx["text"]


def test_topic_shift_drops_recent_turns_to_prevent_context_bleeding():
    memory = {"summary": "The user asked about GLP-1.", "recent_turns": [{"question": "GLP-1?", "answer": "Yes."}]}
    ctx = mem.build_memory_context(memory, topic_shift=True)
    assert "GLP-1?" not in ctx["text"]
    assert ctx["turns_included"] == 0
    assert "Summary" in ctx["text"]


def test_active_context_tracks_cited_publications_and_resets_on_shift():
    prev = {"active_context": {"topic": "GLP-1", "publications": [{"title": "A", "doi": "1"}]}}
    same = mem.next_active_context(prev, "", False, [{"title": "B", "doi": "2"}, {"title": "A", "doi": "1"}])
    assert same["topic"] == "GLP-1"
    assert [p["doi"] for p in same["publications"]] == ["1", "2"]  # newest first, no duplicates
    shifted = mem.next_active_context(prev, "sleep and memory", True, [{"title": "S", "doi": "3"}])
    assert shifted == {"topic": "sleep and memory", "publications": [{"title": "S", "doi": "3"}]}


def test_summary_snapshot_folds_turns_that_left_the_window(mongo, fake_llm, monkeypatch):
    monkeypatch.setattr(config, "MEMORY_WINDOW_TURNS", 2)
    cid = mem.new_conversation_id()
    mem.create_conversation(cid, "q0")
    mem.append_assistant_message(cid, "a0", sources=[], meta={"intent": "research"})
    _turn(cid, "q1", "a1")
    assert mem.refresh_summary(cid) is None  # still inside the window: no model call
    assert fake_llm.of("summary") == []

    _turn(cid, "q2", "a2")
    _turn(cid, "q3", "a3")
    out = mem.refresh_summary(cid)
    assert out["summarized_upto"] == 4  # q0/a0 and q1/a1 folded; q2, q3 stay word for word
    call = fake_llm.of("summary")[0]
    assert call["model"] == config.MODEL_FAST
    assert "q0" in call["prompt"] and "q1" in call["prompt"] and "q3" not in call["prompt"]
    doc = db.conversations().find_one({"_id": cid})
    assert doc["summary"].startswith("The user asked")
    assert doc["summary_updated_at"] is not None
    assert mem.refresh_summary(cid) is None  # nothing new to fold


def test_safe_refresh_summary_never_raises(mongo, fake_llm, monkeypatch):
    monkeypatch.setattr(mem, "refresh_summary", lambda cid: 1 / 0)
    mem.safe_refresh_summary("x")
