"""HTTP API: chat, conversations, feedback (thumbs up / down with reasons) and the dashboard."""
import pytest
from fastapi.testclient import TestClient

from qna import db
from qna.api import app


@pytest.fixture
def client(qa):
    return TestClient(app)


def ask(client, q, cid=None):
    r = client.post("/api/chat", json={"question": q, "conversation_id": cid})
    assert r.status_code == 200, r.text
    return r.json()


def test_index_and_static_assets(client):
    assert "ResearchOS" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200


def test_health(client):
    h = client.get("/api/health").json()
    assert h["mongo"] is True and h["vector_search"] == "in_app"
    assert h["publications"] > 0
    assert "768" in h["embedding_model"]


@pytest.mark.parametrize("body", [{"question": ""}, {"question": "   "}, {"question": "x" * 2001}, {}])
def test_chat_validation(client, body):
    assert client.post("/api/chat", json=body).status_code == 422


def test_chat_unknown_conversation_is_404(client):
    r = client.post("/api/chat", json={"question": "sleep?", "conversation_id": "f" * 32})
    assert r.status_code == 404


def test_blank_conversation_id_starts_a_new_conversation(client):
    r = client.post("/api/chat", json={"question": "How does sleep affect memory?", "conversation_id": ""})
    assert r.status_code == 200 and r.json()["is_new"] is True


def test_conversation_lifecycle_and_summary_background_task(client, qa, monkeypatch):
    from qna.config import config
    monkeypatch.setattr(config, "MEMORY_WINDOW_TURNS", 1)
    first = ask(client, "How do GLP-1 receptor agonists cause weight loss?")
    cid = first["conversation_id"]
    ask(client, "What side effects do they have?", cid)
    ask(client, "How long do they work after stopping?", cid)

    items = client.get("/api/conversations").json()
    assert items[0]["id"] == cid and items[0]["turns"] == 3

    conv = client.get(f"/api/conversations/{cid}").json()
    assert len(conv["messages"]) == 6
    assert conv["memory"]["active_context"]["topic"] == "glp-1"
    # The background task folded turns outside the 1-turn window into the summary snapshot
    assert conv["memory"]["summary"].startswith("The user asked")
    assert conv["memory"]["summarized_upto"] == 4

    assert client.delete(f"/api/conversations/{cid}").json() == {"ok": True}
    assert client.get(f"/api/conversations/{cid}").status_code == 404
    assert client.delete(f"/api/conversations/{cid}").status_code == 404


def test_get_conversation_rejects_bad_ids(client):
    assert client.get("/api/conversations/../../x").status_code == 404
    assert client.get("/api/conversations/abc").status_code == 404


def test_thumbs_down_feedback_reaches_dashboard(client):
    r = ask(client, "How do GLP-1 receptor agonists cause weight loss?")
    cid, mid = r["conversation_id"], r["message"]["id"]
    res = client.post("/api/feedback", json={
        "conversation_id": cid, "message_id": mid, "rating": "down",
        "reasons": ["incorrect", "missing_citations"], "comment": "Dose wrong",
    })
    assert res.status_code == 200 and res.json()["reasons"] == ["incorrect", "missing_citations"]

    d = client.get("/api/dashboard").json()
    assert d["feedback"]["down"] == 1 and d["feedback"]["satisfaction"] == 0
    reasons = {x["key"]: x["count"] for x in d["feedback"]["reasons"]}
    assert reasons["incorrect"] == 1 and reasons["missing_citations"] == 1 and reasons["too_long"] == 0
    neg = d["recent_negative"][0]
    assert neg["question"] == "How do GLP-1 receptor agonists cause weight loss?"
    assert neg["comment"] == "Dose wrong" and neg["conversation_id"] == cid
    # The feedback is also stored on the message, so the UI shows it when reopened
    msg = client.get(f"/api/conversations/{cid}").json()["messages"][1]
    assert msg["feedback"]["rating"] == "down"


def test_changing_feedback_updates_one_record(client):
    r = ask(client, "How does sleep affect memory consolidation?")
    body = {"conversation_id": r["conversation_id"], "message_id": r["message"]["id"]}
    client.post("/api/feedback", json={**body, "rating": "down", "reasons": ["incomplete"]})
    client.post("/api/feedback", json={**body, "rating": "up", "reasons": ["incomplete"]})
    assert db.feedback().count_documents({}) == 1
    rec = db.feedback().find_one({})
    assert rec["rating"] == "up" and rec["reasons"] == []
    d = client.get("/api/dashboard").json()
    assert d["feedback"]["up"] == 1 and d["feedback"]["satisfaction"] == 1.0


def test_feedback_validation(client):
    r = ask(client, "How does sleep affect memory consolidation?")
    body = {"conversation_id": r["conversation_id"], "message_id": r["message"]["id"]}
    assert client.post("/api/feedback", json={**body, "rating": "meh"}).status_code == 422
    assert client.post("/api/feedback", json={**body, "rating": "down", "reasons": ["bogus"]}).status_code == 422
    assert client.post("/api/feedback", json={**body, "message_id": "nope", "rating": "up"}).status_code == 404
    assert client.post("/api/feedback", json={**body, "conversation_id": "0" * 32, "rating": "up"}).status_code == 404


def test_dashboard_counts_routing_skips_and_tokens(client):
    ask(client, "hello")
    ask(client, "Can you give me a pasta recipe?")
    ask(client, "How does sleep affect memory consolidation?")
    d = client.get("/api/dashboard").json()
    u = d["usage"]
    assert u["answers"] == 3 and u["skipped_queries"] == 2
    assert u["intents"] == {"smalltalk": 1, "off_topic": 1, "research": 1}
    assert any(k.startswith("answer: ") for k in u["models"])
    assert u["tokens"]["input_tokens"] > 0
    assert d["feedback"]["satisfaction"] is None


def test_feedback_reasons_endpoint(client):
    keys = [r["key"] for r in client.get("/api/feedback/reasons").json()]
    assert "incorrect" in keys and "other" in keys
