"""User feedback on answers (thumbs up / thumbs down with reasons) and the dashboard aggregates."""
from typing import List, Optional

from . import db
from .memory import now

DOWN_REASONS = {
    "incorrect": "Incorrect or unsupported",
    "not_relevant": "Not relevant to my question",
    "missing_citations": "Missing or wrong citations",
    "incomplete": "Incomplete",
    "too_long": "Too long",
    "lost_context": "Ignored earlier conversation",
    "other": "Other",
}


class FeedbackError(ValueError):
    pass


class MessageNotFound(LookupError):
    pass


def _find_turn(conversation_id: str, message_id: str):
    doc = db.conversations().find_one({"_id": conversation_id}, {"messages": 1, "title": 1})
    if not doc:
        raise MessageNotFound("conversation")
    msgs = doc.get("messages", [])
    for i, m in enumerate(msgs):
        if m.get("id") == message_id and m.get("role") == "assistant":
            question = msgs[i - 1]["content"] if i > 0 and msgs[i - 1].get("role") == "user" else ""
            return doc, m, question
    raise MessageNotFound("message")


def submit(conversation_id: str, message_id: str, rating: str, reasons: Optional[List[str]] = None,
           comment: str = "") -> dict:
    if rating not in ("up", "down"):
        raise FeedbackError("rating must be 'up' or 'down'")
    reasons = list(dict.fromkeys(reasons or []))
    unknown = [r for r in reasons if r not in DOWN_REASONS]
    if unknown:
        raise FeedbackError(f"unknown reason(s): {', '.join(unknown)}")
    if rating == "up":
        reasons = []
    comment = (comment or "").strip()[:2000]
    doc, msg, question = _find_turn(conversation_id, message_id)
    meta = msg.get("meta") or {}
    ts = now()
    record = {
        "conversation_id": conversation_id,
        "message_id": message_id,
        "rating": rating,
        "reasons": reasons,
        "comment": comment,
        "question": question,
        "answer": msg.get("content", ""),
        "sources": [{"n": s.get("n"), "title": s.get("title"), "doi": s.get("doi"), "cited": s.get("cited")}
                    for s in msg.get("sources", [])],
        "intent": meta.get("intent", ""),
        "models": meta.get("models", {}),
        "updated_at": ts,
    }
    # One feedback per answer; a second click updates it.
    db.feedback().update_one(
        {"conversation_id": conversation_id, "message_id": message_id},
        {"$set": record, "$setOnInsert": {"created_at": ts}},
        upsert=True,
    )
    db.conversations().update_one(
        {"_id": conversation_id, "messages.id": message_id},
        {"$set": {"messages.$.feedback": {"rating": rating, "reasons": reasons, "comment": comment}}},
    )
    return {"ok": True, "rating": rating, "reasons": reasons}


def dashboard(recent_limit: int = 20) -> dict:
    fb = list(db.feedback().find({}, {"_id": 0}).sort("updated_at", -1))
    up = sum(1 for f in fb if f["rating"] == "up")
    down = len(fb) - up
    reason_counts = {k: 0 for k in DOWN_REASONS}
    for f in fb:
        if f["rating"] == "down":
            for r in f.get("reasons", []):
                reason_counts[r] = reason_counts.get(r, 0) + 1

    # Usage across all answers: intents (how many queries were skipped), model routing and tokens.
    intents: dict = {}
    models: dict = {}
    tokens = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0}
    answers = 0
    no_evidence = 0
    latency = []
    pipeline = [
        {"$unwind": "$messages"},
        {"$match": {"messages.role": "assistant"}},
        {"$project": {"_id": 0, "meta": "$messages.meta"}},
    ]
    for row in db.conversations().aggregate(pipeline):
        meta = row.get("meta") or {}
        answers += 1
        intent = "error" if meta.get("error") else (meta.get("intent") or "unknown")
        intents[intent] = intents.get(intent, 0) + 1
        if meta.get("no_evidence"):
            no_evidence += 1
        for role, model in (meta.get("models") or {}).items():
            key = f"{role}: {model}"
            models[key] = models.get(key, 0) + 1
        for k in tokens:
            tokens[k] += int((meta.get("usage") or {}).get(k, 0))
        if meta.get("latency_ms") is not None:
            latency.append(int(meta["latency_ms"]))

    skipped = intents.get("smalltalk", 0) + intents.get("off_topic", 0)
    return {
        "feedback": {
            "total": len(fb),
            "up": up,
            "down": down,
            "satisfaction": round(up / len(fb), 4) if fb else None,
            "reasons": [{"key": k, "label": DOWN_REASONS[k], "count": reason_counts[k]} for k in DOWN_REASONS],
        },
        "usage": {
            "conversations": db.conversations().count_documents({}),
            "answers": answers,
            "intents": intents,
            "skipped_queries": skipped,
            "no_evidence": no_evidence,
            "models": models,
            "tokens": tokens,
            "avg_tokens_per_answer": round((tokens["input_tokens"] + tokens["output_tokens"]) / answers) if answers else 0,
            "avg_latency_ms": round(sum(latency) / len(latency)) if latency else 0,
        },
        "recent_negative": [
            {k: f.get(k) for k in ("conversation_id", "message_id", "question", "answer", "reasons", "comment", "updated_at", "models")}
            for f in fb if f["rating"] == "down"
        ][:recent_limit],
        "reason_labels": DOWN_REASONS,
    }
