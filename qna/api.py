"""HTTP API for the chatbot, plus the static UI at /."""
import logging
from pathlib import Path
from typing import List, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import db, feedback as fb, memory as mem
from .config import config
from .pipeline import ConversationFull, ConversationNotFound, answer_question

logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("qna")

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(title="ResearchOS - Question Answering", version="1.0.0")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=config.MAX_QUESTION_CHARS)
    conversation_id: Optional[str] = None

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v

    @field_validator("conversation_id")
    @classmethod
    def blank_is_none(cls, v: Optional[str]) -> Optional[str]:
        return v.strip() or None if isinstance(v, str) else v


class FeedbackRequest(BaseModel):
    conversation_id: str
    message_id: str
    rating: str = Field(..., pattern="^(up|down)$")
    reasons: List[str] = Field(default_factory=list, max_length=len(fb.DOWN_REASONS))
    comment: str = Field("", max_length=2000)


@app.get("/api/health")
def health():
    ok = db.ping()
    return {
        "status": "ok" if ok else "degraded",
        "mongo": ok,
        "vector_search": ("atlas" if db.vector_index_ready() else "in_app") if ok else None,
        "publications": db.publications().estimated_document_count() if ok else None,
        "embedding_model": f"{config.EMBEDDING_MODEL} ({config.EMBEDDING_DIM}-d)",
        "models": {"planner": config.MODEL_FAST, "answer": config.MODEL_ANSWER, "complex": config.MODEL_ANSWER_COMPLEX},
    }


@app.post("/api/chat")
def chat(req: ChatRequest, background: BackgroundTasks):
    try:
        result = answer_question(req.question, req.conversation_id)
    except ConversationNotFound:
        raise HTTPException(404, "Conversation not found. Start a new conversation.")
    except ConversationFull:
        raise HTTPException(409, "This conversation has reached its length limit. Please start a new one.")
    # Long-term memory: fold old turns into the summary snapshot after the response is sent.
    background.add_task(mem.safe_refresh_summary, result["conversation_id"])
    return result


@app.get("/api/conversations")
def list_conversations(limit: int = 50):
    limit = max(1, min(limit, 200))
    cur = db.conversations().find(
        {}, {"title": 1, "updated_at": 1, "created_at": 1, "message_count": 1}
    ).sort("updated_at", -1).limit(limit)
    return [{"id": d["_id"], "title": d.get("title", ""), "updated_at": d.get("updated_at"),
             "created_at": d.get("created_at"), "turns": d.get("message_count", 0) // 2} for d in cur]


@app.get("/api/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    if not mem.valid_id(conversation_id):
        raise HTTPException(404, "Conversation not found.")
    doc = db.conversations().find_one({"_id": conversation_id})
    if not doc:
        raise HTTPException(404, "Conversation not found.")
    return {
        "id": doc["_id"],
        "title": doc.get("title", ""),
        "created_at": doc.get("created_at"),
        "updated_at": doc.get("updated_at"),
        "messages": doc.get("messages", []),
        "memory": {
            "summary": doc.get("summary", ""),
            "summary_updated_at": doc.get("summary_updated_at"),
            "summarized_upto": doc.get("summarized_upto", 0),
            "active_context": doc.get("active_context", {}),
            "window_turns": config.MEMORY_WINDOW_TURNS,
            "token_budget": config.MEMORY_TOKEN_BUDGET,
        },
        "stats": doc.get("stats", {}),
    }


@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(conversation_id: str):
    if not mem.valid_id(conversation_id):
        raise HTTPException(404, "Conversation not found.")
    res = db.conversations().delete_one({"_id": conversation_id})
    if not res.deleted_count:
        raise HTTPException(404, "Conversation not found.")
    db.feedback().delete_many({"conversation_id": conversation_id})
    return {"ok": True}


@app.post("/api/feedback")
def post_feedback(req: FeedbackRequest):
    try:
        return fb.submit(req.conversation_id, req.message_id, req.rating, req.reasons, req.comment)
    except fb.FeedbackError as e:
        raise HTTPException(422, str(e))
    except fb.MessageNotFound:
        raise HTTPException(404, "Answer not found.")


@app.get("/api/feedback/reasons")
def feedback_reasons():
    return [{"key": k, "label": v} for k, v in fb.DOWN_REASONS.items()]


@app.get("/api/dashboard")
def get_dashboard():
    return fb.dashboard()


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND / "index.html")
