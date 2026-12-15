"""The Question Answering Flow, step by step as in the workflow diagram.

  user question
    -> new conversation?  yes: create conversation ID, save question     no: save question, retrieve memory
    -> planner sub-agent: relevance gate, contextualize, topic shift (context bleeding), HyDE, complexity
         (irrelevant query -> short reply, no retrieval, no large model)
    -> Gemini Embedding 2 (768-d) of question + HyDE passage
    -> MongoDB vector search (cosine) -> top 10 chunks -> rerank -> top 5
    -> answer model (Gemini by default; routed by complexity) with conversation context + publication metadata + top 5 chunks
    -> answer with source citations
    -> save answer with conversation ID; summary snapshot refreshed in the background
  follow-up question -> same flow with the stored memory

Every step is recorded in a trace that the API returns and the UI shows.
"""
import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional

from . import memory as mem
from .answer import generate_answer, generate_conversational
from .config import config
from .llm import LLMError
from .planner import plan_question
from .retrieval import retrieve

logger = logging.getLogger(__name__)

NO_EVIDENCE_REPLY = (
    "I couldn't find publications in the library that address this question, so I won't guess. "
    "Try rephrasing it with more specific terms, or ask about a topic covered by the uploaded publications."
)
ERROR_REPLY = "Sorry, something went wrong while answering. Please try again."


class ConversationNotFound(Exception):
    pass


class ConversationFull(Exception):
    pass


@dataclass
class Trace:
    steps: List[dict] = field(default_factory=list)
    _t0: float = field(default_factory=time.perf_counter)

    def add(self, step: str, label: str, status: str = "done", **detail) -> None:
        self.steps.append({
            "step": step, "label": label, "status": status,
            "ms": round((time.perf_counter() - self._t0) * 1000), "detail": detail,
        })


def _sum_usage(*usages: dict) -> dict:
    keys = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
    return {k: sum(int((u or {}).get(k, 0)) for u in usages) for k in keys}


def answer_question(question: str, conversation_id: Optional[str] = None) -> dict:
    question = question.strip()
    trace = Trace()
    started = time.perf_counter()

    # 1. New conversation or existing?
    if not conversation_id:
        conversation_id = mem.new_conversation_id()
        is_new = True
        mem.create_conversation(conversation_id, question)
        memory = mem.empty_memory(conversation_id)
        trace.add("conversation", "Created new conversation ID and saved the question", conversation_id=conversation_id)
    else:
        is_new = False
        if not mem.valid_id(conversation_id) or not mem.exists(conversation_id):
            raise ConversationNotFound(conversation_id)
        if mem.message_count(conversation_id) >= config.MAX_MESSAGES_PER_CONVERSATION:
            raise ConversationFull(conversation_id)
        # Memory is read before the new question is appended, so it holds only earlier turns.
        memory = mem.load_memory(conversation_id) or mem.empty_memory(conversation_id)
        mem.append_user_message(conversation_id, question)
        trace.add(
            "memory", "Retrieved conversation memory",
            recent_turns=len(memory["recent_turns"]), has_summary=bool(memory["summary"]),
            active_topic=memory["active_context"].get("topic", ""),
        )

    plan = None
    try:
        # 2. Planner sub-agent
        plan = plan_question(question, memory)
        trace.add(
            "planner", "Planner sub-agent classified and contextualized the question",
            intent=plan.intent, source=plan.source, model=plan.model or None,
            standalone_question=plan.standalone_question, is_follow_up=plan.is_follow_up,
            topic_shift=plan.topic_shift, topic=plan.topic, complexity=plan.complexity,
            hyde_passage=plan.hyde_passage or None, usage=plan.usage or None,
        )
        meta = {
            "intent": plan.intent, "standalone_question": plan.standalone_question, "topic": plan.topic,
            "is_follow_up": plan.is_follow_up, "topic_shift": plan.topic_shift, "complexity": plan.complexity,
            "scope": plan.scope,
        }

        if plan.intent in ("smalltalk", "off_topic"):
            trace.add("skip", "Skipped retrieval and answer model (not a research question)", intent=plan.intent)
            return _finish(conversation_id, is_new, plan.reply or NO_EVIDENCE_REPLY, [], meta,
                           usage=plan.usage, models={"planner": plan.model}, trace=trace, started=started,
                           active_context=None)

        ctx = mem.build_memory_context(memory, topic_shift=plan.topic_shift)
        trace.add(
            "context", "Built the effective memory window" + (" (topic shift: earlier turns left out)" if plan.topic_shift else ""),
            tokens=ctx["tokens"], budget=config.MEMORY_TOKEN_BUDGET, turns_included=ctx["turns_included"],
            turns_available=ctx["turns_available"], summary_used=ctx["summary_used"],
        )

        if plan.intent == "conversational":
            out = generate_conversational(question, ctx["text"])
            trace.add("answer", "Answered from conversation memory", model=out["model"], usage=out["usage"])
            return _finish(conversation_id, is_new, out["text"], [], meta,
                           usage=_sum_usage(plan.usage, out["usage"]),
                           models={"planner": plan.model, "answer": out["model"]}, trace=trace, started=started,
                           active_context=None)

        # 3-5. Embed (HyDE), vector search top 30, rerank top 5 (8 for broad questions, spread across papers)
        broad = plan.scope == "broad"
        r = retrieve(plan.standalone_question, plan.hyde_passage, broad=broad)
        trace.add("embedding", f"Embedded the question with {config.EMBEDDING_MODEL}",
                  dimensions=r["dimensions"], hyde_used=r["hyde_used"])
        trace.add("vector_search", f"Vector search returned the top {len(r['candidates'])} chunks",
                  method=r["search"]["method"], k=config.RETRIEVE_K,
                  results=[_brief(c, "vector_score") for c in r["candidates"]])
        rk = r["rerank"]
        rk_label = {"voyage": f"Voyage {rk.get('model')}", "heuristic": "heuristic"}.get(rk["method"], rk["method"])
        trace.add("rerank", f"Reranked ({rk_label}) and kept the top {len(r['chunks'])}",
                  k=config.RERANK_K_BROAD if broad else config.RERANK_K, scope=plan.scope,
                  per_paper=rk.get("per_paper"), min_similarity=config.MIN_SIMILARITY, method=rk["method"],
                  model=rk.get("model"), tokens=rk.get("tokens"), fallback_reason=rk.get("fallback_reason"),
                  results=[_brief(c, "relevance") for c in r["chunks"]])

        meta["hyde_used"] = r["hyde_used"]
        meta["reranker"] = r["rerank"]["method"]
        reranker_model = r["rerank"].get("model") if r["rerank"]["method"] == "voyage" else None
        if not r["chunks"]:
            trace.add("skip", "No chunk passed the relevance threshold; answer model not called")
            return _finish(conversation_id, is_new, NO_EVIDENCE_REPLY, [], {**meta, "no_evidence": True},
                           usage=plan.usage, models={"planner": plan.model}, trace=trace, started=started,
                           active_context=None)  # nothing found: keep the previous topic for follow-ups

        # 6-7. Answer with context, metadata and top 5 chunks
        out = generate_answer(question, plan.standalone_question, r["chunks"], ctx["text"], plan.complexity,
                              scope=plan.scope)
        trace.add("answer", "Generated the scientific answer", model=out["model"],
                  routed_for=plan.complexity, usage=out["usage"], stop_reason=out["stop_reason"],
                  cited=[s["n"] for s in out["sources"] if s["cited"]])
        cited_sources = [s for s in out["sources"] if s["cited"]]
        return _finish(conversation_id, is_new, out["text"], out["sources"], meta,
                       usage=_sum_usage(plan.usage, out["usage"]),
                       models={"planner": plan.model, "reranker": reranker_model, "answer": out["model"]},
                       trace=trace, started=started,
                       active_context=mem.next_active_context(memory, plan.topic, plan.topic_shift, cited_sources))
    except LLMError as e:
        logger.error("Model call failed: %s", e)
        trace.add("error", "Model call failed", status="error", message=e.user_message)
        return _finish(conversation_id, is_new, e.user_message, [], {"intent": plan.intent if plan else "", "error": True},
                       usage={}, models={}, trace=trace, started=started, active_context=None)
    except Exception:
        logger.exception("Pipeline failed")
        trace.add("error", "Unexpected error", status="error")
        return _finish(conversation_id, is_new, ERROR_REPLY, [], {"intent": plan.intent if plan else "", "error": True},
                       usage={}, models={}, trace=trace, started=started, active_context=None)


def _brief(c: dict, score_key: str) -> dict:
    return {"title": c.get("title", ""), "page": c.get("page"), "score": round(float(c.get(score_key, 0.0)), 4)}


def _finish(conversation_id, is_new, text, sources, meta, *, usage, models, trace, started, active_context) -> dict:
    trace.add("save", "Saved question, answer and conversation ID to the Conversation Collection")
    meta = {**meta, "usage": usage or {}, "models": {k: v for k, v in (models or {}).items() if v},
            "latency_ms": round((time.perf_counter() - started) * 1000), "trace": trace.steps}
    msg = mem.append_assistant_message(conversation_id, text, sources=sources, meta=meta, active_context=active_context)
    return {
        "conversation_id": conversation_id,
        "is_new": is_new,
        "message": {"id": msg["id"], "role": "assistant", "content": text, "sources": sources,
                    "meta": {k: v for k, v in meta.items() if k != "trace"},
                    "created_at": msg["created_at"].isoformat()},
        "trace": trace.steps,
    }
