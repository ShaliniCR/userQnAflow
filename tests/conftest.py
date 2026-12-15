"""Shared fixtures: in-memory MongoDB (mongomock), a deterministic fake embedder and a scripted fake Claude.

No API keys or network are needed to run the test suite.
"""
import hashlib
import re
from pathlib import Path

import mongomock
import numpy as np
import pytest

from qna import db as dbmod
from qna import llm as llmmod
from qna.config import config
from qna.ingest import ingest_folder
from qna.llm import LLMResult

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PDFS = ROOT / "tests" / "fixtures" / "pdfs"  # small draft PDFs, independent of the real library


def fake_embed(texts, task_type="RETRIEVAL_QUERY"):
    """Bag-of-words hashing: texts sharing words get similar vectors. L2-normalised like the real one."""
    out = []
    for t in texts:
        v = np.zeros(config.EMBEDDING_DIM, dtype=np.float32)
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            if len(w) > 2:
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % config.EMBEDDING_DIM] += 1.0
        n = np.linalg.norm(v)
        out.append((v / n if n else v).tolist())
    return out


class EmbedSpy:
    def __init__(self):
        self.calls = []

    def __call__(self, texts, task_type="RETRIEVAL_QUERY"):
        self.calls.append((list(texts), task_type))
        return fake_embed(texts, task_type)


TOPIC_WORDS = {
    "glp-1": ["glp", "semaglutide", "tirzepatide", "weight", "obesity"],
    "gut microbiome and immunotherapy": ["microbiome", "checkpoint", "immunotherapy", "fmt", "antibiotic"],
    "sleep and memory": ["sleep", "memory", "rem", "spindle"],
}


def detect_topic(text: str) -> str:
    t = text.lower()
    for topic, words in TOPIC_WORDS.items():
        if any(w in t for w in words):
            return topic
    return ""


class FakeLLM:
    """Scripted stand-in for ClaudeLLM. Records every call; behaviour can be overridden per test."""

    def __init__(self):
        self.calls = []
        self.planner_override = None  # dict, or callable(prompt) -> dict
        self.answer_text = "GLP-1 receptor agonists reduce appetite through hypothalamic signalling [1]. Trials report sizeable weight loss [2]."
        self.answer_stop = "end_turn"
        self.raise_on = set()

    def complete(self, *, purpose, model, system, prompt, max_tokens, effort="low", schema=None):
        self.calls.append({"purpose": purpose, "model": model, "system": system, "prompt": prompt,
                           "max_tokens": max_tokens, "effort": effort, "schema": schema})
        if purpose in self.raise_on:
            from qna.llm import LLMError
            raise LLMError("The answer service is busy right now. Please try again in a minute.")
        usage = {"input_tokens": 100, "output_tokens": 20, "cache_read_tokens": 0, "cache_write_tokens": 0}
        if purpose == "planner":
            data = self._plan(prompt)
            return LLMResult(text="{}", model=model, stop_reason="end_turn", usage=usage, data=data)
        if purpose == "summary":
            return LLMResult(text="The user asked about GLP-1 receptor agonists and weight loss.", model=model,
                             stop_reason="end_turn", usage=usage)
        if purpose == "conversational":
            return LLMResult(text="You first asked about GLP-1 receptor agonists.", model=model,
                             stop_reason="end_turn", usage=usage)
        return LLMResult(text=self.answer_text, model=model, stop_reason=self.answer_stop,
                         usage={**usage, "output_tokens": 80})

    def _plan(self, prompt):
        if self.planner_override is not None:
            return self.planner_override(prompt) if callable(self.planner_override) else dict(self.planner_override)
        q = re.search(r"<question>(.*?)</question>", prompt, re.S).group(1).strip()
        active = re.search(r"<active_topic>(.*?)</active_topic>", prompt).group(1)
        ql = q.lower()
        if any(w in ql for w in ("recipe", "football", "weather")):
            return {"intent": "off_topic", "is_follow_up": False, "topic_shift": False, "standalone_question": q,
                    "topic": "", "hyde_passage": "", "complexity": "simple",
                    "reply": "I only answer research questions about the publication library."}
        if "what did i ask" in ql:
            return {"intent": "conversational", "is_follow_up": True, "topic_shift": False, "standalone_question": q,
                    "topic": "", "hyde_passage": "", "complexity": "simple", "reply": ""}
        topic = detect_topic(q)
        follow = bool(re.search(r"\b(it|they|their|its|them|those)\b", ql)) and active != "none"
        if follow and not topic:
            topic = active
        shift = active not in ("none", "") and topic != "" and topic != active
        standalone = q
        if follow and not shift:
            standalone = re.sub(r"\b(they|them|it)\b", "GLP-1 receptor agonists" if "glp" in active else active, q)
        return {"intent": "research", "is_follow_up": follow, "topic_shift": shift,
                "standalone_question": standalone, "topic": topic,
                "hyde_passage": f"A study of {topic or q} found relevant effects.",
                "complexity": "complex" if "compare" in ql else "simple",
                "scope": "broad" if ql.startswith("what are") else "focused", "reply": ""}

    def of(self, purpose):
        return [c for c in self.calls if c["purpose"] == purpose]


@pytest.fixture(autouse=True)
def no_real_reranker(monkeypatch):
    """Never call the real Voyage API from tests, even if VOYAGE_API_KEY is in .env."""
    monkeypatch.setattr(config, "RERANKER", "heuristic")
    monkeypatch.setattr("qna.reranker._client", None)


@pytest.fixture(autouse=True)
def no_real_page_parser(monkeypatch, tmp_path):
    """Tests ingest with the simple chunker unless they pass a fake parser; never call Gemini vision."""
    monkeypatch.setattr(config, "INGEST_STRATEGY", "simple")
    monkeypatch.setattr(config, "PARSE_CACHE_DIR", str(tmp_path / "parse_cache"))

    def _blocked(*a, **k):
        raise AssertionError("tests must not call the real page parser")

    monkeypatch.setattr("qna.page_parser.gemini_parse", _blocked)


@pytest.fixture
def mongo(monkeypatch):
    monkeypatch.setattr(dbmod, "_client", mongomock.MongoClient())
    monkeypatch.setattr(dbmod, "_indexed", False)
    monkeypatch.setattr(dbmod, "_vector_ready", {"t": 0.0, "ok": False})
    monkeypatch.setattr(config, "USE_ATLAS_VECTOR", False)
    yield dbmod.get_db()


@pytest.fixture
def embed_spy(monkeypatch):
    spy = EmbedSpy()
    monkeypatch.setattr("qna.retrieval.embed", spy)
    return spy


@pytest.fixture
def fake_llm():
    fake = FakeLLM()
    previous = llmmod._llm
    llmmod.set_llm(fake)
    yield fake
    llmmod.set_llm(previous)


@pytest.fixture
def library(mongo, embed_spy, monkeypatch):
    """The three draft PDFs ingested into the in-memory Publication Collection."""
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.05)  # hashing vectors score lower than real embeddings
    counts = ingest_folder(SAMPLE_PDFS, embed_fn=fake_embed)
    return counts


@pytest.fixture
def qa(library, fake_llm, embed_spy):
    """Everything wired: library, fake Claude, fake embeddings."""
    return {"llm": fake_llm, "embed": embed_spy, "library": library}
