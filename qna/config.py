"""All settings come from environment variables (or a .env file). Defaults suit local development."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


class Config:
    def __init__(self) -> None:
        self.PORT = _int("PORT", 8000)
        self.LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

        # MongoDB Atlas: one database holds the Publication Collection (written by the ingestion flow)
        # and the Conversation Collection (written by this Q&A flow).
        self.MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
        self.MONGODB_DB = os.getenv("MONGODB_DB", "research_os")
        self.PUBLICATIONS_COLLECTION = os.getenv("PUBLICATIONS_COLLECTION", "publications")
        self.CONVERSATIONS_COLLECTION = os.getenv("CONVERSATIONS_COLLECTION", "conversations")
        self.FEEDBACK_COLLECTION = os.getenv("FEEDBACK_COLLECTION", "feedback")
        self.VECTOR_INDEX = os.getenv("VECTOR_INDEX", "publication_vector_index")
        # Use Atlas $vectorSearch when the index exists; otherwise cosine similarity runs in the app.
        self.USE_ATLAS_VECTOR = _bool("USE_ATLAS_VECTOR", True)

        # Gemini Embedding 2 -> 768-dimensional vectors. Must match what the ingestion flow used.
        self.GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
        self.EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-2")
        self.EMBEDDING_DIM = _int("EMBEDDING_DIM", 768)

        # Ingestion. "hybrid" (default): each page goes to a Gemini vision model with its text layer and comes
        # back as headings, text, tables (Markdown), formulas (LaTeX) and figures (caption + description);
        # chunks follow sections, with one chunk per table and per figure. "simple": plain text, sentence
        # chunks of ~1100 characters per page (no model calls; used by the tests).
        self.INGEST_STRATEGY = os.getenv("INGEST_STRATEGY", "hybrid").strip().lower()
        self.PARSE_MODEL = os.getenv("PARSE_MODEL", "gemini-3.8-flash")
        self.PARSE_WORKERS = _int("PARSE_WORKERS", 6)
        self.PARSE_THINKING = os.getenv("PARSE_THINKING", "low").strip().lower()  # "" = model default
        self.PARSE_CACHE_DIR = os.getenv("PARSE_CACHE_DIR", str(Path(__file__).resolve().parent.parent / ".parse_cache"))
        # Grounding check: share of numbers / words in the model's text and tables that must occur in the
        # PDF's own text layer, else the page falls back to the raw text layer.
        self.PARSE_MIN_NUMBER_MATCH = _float("PARSE_MIN_NUMBER_MATCH", 0.97)
        self.PARSE_MIN_WORD_MATCH = _float("PARSE_MIN_WORD_MATCH", 0.95)
        self.CHUNK_MAX_TOKENS = _int("CHUNK_MAX_TOKENS", 450)

        # Text generation (planner, answers, summaries): "gemini" (default, uses GEMINI_API_KEY) or "anthropic".
        self.LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
        # Claude, only when LLM_PROVIDER=anthropic. The SDK also resolves `ant auth login` credentials.
        self.ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
        # Model routing: a small model runs the planner sub-agent and memory summaries; answers go to
        # the standard model, and questions the planner marks "complex" go to the complex-answer model
        # (with more thinking).
        defaults = {
            "gemini": ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.8-flash"),
            "anthropic": ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"),
        }.get(self.LLM_PROVIDER, ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.8-flash"))
        self.MODEL_FAST = os.getenv("MODEL_FAST", defaults[0])
        self.MODEL_ANSWER = os.getenv("MODEL_ANSWER", defaults[1])
        self.MODEL_ANSWER_COMPLEX = os.getenv("MODEL_ANSWER_COMPLEX", defaults[2])
        self.REFUSAL_FALLBACKS = _bool("REFUSAL_FALLBACKS", True)

        # Retrieval: vector search returns RETRIEVE_K chunks, the reranker keeps RERANK_K (RERANK_K_BROAD when
        # the planner rates the question broad: a list or overview such as "what are the targets in PAH?").
        # At most MAX_CHUNKS_PER_PAPER of the kept chunks come from one paper (0 = no limit), so one paper whose
        # abstract matches a broad question well cannot fill every slot.
        self.RETRIEVE_K = _int("RETRIEVE_K", 30)
        self.RERANK_K = _int("RERANK_K", 5)
        self.RERANK_K_BROAD = _int("RERANK_K_BROAD", 8)
        self.MAX_CHUNKS_PER_PAPER = _int("MAX_CHUNKS_PER_PAPER", 2)
        self.NUM_CANDIDATES = _int("NUM_CANDIDATES", 150)
        # Chunks whose cosine similarity to the question is below this are dropped as irrelevant.
        self.MIN_SIMILARITY = _float("MIN_SIMILARITY", 0.65)
        # Reranker for top 10 -> top 5: "auto" uses Voyage when VOYAGE_API_KEY is set, else the heuristic.
        self.RERANKER = os.getenv("RERANKER", "auto").strip().lower()
        self.VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "")
        self.VOYAGE_RERANK_MODEL = os.getenv("VOYAGE_RERANK_MODEL", "rerank-2.5")
        self.VOYAGE_BASE_URL = os.getenv("VOYAGE_BASE_URL", "")
        self.HYDE_ENABLED = _bool("HYDE_ENABLED", True)
        self.HYDE_WEIGHT = _float("HYDE_WEIGHT", 0.5)

        # Memory: the last MEMORY_WINDOW_TURNS question/answer pairs are kept word for word (short-term),
        # older turns are folded into a rolling summary snapshot (long-term).
        self.MEMORY_WINDOW_TURNS = _int("MEMORY_WINDOW_TURNS", 4)
        # Effective window: the most tokens of conversation memory sent with a question, however big
        # the model's context window is. Keeps cost flat as a conversation grows.
        self.MEMORY_TOKEN_BUDGET = _int("MEMORY_TOKEN_BUDGET", 1200)
        self.SOURCE_TOKEN_BUDGET = _int("SOURCE_TOKEN_BUDGET", 3500)
        self.SUMMARY_MAX_WORDS = _int("SUMMARY_MAX_WORDS", 160)

        self.MAX_QUESTION_CHARS = _int("MAX_QUESTION_CHARS", 2000)
        self.MAX_MESSAGES_PER_CONVERSATION = _int("MAX_MESSAGES_PER_CONVERSATION", 400)


config = Config()
