"""All settings come from environment variables (or a .env file). Defaults suit local development."""
import os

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

        # Claude. The SDK also resolves credentials from `ant auth login` when no key is set.
        self.ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
        # Model routing: a small model runs the planner sub-agent and memory summaries; answers go to
        # the standard model, and questions the planner marks "complex" go to the most capable model.
        self.MODEL_FAST = os.getenv("MODEL_FAST", "claude-haiku-5-5")
        self.MODEL_ANSWER = os.getenv("MODEL_ANSWER", "claude-sonnet-5-5")
        self.MODEL_ANSWER_COMPLEX = os.getenv("MODEL_ANSWER_COMPLEX", "claude-opus-5-5")
        self.REFUSAL_FALLBACKS = _bool("REFUSAL_FALLBACKS", True)

        # Retrieval: vector search returns RETRIEVE_K chunks, the reranker keeps RERANK_K.
        self.RETRIEVE_K = _int("RETRIEVE_K", 10)
        self.RERANK_K = _int("RERANK_K", 5)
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
