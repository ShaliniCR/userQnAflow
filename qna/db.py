"""MongoDB access: one client per process, indexes created once, Atlas vector index status cached."""
import logging
import time
from typing import Optional

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database

from .config import config

logger = logging.getLogger(__name__)

_client: Optional[MongoClient] = None
_indexed = False
_vector_ready = {"t": 0.0, "ok": False}
_VECTOR_STATUS_TTL = 60.0


def get_client() -> MongoClient:
    global _client
    if _client is None:
        _client = MongoClient(config.MONGODB_URI, serverSelectionTimeoutMS=8000, appname="researchos-qna")
    return _client


def get_db() -> Database:
    global _indexed
    db = get_client()[config.MONGODB_DB]
    if not _indexed:
        _ensure_indexes(db)
        _indexed = True
    return db


def publications():
    return get_db()[config.PUBLICATIONS_COLLECTION]


def conversations():
    return get_db()[config.CONVERSATIONS_COLLECTION]


def feedback():
    return get_db()[config.FEEDBACK_COLLECTION]


def _ensure_indexes(db: Database) -> None:
    try:
        db[config.CONVERSATIONS_COLLECTION].create_index([("updated_at", DESCENDING)])
        db[config.FEEDBACK_COLLECTION].create_index(
            [("conversation_id", ASCENDING), ("message_id", ASCENDING)], unique=True
        )
        db[config.FEEDBACK_COLLECTION].create_index([("created_at", DESCENDING)])
        db[config.PUBLICATIONS_COLLECTION].create_index([("doi", ASCENDING)])
    except Exception as e:  # never block requests on index creation
        logger.warning("Could not create indexes: %s", e)


def vector_index_ready() -> bool:
    """True when the Atlas vector search index exists and is queryable. Cached for a minute."""
    if not config.USE_ATLAS_VECTOR:
        return False
    now = time.time()
    if now - _vector_ready["t"] < _VECTOR_STATUS_TTL:
        return _vector_ready["ok"]
    ok = False
    try:
        for idx in publications().list_search_indexes(config.VECTOR_INDEX):
            ok = bool(idx.get("queryable"))
    except Exception as e:  # local MongoDB or mongomock: no search indexes
        logger.info("Atlas vector search unavailable (%s); using in-app cosine similarity.", e)
    _vector_ready.update(t=now, ok=ok)
    return ok


def ping() -> bool:
    try:
        get_client().admin.command("ping")
        return True
    except Exception:
        return False
