"""Gemini Embedding 2: text -> 768-dimensional, L2-normalised vectors (dot product == cosine)."""
from typing import List

import numpy as np

from .config import config

_client = None


def _get_client():
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set (needed to embed questions).")
        from google import genai

        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def normalize(v) -> List[float]:
    a = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(a))
    return (a / n if n else a).tolist()


def embed(texts: List[str], task_type: str = "RETRIEVAL_QUERY") -> List[List[float]]:
    from google.genai import types

    texts = [t if t and t.strip() else " " for t in texts]  # the API rejects empty strings
    out: List[List[float]] = []
    for i in range(0, len(texts), 100):
        batch = texts[i:i + 100]
        res = _get_client().models.embed_content(
            model=config.EMBEDDING_MODEL,
            # One Content per text: gemini-embedding-2 treats a bare list of strings as ONE input.
            contents=[types.Content(parts=[types.Part(text=t)]) for t in batch],
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=config.EMBEDDING_DIM),
        )
        if len(res.embeddings) != len(batch):
            raise RuntimeError(f"Embedding API returned {len(res.embeddings)} vectors for {len(batch)} texts")
        for e in res.embeddings:
            if len(e.values) != config.EMBEDDING_DIM:
                raise RuntimeError(
                    f"{config.EMBEDDING_MODEL} returned {len(e.values)} dimensions, expected {config.EMBEDDING_DIM}."
                )
            out.append(normalize(e.values))
    return out
