"""Minimal PDF ingestion into the Publication Collection, matching the Document Ingestion Flow's schema.

The full ingestion flow (S3 upload, PyMuPDF, LangChain chunking) is a separate service; this module
exists so the Q&A flow can be run end to end on a few PDFs. Each chunk document stores:
  text, embedding (Gemini Embedding 2, 768-d), title, doi, pmid, page, metadata{authors, journal, year, source}
"""
import json
import logging
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional

from pypdf import PdfReader

from . import db
from .embeddings import embed

logger = logging.getLogger(__name__)

CHUNK_CHARS = 1100
OVERLAP_CHARS = 180


def extract_pages(pdf_path: Path) -> List[str]:
    reader = PdfReader(str(pdf_path))
    return [" ".join((p.extract_text() or "").split()) for p in reader.pages]


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> List[str]:
    """Split on sentence boundaries into ~size-character chunks, carrying ~overlap characters forward."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: List[str] = []
    cur = ""
    for s in sentences:
        if not s:
            continue
        if cur and len(cur) + 1 + len(s) > size:
            chunks.append(cur.strip())
            tail = cur[-overlap:]
            cur = tail[tail.find(" ") + 1:] if " " in tail else tail
        cur = f"{cur} {s}".strip()
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def ingest_pdf(pdf_path: Path, meta: Dict, embed_fn: Callable = embed) -> int:
    """Replace any earlier chunks of this publication (matched by DOI) with fresh ones. Returns chunk count."""
    pages = extract_pages(pdf_path)
    docs = []
    for page_no, text in enumerate(pages, start=1):
        for chunk in chunk_text(text):
            docs.append({
                "publication_id": meta["doi"],
                "title": meta["title"],
                "doi": meta["doi"],
                "pmid": meta.get("pmid", ""),
                "page": page_no,
                "text": chunk,
                "metadata": {
                    "authors": meta.get("authors", ""),
                    "journal": meta.get("journal", ""),
                    "year": meta.get("year"),
                    "source_file": pdf_path.name,
                    "status": meta.get("status", ""),
                },
            })
    if not docs:
        raise ValueError(f"No text could be extracted from {pdf_path.name}")
    vectors = embed_fn([d["text"] for d in docs], "RETRIEVAL_DOCUMENT")
    for d, v in zip(docs, vectors):
        d["embedding"] = v
    db.publications().delete_many({"doi": meta["doi"]})
    db.publications().insert_many(docs)
    logger.info("Ingested %s: %d pages, %d chunks", pdf_path.name, len(pages), len(docs))
    return len(docs)


def ingest_folder(folder: Path, embed_fn: Callable = embed, manifest_name: str = "manifest.json") -> Dict[str, int]:
    """Ingest every PDF listed in the folder's manifest.json (title, DOI, PMID and other metadata per file)."""
    manifest = json.loads((folder / manifest_name).read_text(encoding="utf-8"))
    result = {}
    for entry in manifest:
        result[entry["file"]] = ingest_pdf(folder / entry["file"], entry, embed_fn)
    return result


def create_vector_index(dimensions: int, index_name: Optional[str] = None) -> str:
    """Create the Atlas Vector Search index on publications.embedding (cosine). Atlas only."""
    from pymongo.operations import SearchIndexModel

    from .config import config

    name = index_name or config.VECTOR_INDEX
    existing = [i.get("name") for i in db.publications().list_search_indexes()]
    if name in existing:
        return f"Index '{name}' already exists."
    model = SearchIndexModel(
        name=name,
        type="vectorSearch",
        definition={"fields": [
            {"type": "vector", "path": "embedding", "numDimensions": dimensions, "similarity": "cosine"},
            {"type": "filter", "path": "doi"},
        ]},
    )
    db.publications().create_search_index(model)
    return f"Index '{name}' is being built (it becomes queryable in about a minute)."
