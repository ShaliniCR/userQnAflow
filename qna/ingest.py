"""PDF ingestion into the Publication Collection.

Two chunking strategies (INGEST_STRATEGY):
  hybrid (default)  Every page is parsed into headings, text, tables, formulas and figures (see page_parser:
                    Gemini vision + the PDF text layer, with a grounding check). Chunks then follow the paper's
                    structure:
                      text     paragraphs of one section, up to CHUNK_MAX_TOKENS, never mixing sections;
                               displayed formulas stay in their paragraph as LaTeX ($$...$$, has_formula)
                      table    one chunk per table: caption + Markdown table (long tables split by rows,
                               header repeated)
                      figure   one chunk per figure: caption + the model's description of the image
                    Reference lists are dropped; running headers, footers and page numbers never reach a chunk.
                    The embedding input is "title / section path / chunk", so a chunk is found by its context too.
  simple            Plain text per page, sentence-based chunks of ~1100 characters with ~180 overlap.

Each chunk document stores: text, embedding (768-d), title, doi, pmid, page, pages, chunk_type, section,
has_formula, parse_method, metadata{authors, journal, year, source_file, status, chunking}.
"""
import json
import logging
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional

from pypdf import PdfReader

from . import db
from .config import config
from .embeddings import embed
from .tokens import estimate_tokens

logger = logging.getLogger(__name__)

CHUNK_CHARS = 1100
OVERLAP_CHARS = 180

_REFERENCES = re.compile(r"^\s*(\d+[.)]?\s*)?(references|bibliography|literature cited|works cited)\b", re.I)
_MD_RULE = re.compile(r"^\s*\|?\s*:?-{2,}")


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


# --- Hybrid chunking ------------------------------------------------------------------------------------

def table_chunks(caption: str, table_md: str, max_tokens: int) -> List[str]:
    """A table as one chunk; a long one split by rows, repeating the caption and header row in each part."""
    whole = f"{caption}\n\n{table_md}".strip()
    if estimate_tokens(whole) <= max_tokens * 2:
        return [whole]
    lines = table_md.splitlines()
    if len(lines) > 2 and _MD_RULE.match(lines[1]):
        header, rows = lines[:2], lines[2:]
    else:
        header, rows = [], lines
    parts: List[List[str]] = []
    cur: List[str] = []
    for row in rows:
        if cur and estimate_tokens("\n".join(header + cur + [row])) > max_tokens * 2:
            parts.append(cur)
            cur = []
        cur.append(row)
    if cur:
        parts.append(cur)
    n = len(parts)
    return [f"{caption} (part {i} of {n})\n\n" + "\n".join(header + p) for i, p in enumerate(parts, start=1)]


def hybrid_chunks(pages: List[dict], max_tokens: Optional[int] = None) -> List[dict]:
    """Turn parsed pages (page_parser) into section-aware text, table and figure chunks."""
    max_tokens = max_tokens or config.CHUNK_MAX_TOKENS
    chunks: List[dict] = []
    stack: List[tuple] = []  # (level, title) of the current section path
    state = {"skip_level": None}  # set while inside a reference list
    buf: List[str] = []
    buf_pages: List[int] = []
    buf_formula = [False]
    method: Dict[int, str] = {}

    def section() -> str:
        return " > ".join(t for _, t in stack)

    def emit(kind: str, text: str, pages_: List[int], formula: bool = False) -> None:
        text = text.strip()
        if len(text) < 20:
            return
        chunks.append({
            "chunk_type": kind, "text": text, "section": section(), "page": pages_[0],
            "pages": sorted(set(pages_)), "has_formula": formula,
            "parse_method": "text_layer" if any(method.get(p) == "text_layer" for p in pages_) else "vision",
        })

    def flush() -> None:
        if buf:
            text = "\n\n".join(buf)
            if estimate_tokens(text) > max_tokens:
                for piece in chunk_text(text, size=max_tokens * 4, overlap=OVERLAP_CHARS):
                    emit("text", piece, buf_pages, buf_formula[0] and "$$" in piece)
            else:
                emit("text", text, buf_pages, buf_formula[0])
        buf.clear()
        buf_pages.clear()
        buf_formula[0] = False

    for page in pages:
        p = page["page"]
        method[p] = page.get("method", "vision")
        for b in page.get("blocks", []):
            kind, content = b.get("type"), (b.get("content") or "").strip()
            if kind == "heading":
                flush()
                level = int(b.get("level") or 1)
                if state["skip_level"] is not None and level <= state["skip_level"]:
                    state["skip_level"] = None
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, content[:120]))
                if _REFERENCES.match(content):
                    state["skip_level"] = level
                continue
            if kind == "references":
                continue
            if kind == "table":
                for piece in table_chunks(b.get("caption", ""), content, max_tokens):
                    emit("table", piece, [p])
                continue
            if kind == "figure":
                desc = f"Figure description (generated by a vision model from the image): {content}" if content else ""
                emit("figure", f"{b.get('caption', '')}\n\n{desc}".strip(), [p])
                continue
            if state["skip_level"] is not None:
                continue
            piece = f"$${content}$$" if kind == "formula" else content
            if buf and estimate_tokens("\n\n".join(buf + [piece])) > max_tokens:
                flush()
            buf.append(piece)
            buf_pages.append(p)
            buf_formula[0] = buf_formula[0] or kind == "formula"
    flush()
    return chunks


def simple_chunks(pdf_path: Path) -> List[dict]:
    out = []
    for page_no, text in enumerate(extract_pages(pdf_path), start=1):
        for chunk in chunk_text(text):
            out.append({"chunk_type": "text", "text": chunk, "section": "", "page": page_no, "pages": [page_no],
                        "has_formula": False, "parse_method": "text_layer"})
    return out


# --- Ingestion ------------------------------------------------------------------------------------------

def embedding_input(doc: dict) -> str:
    """What gets embedded: the chunk in its context (paper title and section path)."""
    head = f"{doc['title']}\n{doc['section']}" if doc.get("section") else doc["title"]
    return f"{head}\n{doc['text']}"


def ingest_pdf(pdf_path: Path, meta: Dict, embed_fn: Callable = embed, strategy: Optional[str] = None,
               parse_fn: Optional[Callable] = None) -> int:
    """Replace any earlier chunks of this publication (matched by DOI) with fresh ones. Returns chunk count."""
    strategy = (strategy or config.INGEST_STRATEGY).lower()
    if strategy == "hybrid":
        from .page_parser import parse_pdf

        pages = (parse_fn or parse_pdf)(pdf_path)
        pieces = hybrid_chunks(pages)
        fallback = [pg["page"] for pg in pages if pg.get("method") == "text_layer"]
        if fallback:
            logger.info("%s: pages using the raw text layer (grounding check): %s", pdf_path.name, fallback)
    else:
        pieces = simple_chunks(pdf_path)
    docs = []
    for c in pieces:
        docs.append({
            "publication_id": meta["doi"],
            "title": meta["title"],
            "doi": meta["doi"],
            "pmid": meta.get("pmid", ""),
            **c,
            "metadata": {
                "authors": meta.get("authors", ""),
                "journal": meta.get("journal", ""),
                "year": meta.get("year"),
                "source_file": pdf_path.name,
                "status": meta.get("status", ""),
                "chunking": strategy,
            },
        })
    if not docs:
        raise ValueError(f"No text could be extracted from {pdf_path.name}")
    vectors = embed_fn([embedding_input(d) for d in docs], "RETRIEVAL_DOCUMENT")
    for d, v in zip(docs, vectors):
        d["embedding"] = v
    db.publications().delete_many({"doi": meta["doi"]})
    db.publications().insert_many(docs)
    logger.info("Ingested %s (%s): %d chunks", pdf_path.name, strategy, len(docs))
    return len(docs)


def ingest_folder(folder: Path, embed_fn: Callable = embed, manifest_name: str = "manifest.json",
                  strategy: Optional[str] = None, only: Optional[List[str]] = None,
                  skipped: Optional[Dict[str, str]] = None) -> Dict[str, int]:
    """Ingest every PDF listed in the folder's manifest.json (title, DOI, PMID and other metadata per file).

    A paper whose pages hit API errors is skipped (its earlier chunks stay) and listed in `skipped`. When the
    vision model's quota or spending cap runs out, ingestion stops and ParseQuotaError is raised; papers done
    so far are kept and the parsed pages are cached, so the next run continues where this one stopped.
    """
    from .page_parser import ParseIncomplete

    manifest = json.loads((folder / manifest_name).read_text(encoding="utf-8"))
    result = {}
    for entry in manifest:
        if only and entry["file"] not in only:
            continue
        try:
            result[entry["file"]] = ingest_pdf(folder / entry["file"], entry, embed_fn, strategy)
        except ParseIncomplete as e:
            logger.warning("Skipped %s (earlier chunks kept): %s", entry["file"], e)
            if skipped is not None:
                skipped[entry["file"]] = str(e)
    return result


def create_vector_index(dimensions: int, index_name: Optional[str] = None) -> str:
    """Create the Atlas Vector Search index on publications.embedding (cosine). Atlas only."""
    from pymongo.operations import SearchIndexModel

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
            {"type": "filter", "path": "chunk_type"},
        ]},
    )
    db.publications().create_search_index(model)
    return f"Index '{name}' is being built (it becomes queryable in about a minute)."
