"""Hybrid page parsing: each PDF page -> structured blocks (headings, text, tables, formulas, figures).

Every page is rendered to an image (pypdfium2) and sent to a Gemini vision model together with the page's own
text layer. The model returns the page as a list of typed blocks:
  heading   section title with its level
  text      body text in reading order (paragraphs, list items)
  table     the table as Markdown, with its caption
  formula   a displayed equation as LaTeX
  figure    the caption plus a short description of what the image shows
  references  bibliography entries (dropped later)
Running headers/footers, page numbers and journal boilerplate are left out.

Grounding check. A vision model can misread or invent text, so every page is checked against the PDF's own
text layer: each number in the heading/text/table/formula blocks must occur in the text layer, and almost all
of their words must too. A page that fails keeps only its figure blocks from the model and uses the raw text
layer for everything else (parse_method "text_layer"). Figure descriptions cannot be checked this way; they
are stored as figure chunks and labelled as model-written wherever they are shown.

Parsed pages are cached as JSON (PARSE_CACHE_DIR), so re-chunking never re-calls the model.
"""
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .config import config

logger = logging.getLogger(__name__)

# pdfium is not thread-safe: every pypdfium2 call goes through this lock (rendering is fast; the model
# calls are what run in parallel).
_PDFIUM = threading.Lock()

BLOCK_TYPES = ("heading", "text", "table", "formula", "figure", "references")

PAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "blocks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": list(BLOCK_TYPES)},
                    "level": {"type": "integer"},
                    "content": {"type": "string"},
                    "caption": {"type": "string"},
                },
                "required": ["type", "content"],
            },
        }
    },
    "required": ["blocks"],
}

PARSE_PROMPT = """You convert one page of a scientific publication into structured blocks, in reading order.
You get the page image and the page's TEXT LAYER (the exact characters stored in the PDF).

Rules:
- heading: a section or subsection title. "level": 1 for main sections (Introduction, Methods, Results, \
Discussion, References...), 2 for subsections, 3 below that. Copy the words exactly.
- text: body text, one block per paragraph or list. Copy wording, numbers and symbols EXACTLY from the text layer; \
only join words broken by line ends or hyphenation. Never paraphrase, summarise, correct or add anything.
- table: the whole table as a GitHub Markdown table in "content" (header row first, every row and cell, values \
copied exactly from the text layer, footnotes below the table as plain lines). Put the table title in "caption".
- formula: a displayed equation, as LaTeX in "content" (no $ signs). Inline math stays inside its text block.
- figure: only real figures (charts, plots, diagrams, images, flow charts). Put the figure caption, copied \
exactly, in "caption". In "content", describe in 2-5 factual sentences what the figure shows: type of chart, \
axes, groups, labels, visible values and trends. Describe only what is visible; no interpretation, no claims \
from outside the figure. Ignore logos, icons, badges, recommendation-class symbols and decorative images.
- references: bibliography / reference-list entries (one block for all of them on this page).
- Leave out running headers and footers, page numbers, journal names/DOIs/licence lines in the margins, and \
download or copyright notices.
- If the page has no content worth keeping, return an empty "blocks" list."""

_NUM = re.compile(r"\d+(?:[.,·]\d+)*")
_WORD = re.compile(r"[A-Za-z]{3,}")


def _norm(s: str) -> str:
    return s.replace("·", ".").replace("−", "-").replace(" ", " ")


def numbers(s: str) -> List[str]:
    """Numbers as written (decimal comma and middle dot normalised to a point)."""
    return [n.replace(",", ".") if re.fullmatch(r"\d+,\d{1,2}", n) else n for n in _NUM.findall(_norm(s))]


def grounding(blocks: List[dict], text_layer: str) -> Dict[str, float]:
    """How much of the model's checkable output (everything but figures) is backed by the PDF text layer."""
    layer = _norm(text_layer)
    layer_nums = set(numbers(layer)) | set(re.findall(r"\d+", layer))
    layer_words = {w.lower() for w in _WORD.findall(layer)}
    out_nums: List[str] = []
    out_words: List[str] = []
    for b in blocks:
        if b.get("type") in ("figure", "references"):
            continue
        txt = f"{b.get('caption', '')} {b.get('content', '')}"
        if b.get("type") == "formula":  # LaTeX commands are not page text; keep only its numbers
            out_nums += numbers(txt)
            continue
        out_nums += numbers(txt)
        out_words += [w.lower() for w in _WORD.findall(txt)]
    num_ok = sum(1 for n in out_nums if n in layer_nums or n.replace(",", "") in layer_nums)
    word_ok = sum(1 for w in out_words if w in layer_words)
    return {
        "numbers": len(out_nums),
        "numbers_found": num_ok / len(out_nums) if out_nums else 1.0,
        "words": len(out_words),
        "words_found": word_ok / len(out_words) if out_words else 1.0,
    }


def passes(g: Dict[str, float]) -> bool:
    return g["numbers_found"] >= config.PARSE_MIN_NUMBER_MATCH and g["words_found"] >= config.PARSE_MIN_WORD_MATCH


def fallback_blocks(model_blocks: List[dict], text_layer: str) -> List[dict]:
    """Raw text layer for the page, keeping only the model's figure blocks."""
    blocks = [b for b in model_blocks if b.get("type") == "figure"]
    text = " ".join(text_layer.split())
    return ([{"type": "text", "content": text}] if text else []) + blocks


def _clean_blocks(raw) -> List[dict]:
    out = []
    for b in (raw or {}).get("blocks", []) if isinstance(raw, dict) else []:
        t = b.get("type")
        content = (b.get("content") or "").strip()
        if t not in BLOCK_TYPES or not (content or b.get("caption")):
            continue
        block = {"type": t, "content": content}
        if b.get("caption"):
            block["caption"] = b["caption"].strip()
        if t == "heading":
            block["level"] = min(max(int(b.get("level") or 1), 1), 4)
        out.append(block)
    return out


# --- PDF access -------------------------------------------------------------------------------------------

def page_count(pdf_path: Path) -> int:
    import pypdfium2 as pdfium

    with _PDFIUM:
        pdf = pdfium.PdfDocument(str(pdf_path))
        try:
            return len(pdf)
        finally:
            pdf.close()


def render_page(pdf_path: Path, index: int, scale: Optional[float] = None) -> Dict[str, object]:
    """PNG bytes and text layer of one page (0-based index)."""
    import io

    import pypdfium2 as pdfium

    with _PDFIUM:
        pdf = pdfium.PdfDocument(str(pdf_path))
        try:
            page = pdf[index]
            text = page.get_textpage().get_text_bounded() or ""
            w, h = page.get_size()
            s = scale or min(2.0, 1400 / max(w, h))  # ~1400 px on the long side
            img = page.render(scale=s).to_pil()
        finally:
            pdf.close()
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return {"png": buf.getvalue(), "text": text}


# --- Model call -------------------------------------------------------------------------------------------

_client = None


def _gemini():
    global _client
    if _client is None:
        from google import genai

        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set (needed for hybrid parsing).")
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def gemini_parse(png: bytes, text_layer: str) -> List[dict]:
    """Ask the vision model for the page's blocks. Retries transient errors."""
    from google.genai import types

    prompt = f"{PARSE_PROMPT}\n\n<text_layer>\n{text_layer}\n</text_layer>"
    cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=PAGE_SCHEMA,
        temperature=0,
        max_output_tokens=16000,
        # Transcription needs care, not long reasoning: low thinking is ~2x faster with the same grounding.
        thinking_config=types.ThinkingConfig(thinking_level=config.PARSE_THINKING) if config.PARSE_THINKING else None,
    )
    last = None
    for attempt in range(4):
        try:
            res = _gemini().models.generate_content(
                model=config.PARSE_MODEL,
                contents=[types.Part.from_bytes(data=png, mime_type="image/png"), prompt],
                config=cfg,
            )
            return _clean_blocks(json.loads(res.text or "{}"))
        except json.JSONDecodeError as e:  # truncated or malformed output: retrying rarely helps
            raise RuntimeError(f"model returned invalid JSON: {e}") from e
        except Exception as e:  # 429 / 5xx / network
            if _is_quota(e):
                raise ParseQuotaError(f"vision model quota or spending cap reached: {str(e)[:300]}") from e
            last = e
            time.sleep(2 ** attempt * 3)
    raise RuntimeError(f"page parsing failed after retries: {last}")


class ParseQuotaError(RuntimeError):
    """The model's quota or spending cap is exhausted: stop parsing instead of degrading every page."""


class ParseIncomplete(RuntimeError):
    """Some pages could not be parsed (API errors). They stay uncached and are retried on the next run."""


def _is_quota(e: Exception) -> bool:
    s = str(e).lower()
    return "spending cap" in s or "spend cap" in s or ("resource_exhausted" in s and "quota" in s and "per day" in s)


def parse_page(pdf_path: Path, index: int, model_fn: Callable = gemini_parse) -> dict:
    page = render_page(pdf_path, index)
    text = page["text"]
    try:
        blocks = model_fn(page["png"], text)
        error = ""
    except ParseQuotaError:
        raise
    except Exception as e:
        logger.warning("%s p.%d: %s", pdf_path.name, index + 1, e)
        blocks, error = [], str(e)[:200]
    g = grounding(blocks, text)
    if error or (text.strip() and not passes(g)):
        return {"page": index + 1, "method": "text_layer", "grounding": g, "error": error,
                "blocks": fallback_blocks(blocks, text)}
    return {"page": index + 1, "method": "vision", "grounding": g, "blocks": blocks}


def parse_pdf(pdf_path: Path, model_fn: Callable = gemini_parse, cache_dir: Optional[Path] = None,
              workers: Optional[int] = None) -> List[dict]:
    """All pages of a PDF, parsed in parallel and cached as JSON (keyed by file name, size and model).

    Pages that hit an API error are kept out of the result's "done" state: they are saved with their error,
    re-parsed on the next run, and make this call raise ParseIncomplete so the paper is not ingested with
    degraded pages. Pages already parsed are saved even when parsing stops early (quota), so paid work is kept.
    """
    cache_dir = Path(cache_dir or config.PARSE_CACHE_DIR)
    cache = cache_dir / f"{pdf_path.stem}.{pdf_path.stat().st_size}.{config.PARSE_MODEL}.json"
    n = page_count(pdf_path)
    pages: List[Optional[dict]] = [None] * n
    if cache.exists():
        for p in json.loads(cache.read_text(encoding="utf-8")):
            if p and not p.get("error") and 1 <= p["page"] <= n:
                pages[p["page"] - 1] = p
    todo = [i for i in range(n) if pages[i] is None]

    def save() -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([p for p in pages if p], ensure_ascii=False), encoding="utf-8")

    if todo:
        quota: Optional[ParseQuotaError] = None
        with ThreadPoolExecutor(max_workers=workers or config.PARSE_WORKERS) as pool:
            futures = {pool.submit(parse_page, pdf_path, i, model_fn): i for i in todo}
            for fut, i in futures.items():
                try:
                    pages[i] = fut.result()
                except ParseQuotaError as e:
                    quota = quota or e
                    for f in futures:
                        f.cancel()
        save()
        if quota:
            raise quota
    failed = [p["page"] for p in pages if p and p.get("error")]
    if failed:
        raise ParseIncomplete(f"{pdf_path.name}: pages {failed} hit API errors; run ingestion again to retry them")
    return pages  # type: ignore[return-value]
