# ResearchOS: Question Answering Flow

A research chatbot that answers questions from a library of scientific publications stored in MongoDB Atlas,
with citations, conversation memory and user feedback. It implements the **Question Answering Flow** of the
ResearchOS workflow diagram, plus the review notes attached to it (HyDE, a sub-agent, thumbs-down feedback
with a dashboard, memory windows, model routing, skipping irrelevant queries, token optimization, and
context bleeding).

**Stack:** FastAPI · MongoDB Atlas (Vector Search) · Gemini Embedding 2 (768-d) · Voyage AI reranker · Gemini (planner, answers and page parsing; `LLM_PROVIDER=anthropic` switches the planner and answers to Claude) · plain HTML/JS UI

![Answer with citations](screenshots/02_answer_with_citations.png)

## The flow

```
User question ──► New conversation? ──yes──► create conversation ID, save question
                        │no
                        └──► save question, retrieve memory (summary snapshot + recent turns + active topic)
      ▼
Planner sub-agent (fast Gemini model): research / about-the-chat / small talk / off-topic?
      │  off-topic or small talk ──► short reply, no retrieval, no large model ──► save
      ▼  research
Contextualize (standalone question) · detect topic shift · write HyDE passage · rate complexity and scope
      ▼
Gemini Embedding 2 (question + HyDE passage, 768-d)
      ▼
MongoDB $vectorSearch (cosine) ──► top 30 chunks ──► relevance gate ──► Voyage reranker (or heuristic) ──► top 5
      │  (broad list/overview questions: top 8, at most 2 chunks per paper)
      │  nothing above the relevance threshold ──► "not in the library" (no large model) ──► save
      ▼
Answer model (routed by complexity) with effective memory window + publication metadata + top chunks
      ▼
Answer with [n] citations ──► save answer with conversation ID ──► summary snapshot refreshed in background
      ▼
Follow-up question? ── yes ──► same flow with stored memory     no ──► end
```

See [docs/FLOW.md](docs/FLOW.md) for how each box and each review note maps to code.

## Quick start

```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements-dev.txt
copy .env.template .env          # then fill in MONGODB_URI, GEMINI_API_KEY and VOYAGE_API_KEY
```

All model calls go to Gemini by default (`LLM_PROVIDER=gemini`). On the Gemini free tier, set `MODEL_ANSWER` and
`MODEL_ANSWER_COMPLEX` to `gemini-3.5-flash-lite`: `gemini-3.8-flash` is limited to about 20 requests a day there.

Put the publications in [sample_pdfs/](sample_pdfs/) (the PDFs themselves are not in git, only their
`manifest.json`; download them from PubMed/PMC by PMID), build their metadata, ingest them and create the Atlas
vector index:

```bash
python scripts/build_manifest.py               # PDFs named <PMID>.pdf -> manifest.json from PubMed
python scripts/ingest_pdfs.py --create-index   # hybrid chunking (see below); ~1-2 s per page
python app.py                                  # http://127.0.0.1:8000
```

`build_manifest.py` looks up title, authors, journal, year and DOI for each PMID with PubMed's E-utilities
(only the PMIDs are sent). For PDFs not named by PMID, write `manifest.json` yourself: a list of
`{file, title, doi, pmid, authors, journal, year}`. The tests use their own three small draft PDFs in
[tests/fixtures/pdfs/](tests/fixtures/pdfs/).

### Hybrid chunking

Publications mix running text, tables, figures and formulas, so ingestion parses each page into those parts
before chunking ([qna/page_parser.py](qna/page_parser.py), [qna/ingest.py](qna/ingest.py)):

1. **Parse.** Each page is rendered (pypdfium2) and sent to a Gemini vision model (`PARSE_MODEL`, default
   `gemini-3.8-flash`) together with the page's own text layer. It returns typed blocks: headings with levels,
   body text, tables as Markdown, displayed formulas as LaTeX, and figures (exact caption plus a 2-5 sentence
   description of what the image shows). Running headers, footers, page numbers and margin notices are left out.
2. **Grounding check.** The model must copy text, not write it: every number in its text and table blocks has
   to appear in the PDF text layer (≥97%), and almost all words too (≥95%). A page that fails keeps only its
   figure blocks and uses the raw text layer for the rest. Figure descriptions can't be checked this way, so they
   are labelled as model-written in the chunk and in the answer prompt.
3. **Chunk.** Text chunks follow the section structure (never mixing two sections, up to `CHUNK_MAX_TOKENS`,
   default 450, sentence-aligned with overlap when a section is longer); each table and each figure is its own
   chunk (long tables are split by rows with the header repeated); formulas stay in their paragraph as `$$LaTeX$$`.
   Reference lists are dropped.
4. **Embed.** Each chunk is embedded together with the paper title and its section path
   (e.g. `Methods > Trial design`), and stored with `chunk_type`, `section`, `page`/`pages` and `has_formula`.

Parsed pages are cached in `.parse_cache/`, so re-running ingestion only re-chunks and re-embeds.
`python scripts/ingest_pdfs.py --strategy simple` (or `INGEST_STRATEGY=simple`) uses plain page text instead,
with no vision-model calls.

## Tests

```bash
pytest                 # 118 tests, offline: in-memory MongoDB, fake embeddings, scripted model
pytest -m "not e2e"    # skip the browser test
```

The suite covers every branch of the flow (new conversation, follow-up, topic shift, off-topic and small talk
skips, chat-about-chat, no evidence, model failure, routing), memory windows and summary snapshots, ingestion
schema, HyDE fusion, Atlas `$vectorSearch` stage and fallback, Voyage reranking and its fallback, heuristic reranking and MMR, citation handling, the API,
feedback and the dashboard. `tests/test_e2e_ui.py` drives the real UI in Chrome with Playwright.

## Screenshots

Captured from an earlier live run (Claude answers, Gemini Embedding 2, MongoDB Atlas Vector Search) on the three draft PDFs with
`python scripts/capture_screenshots.py`:

| | |
|---|---|
| [01_start.png](screenshots/01_start.png) | Empty chat with suggested questions |
| [02_answer_with_citations.png](screenshots/02_answer_with_citations.png) | Answer with [n] citations and source cards (title, DOI, page, similarity) |
| [04_follow_up_with_memory.png](screenshots/04_follow_up_with_memory.png) | Follow-up "What happens when people stop taking them?" resolved from memory |
| [05_topic_shift.png](screenshots/05_topic_shift.png) | New topic: earlier turns left out of the prompt (context-bleeding guard) |
| [06_off_topic_skipped.png](screenshots/06_off_topic_skipped.png) | Off-topic question answered by the planner only (no retrieval, no answer model) |
| [07_thumbs_down_feedback.png](screenshots/07_thumbs_down_feedback.png) | Thumbs-down form with reasons and comment |
| [08_feedback_dashboard.png](screenshots/08_feedback_dashboard.png) | Feedback dashboard (ratings, reasons, model routing incl. reranker calls, tokens) |

[screenshots/offline-test-mode/](screenshots/offline-test-mode/) holds the shots taken by the browser test, where
answers come from the scripted test model, not a real model.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/chat` | `{question, conversation_id?}` → answer, sources, trace, conversation ID |
| GET | `/api/conversations` | recent conversations |
| GET | `/api/conversations/{id}` | messages, memory (summary, active context), token stats |
| DELETE | `/api/conversations/{id}` | delete a conversation and its feedback |
| POST | `/api/feedback` | `{conversation_id, message_id, rating: up/down, reasons[], comment}` |
| GET | `/api/feedback/reasons` | thumbs-down reason list |
| GET | `/api/dashboard` | satisfaction, thumbs-down reasons, query types, model routing, tokens, recent negatives |
| GET | `/api/health` | MongoDB, vector search mode, chunk count, models |

## MongoDB collections

* `publications`: one document per chunk, written by the ingestion flow:
  `text, embedding[768], title, doi, pmid, page, pages, chunk_type (text|table|figure), section, has_formula,
  parse_method, metadata{authors, journal, year, source_file, chunking}`.
  Atlas Vector Search index `publication_vector_index` on `embedding` (cosine). Without it (local MongoDB),
  cosine similarity runs in the app.
* `conversations`: one document per conversation: `messages[]` (chat history, with per-answer sources, models,
  token usage and trace), `summary` (long-term snapshot), `summarized_upto`, `active_context{topic, publications}`, `stats`.
* `feedback`: one document per rated answer (a second click updates it), with the question, answer, reasons and comment.

## Configuration

All settings are environment variables; see [.env.template](.env.template) and [qna/config.py](qna/config.py).
The ones you are most likely to tune: `MIN_SIMILARITY` (relevance threshold, default 0.65; with
gemini-embedding-2 the sample library's relevant chunks scored 0.74–0.86 and unrelated questions 0.51–0.59,
so re-check it on your corpus), `MEMORY_WINDOW_TURNS` (4), `MEMORY_TOKEN_BUDGET` (1200), `MODEL_*` (routing), `HYDE_ENABLED`.

**Retrieval.** Vector search returns `RETRIEVE_K` chunks (30). The reranker keeps `RERANK_K` (5), or
`RERANK_K_BROAD` (8) when the planner rates the question broad (a list or overview, e.g. "what are the targets
in PAH?"); for broad questions at most `MAX_CHUNKS_PER_PAPER` (2) come from one paper, so a single review whose
abstract matches the wording cannot fill every slot. Free slots are back-filled in rank order, so an answer never
gets fewer chunks. Focused questions keep pure relevance order.

**Reranker.** Set `VOYAGE_API_KEY` (from dashboard.voyageai.com) to rerank the candidates with Voyage
(`VOYAGE_RERANK_MODEL`, default `rerank-2.5`). Without a key, or if a Voyage call fails, the built-in heuristic
(similarity + keyword overlap + MMR) is used and the trace says so. `RERANKER=heuristic` forces the heuristic.
Either way, chunks below `MIN_SIMILARITY` are dropped first, so out-of-library questions cost no rerank call.

With `LLM_PROVIDER=anthropic`, answer calls to Sonnet 5.5 and Opus 5.5 enable Anthropic's server-side refusal
fallback (`fallbacks: "default"`); set `REFUSAL_FALLBACKS=false` to turn it off.

## Not in scope

The Document Ingestion Flow service (S3 upload and the team's own parsing) and the LangSmith observability and
evaluation dashboards are separate parts of the diagram. `qna/ingest.py` ingests local PDFs so this flow can
run end to end. There is no authentication or rate limiting; put the API behind your gateway before exposing it.
