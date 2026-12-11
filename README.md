# ResearchOS: Question Answering Flow

A research chatbot that answers questions from a library of scientific publications stored in MongoDB Atlas,
with citations, conversation memory and user feedback. It implements the **Question Answering Flow** of the
ResearchOS workflow diagram, plus the review notes attached to it (HyDE, a sub-agent, thumbs-down feedback
with a dashboard, memory windows, model routing, skipping irrelevant queries, token optimization, and
context bleeding).

**Stack:** FastAPI · MongoDB Atlas (Vector Search) · Gemini Embedding 2 (768-d) · Voyage AI reranker · Claude (Haiku 5.5 / Sonnet 5.5 / Opus 5.5) · plain HTML/JS UI

![Answer with citations](screenshots/02_answer_with_citations.png)

## The flow

```
User question ──► New conversation? ──yes──► create conversation ID, save question
                        │no
                        └──► save question, retrieve memory (summary snapshot + recent turns + active topic)
      ▼
Planner sub-agent (Haiku): research / about-the-chat / small talk / off-topic?
      │  off-topic or small talk ──► short reply, no retrieval, no large model ──► save
      ▼  research
Contextualize (standalone question) · detect topic shift · write HyDE passage · rate complexity
      ▼
Gemini Embedding 2 (question + HyDE passage, 768-d)
      ▼
MongoDB $vectorSearch (cosine) ──► top 10 chunks ──► relevance gate ──► Voyage reranker (or heuristic) ──► top 5
      │  nothing above the relevance threshold ──► "not in the library" (no large model) ──► save
      ▼
Claude (Sonnet for simple, Opus for complex) with effective memory window + publication metadata + top 5 chunks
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
copy .env.template .env          # then fill in MONGODB_URI, GEMINI_API_KEY and Claude credentials
```

Claude credentials: run `ant auth login` (browser sign-in, nothing to paste), or set `ANTHROPIC_API_KEY` in `.env`.

Load the three draft PDFs into the Publication Collection and create the Atlas vector index:

```bash
python scripts/ingest_pdfs.py --create-index
python app.py                    # http://127.0.0.1:8000
```

The sample library in [sample_pdfs/](sample_pdfs/) has three **draft** review manuscripts written for this
demo (GLP-1 agonists and obesity, the gut microbiome and immunotherapy, sleep and memory). They are not peer
reviewed and use the reserved test DOI prefix `10.5555`. To regenerate them: `python scripts/make_draft_pdfs.py`.
To use your own PDFs, put them in a folder with a `manifest.json` (title, DOI, PMID, authors, journal, year per
file) and run `python scripts/ingest_pdfs.py path/to/folder`.

## Tests

```bash
pytest                 # 89 tests, offline: in-memory MongoDB, fake embeddings, scripted Claude
pytest -m "not e2e"    # skip the browser test
```

The suite covers every branch of the flow (new conversation, follow-up, topic shift, off-topic and small talk
skips, chat-about-chat, no evidence, model failure, routing), memory windows and summary snapshots, ingestion
schema, HyDE fusion, Atlas `$vectorSearch` stage and fallback, Voyage reranking and its fallback, heuristic reranking and MMR, citation handling, the API,
feedback and the dashboard. `tests/test_e2e_ui.py` drives the real UI in Chrome with Playwright.

## Screenshots

Captured from a live run (Claude, Gemini Embedding 2, MongoDB Atlas Vector Search) on the three draft PDFs with
`python scripts/capture_screenshots.py`:

| | |
|---|---|
| [01_start.png](screenshots/01_start.png) | Empty chat with suggested questions |
| [02_answer_with_citations.png](screenshots/02_answer_with_citations.png) | Answer with [n] citations, "Voyage rerank" badge and source cards (title, DOI, page, similarity, rerank score) |
| [03_pipeline_trace.png](screenshots/03_pipeline_trace.png) | "How this answer was built": planner, HyDE passage, top 10, Voyage rerank-2.5 top 5, model, tokens |
| [04_follow_up_with_memory.png](screenshots/04_follow_up_with_memory.png) | Follow-up "What happens when people stop taking them?" resolved from memory |
| [05_topic_shift.png](screenshots/05_topic_shift.png), [05b](screenshots/05b_topic_shift_trace.png) | New topic: earlier turns left out of the prompt (context-bleeding guard) |
| [06_off_topic_skipped.png](screenshots/06_off_topic_skipped.png) | Off-topic question answered by the planner only (no retrieval, no answer model) |
| [07_thumbs_down_feedback.png](screenshots/07_thumbs_down_feedback.png) | Thumbs-down form with reasons and comment |
| [08_feedback_dashboard.png](screenshots/08_feedback_dashboard.png) | Feedback dashboard (ratings, reasons, model routing incl. reranker calls, tokens) |

[screenshots/offline-test-mode/](screenshots/offline-test-mode/) holds the shots taken by the browser test, where
answers come from the scripted test model, not Claude.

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
  `text, embedding[768], title, doi, pmid, page, metadata{authors, journal, year, source_file}`.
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

**Reranker.** Set `VOYAGE_API_KEY` (from dashboard.voyageai.com) to rerank the top 10 with Voyage
(`VOYAGE_RERANK_MODEL`, default `rerank-2.5`). Without a key, or if a Voyage call fails, the built-in heuristic
(similarity + keyword overlap + MMR) is used and the trace says so. `RERANKER=heuristic` forces the heuristic.
Either way, chunks below `MIN_SIMILARITY` are dropped first, so out-of-library questions cost no rerank call.

Answer calls to Sonnet 5.5 and Opus 5.5 enable Anthropic's server-side refusal fallback
(`fallbacks: "default"`); set `REFUSAL_FALLBACKS=false` to turn it off.

## Not in scope

The Document Ingestion Flow (S3 upload, PyMuPDF, LangChain chunking) and the LangSmith observability and
evaluation dashboards are separate parts of the diagram. `qna/ingest.py` is a minimal ingester so this flow can
run end to end. There is no authentication or rate limiting; put the API behind your gateway before exposing it.
