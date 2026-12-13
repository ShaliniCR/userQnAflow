# Workflow diagram → code

## Question Answering Flow boxes

| Diagram box | Where | Notes |
|---|---|---|
| Scientist enters research question in chatbot | [frontend/](../frontend/), `POST /api/chat` | Input validated (1–2000 chars, not blank) |
| Is it a new conversation? | [pipeline.py](../qna/pipeline.py) `answer_question` | No `conversation_id` → new; unknown/malformed ID → 404 |
| Create New Conversation ID | `memory.new_conversation_id` | uuid4 hex |
| Save new Question and Conversation ID in Conversation Collection | `memory.create_conversation` | Saved **before** answering, so the question survives a failure |
| Retrieve Conversation Memory | `memory.load_memory` | Reads only the last window of messages (`$slice`), plus summary and active context |
| Contextualize Current Question Using Conversation Memory | [planner.py](../qna/planner.py) | `standalone_question` resolves "they", "it" and similar from memory |
| Context Bleeding? | planner `topic_shift` + `memory.build_memory_context` | On a topic shift, earlier turns are left out of the prompt and the active context resets |
| Gemini Embedding 2 converts the question into a 768-dimensional vector | [retrieval.py](../qna/retrieval.py) `query_vector` | Only the user's standalone question is embedded |
| MongoDB Vector Search (Cosine Similarity) | `retrieval.vector_search` | Atlas `$vectorSearch` (numCandidates 150, limit 10); in-app cosine fallback |
| Retrieve Top 10 Chunks | `RETRIEVE_K=10` | |
| Rerank and Select Top 5 | `retrieval.select_top`, [reranker.py](../qna/reranker.py) | `MIN_SIMILARITY` gate, then Voyage reranker (`rerank-2.5`) when `VOYAGE_API_KEY` is set; heuristic fallback (0.75 × cosine + 0.25 × keyword overlap, MMR) without a key or if Voyage fails |
| Send relevant conversation context and publication metadata along with the top 5 chunks to Claude API | [answer.py](../qna/answer.py) | Title, journal, year, DOI, PMID, page per source |
| Generate Scientific Answer | `answer.generate_answer` | Cited `[n]`; invalid citation numbers removed |
| Display Answer in Chatbot along with source citation | frontend | Citation chips scroll to the source card; DOI and PubMed links |
| Save Question, Answer and Conversation ID in Conversation Collection | `memory.append_assistant_message` | Also stores sources, models, token usage, latency and trace |
| Follow-up Question? → Retrieve Conversation Memory / End | frontend keeps the conversation open | "New conversation" ends it |

## Review notes on the diagram

| Note | Implementation |
|---|---|
| 1. Think about HyDE RAG | Tried and removed. HyDE has the model write a hypothetical answer and searches with it; that passage contained invented figures that were not in the library, and it was visible in the UI. Search now uses only the user's standalone question, with the Voyage reranker for precision. |
| 2. Another sub-agent in between | The **planner sub-agent** (Haiku 5.5, structured JSON output) sits between the question and retrieval: relevance gate, contextualization, topic-shift detection, complexity rating, all in one cheap call. |
| 3. Feedback approach (thumbs down → collect feedback) | 👍/👎 on every answer. 👎 opens a form with reasons (incorrect, not relevant, missing citations, incomplete, too long, ignored earlier conversation, other) and a comment. Stored in `feedback` with the question and answer snapshot; one record per answer. |
| 4. Show that feedback in the dashboard | **Feedback dashboard** view: satisfaction rate, thumbs-down reasons, recent thumbs-down with question/answer/comment and a link to open the conversation, plus query types, model routing and tokens. |
| Context window vs effective window memory | The model's context window is large; the **effective window** sent per question is capped at `MEMORY_TOKEN_BUDGET` (1200 tokens): summary + newest turns that fit. Cost per turn stays flat as a conversation grows. |
| Short-term vs long-term persistence | Short-term: last `MEMORY_WINDOW_TURNS` (4) Q&A pairs word for word. Long-term: everything else folded into the summary snapshot; the full history stays in MongoDB for the UI and audits. |
| User conversation summary snapshot | `memory.refresh_summary` (Haiku) runs as a background task after each response, merging turns that left the window into `summary`. It is shown in the UI's memory panel. |
| Model routing | Haiku 5.5 → planner, summaries, chat-about-chat. Sonnet 5.5 → simple research answers. Opus 5.5 → questions the planner marks complex. All configurable. |
| Skip irrelevant query by user | Rules catch greetings and empty input with **no** model call; the planner flags small talk and off-topic requests, which get a short reply with **no** retrieval or answer model. Questions whose best chunk is below `MIN_SIMILARITY` get "not in the library" without calling the answer model. |
| Token optimization for both input & output | Input: one planner call does five jobs; capped memory window; planner sees only the last two turns, trimmed; each source trimmed to a share of `SOURCE_TOKEN_BUDGET`; citation marks stripped from remembered answers; cached system prompts; skips above. Output: word targets per complexity tier, low effort for simple questions, structured planner output, no reference list in answers (the UI shows sources). Usage per call is recorded and shown on the dashboard. |
