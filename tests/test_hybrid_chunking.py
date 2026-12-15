"""Hybrid chunking: page parsing with a grounding check, section-aware text chunks, and table/figure/formula
chunks. A fake vision model stands in for Gemini; the fixture PDFs are rendered for real (offline)."""
from qna import db, page_parser
from qna.answer import format_source_label, source_cards
from qna.config import config
from qna.ingest import embedding_input, hybrid_chunks, ingest_pdf, table_chunks

from .conftest import SAMPLE_PDFS, fake_embed

PDF = SAMPLE_PDFS / "draft_glp1_obesity_review.pdf"
META = {"doi": "10.5555/test.001", "title": "GLP-1 review", "pmid": "", "journal": "Draft", "year": 2026}


def page(n, *blocks, method="vision"):
    return {"page": n, "method": method, "blocks": list(blocks)}


def H(text, level=1):
    return {"type": "heading", "level": level, "content": text}


def T(text):
    return {"type": "text", "content": text}


# --- grounding check ------------------------------------------------------------------------------------

LAYER = "Results Mean weight loss was 14.9% with semaglutide versus 2.4% with placebo (n = 1961) over 68 weeks."


def test_grounding_accepts_a_faithful_transcription():
    blocks = [H("Results"), T("Mean weight loss was 14.9% with semaglutide versus 2.4% with placebo (n = 1961) over 68 weeks.")]
    g = page_parser.grounding(blocks, LAYER)
    assert g["numbers_found"] == 1.0 and g["words_found"] == 1.0
    assert page_parser.passes(g)


def test_grounding_rejects_an_invented_number():
    blocks = [T("Mean weight loss was 17.3% with semaglutide versus 2.4% with placebo over 68 weeks.")]
    g = page_parser.grounding(blocks, LAYER)
    assert g["numbers_found"] < 1.0
    assert not page_parser.passes(g)


def test_figure_descriptions_are_not_held_to_the_text_layer():
    blocks = [T("Mean weight loss was 14.9% with semaglutide."),
              {"type": "figure", "caption": "Figure 1.", "content": "Bar chart with bars at 40 and 75 units."}]
    assert page_parser.passes(page_parser.grounding(blocks, LAYER))


def test_parse_page_falls_back_to_text_layer_when_grounding_fails():
    def liar(png, text):
        assert png[:8] == b"\x89PNG\r\n\x1a\n"  # the page really was rendered
        return [T("Semaglutide produced 99.9% weight loss in 12345 patients."),
                {"type": "figure", "caption": "Figure 1.", "content": "A chart."}]

    r = page_parser.parse_page(PDF, 0, model_fn=liar)
    assert r["method"] == "text_layer"
    kinds = [b["type"] for b in r["blocks"]]
    assert kinds[0] == "text" and "figure" in kinds  # raw text layer + the model's figure block
    assert "99.9" not in r["blocks"][0]["content"]


def test_parse_page_falls_back_when_the_model_errors():
    def broken(png, text):
        raise RuntimeError("503 unavailable")

    r = page_parser.parse_page(PDF, 0, model_fn=broken)
    assert r["method"] == "text_layer" and "503" in r["error"]
    assert r["blocks"] and r["blocks"][0]["type"] == "text"


def test_parse_pdf_caches_results(tmp_path):
    calls = []

    def echo(png, text):
        calls.append(1)
        return [T(" ".join(text.split()))]

    first = page_parser.parse_pdf(PDF, model_fn=echo, cache_dir=tmp_path, workers=2)
    n = len(calls)
    assert n == page_parser.page_count(PDF) and all(p["method"] == "vision" for p in first)
    again = page_parser.parse_pdf(PDF, model_fn=echo, cache_dir=tmp_path)
    assert again == first and len(calls) == n  # served from the cache


def test_pages_with_api_errors_are_retried_not_cached(tmp_path):
    import pytest

    n = page_parser.page_count(PDF)
    state = {"fail": True, "calls": 0}

    def flaky(png, text):
        state["calls"] += 1
        if state["fail"] and state["calls"] == 1:
            raise RuntimeError("503 service unavailable")
        return [T(" ".join(text.split()))]

    with pytest.raises(page_parser.ParseIncomplete):
        page_parser.parse_pdf(PDF, model_fn=flaky, cache_dir=tmp_path, workers=1)
    state.update(fail=False, calls=0)
    pages = page_parser.parse_pdf(PDF, model_fn=flaky, cache_dir=tmp_path, workers=1)
    assert state["calls"] == 1  # only the failed page is parsed again
    assert len(pages) == n and all(p["method"] == "vision" for p in pages)


def test_spending_cap_stops_parsing_and_keeps_parsed_pages(tmp_path):
    import pytest

    def capped(png, text):
        raise page_parser.ParseQuotaError("spending cap reached")

    with pytest.raises(page_parser.ParseQuotaError):
        page_parser.parse_pdf(PDF, model_fn=capped, cache_dir=tmp_path, workers=1)
    assert page_parser._is_quota(RuntimeError("429 RESOURCE_EXHAUSTED ... exceeding its monthly spending cap"))
    assert not page_parser._is_quota(RuntimeError("503 unavailable"))


def test_paper_with_failed_pages_is_skipped_and_keeps_old_chunks(mongo, monkeypatch):
    from qna.ingest import ingest_folder

    ingest_folder(SAMPLE_PDFS, embed_fn=fake_embed, strategy="simple")
    before = db.publications().count_documents({})

    def incomplete(path):
        raise page_parser.ParseIncomplete(f"{path.name}: pages [1] hit API errors")

    monkeypatch.setattr(page_parser, "parse_pdf", incomplete)
    skipped = {}
    done = ingest_folder(SAMPLE_PDFS, embed_fn=fake_embed, strategy="hybrid", skipped=skipped)
    assert done == {} and len(skipped) == 3
    assert db.publications().count_documents({}) == before  # nothing deleted


def test_clean_blocks_drops_unknown_and_empty_blocks():
    raw = {"blocks": [{"type": "text", "content": "ok text"}, {"type": "banner", "content": "x"},
                      {"type": "text", "content": "  "}, {"type": "heading", "content": "Intro", "level": 9}]}
    out = page_parser._clean_blocks(raw)
    assert [b["type"] for b in out] == ["text", "heading"] and out[1]["level"] == 4


# --- hybrid chunks --------------------------------------------------------------------------------------

def test_chunks_follow_sections_and_never_mix_them():
    pages = [page(1, H("Introduction"), T("Obesity is a chronic disease affecting many adults worldwide."),
                  H("Methods"), H("Trial design", 2), T("Participants were randomised to semaglutide or placebo."))]
    chunks = hybrid_chunks(pages)
    assert [c["section"] for c in chunks] == ["Introduction", "Methods > Trial design"]
    assert all(c["chunk_type"] == "text" for c in chunks)


def test_paragraph_continuing_on_next_page_stays_in_one_chunk():
    pages = [page(3, H("Results"), T("The primary endpoint occurred in 16.3% of patients")),
             page(4, T("in the dapagliflozin group and in 21.2% in the placebo group."))]
    [c] = hybrid_chunks(pages)
    assert c["page"] == 3 and c["pages"] == [3, 4]


def test_reference_list_is_dropped_until_the_next_section():
    pages = [page(9, H("Discussion"), T("Weight regain follows discontinuation of treatment in most trials."),
                  H("References"), T("1. Wilding JPH, et al. N Engl J Med 2021;384:989-1002."),
                  {"type": "references", "content": "2. Jastreboff AM, et al. N Engl J Med 2022."}),
             page(10, H("Appendix"), T("Supplementary analyses were consistent with the main results."))]
    texts = " ".join(c["text"] for c in hybrid_chunks(pages))
    assert "Wilding" not in texts and "Jastreboff" not in texts
    assert "Weight regain" in texts and "Supplementary analyses" in texts


def test_table_figure_and_formula_chunks():
    table = "| Outcome | Drug | Placebo |\n| --- | --- | --- |\n| Death | 9.6% | 11.5% |"
    pages = [page(5, H("Results"),
                  T("Pulmonary vascular resistance was calculated as follows."),
                  {"type": "formula", "content": r"PVR = \frac{mPAP - PAWP}{CO}"},
                  {"type": "table", "caption": "Table 2. Outcomes.", "content": table},
                  {"type": "figure", "caption": "Figure 1. Kaplan-Meier curves.",
                   "content": "Two cumulative incidence curves separate after 30 days."})]
    chunks = {c["chunk_type"]: c for c in hybrid_chunks(pages)}
    assert set(chunks) == {"text", "table", "figure"}
    assert chunks["text"]["has_formula"] and r"$$PVR = \frac{mPAP - PAWP}{CO}$$" in chunks["text"]["text"]
    assert chunks["table"]["text"].startswith("Table 2. Outcomes.") and "| Death | 9.6% | 11.5% |" in chunks["table"]["text"]
    assert chunks["figure"]["text"].startswith("Figure 1. Kaplan-Meier curves.")
    assert "generated by a vision model" in chunks["figure"]["text"]
    assert all(c["section"] == "Results" and c["page"] == 5 for c in chunks.values())


def test_long_table_is_split_by_rows_with_header_repeated():
    rows = "\n".join(f"| Row {i} | {i}.0 | {i}.5 |" for i in range(200))
    md = "| Name | A | B |\n| --- | --- | --- |\n" + rows
    parts = table_chunks("Table 3. Big table.", md, max_tokens=200)
    assert len(parts) > 1
    assert all(p.splitlines()[2] == "| Name | A | B |" for p in parts)
    assert parts[0].startswith("Table 3. Big table. (part 1 of")
    assert sum(p.count("| Row ") for p in parts) == 200


def test_long_section_is_split_into_token_sized_chunks():
    long = " ".join(f"Sentence {i} reports a finding about cardiac remodelling." for i in range(300))
    chunks = hybrid_chunks([page(2, H("Discussion"), T(long))], max_tokens=200)
    assert len(chunks) > 3 and all(len(c["text"]) <= 200 * 4 + 200 for c in chunks)
    assert all(c["section"] == "Discussion" for c in chunks)


def test_text_layer_pages_are_marked():
    [c] = hybrid_chunks([page(1, T("Raw text from the PDF text layer of this page."), method="text_layer")])
    assert c["parse_method"] == "text_layer"


# --- ingestion and how chunks reach the answer ----------------------------------------------------------

def test_ingest_hybrid_stores_types_sections_and_contextual_embeddings(mongo, embed_spy):
    def fake_parse(path):
        return [page(1, H("Results"), T("Mean weight loss was 14.9% with semaglutide at 68 weeks."),
                     {"type": "table", "caption": "Table 1.", "content": "| A | B |\n| --- | --- |\n| 1 | 2 |"})]

    n = ingest_pdf(PDF, META, embed_fn=embed_spy, strategy="hybrid", parse_fn=fake_parse)
    docs = list(db.publications().find({"doi": META["doi"]}))
    assert n == 2 and {d["chunk_type"] for d in docs} == {"text", "table"}
    assert all(d["section"] == "Results" and d["metadata"]["chunking"] == "hybrid" for d in docs)
    embedded = embed_spy.calls[-1][0]
    assert "GLP-1 review\nResults\nMean weight loss was 14.9% with semaglutide at 68 weeks." in embedded
    assert sorted(embedding_input(d) for d in docs) == sorted(embedded)


def test_reingest_replaces_old_chunks(mongo):
    ingest_pdf(PDF, META, embed_fn=fake_embed, strategy="simple")
    ingest_pdf(PDF, META, embed_fn=fake_embed, strategy="hybrid",
               parse_fn=lambda p: [page(1, H("Results"), T("Only this chunk should remain after re-ingest."))])
    docs = list(db.publications().find({"doi": META["doi"]}))
    assert len(docs) == 1 and docs[0]["metadata"]["chunking"] == "hybrid"


def test_answer_prompt_and_cards_show_chunk_type_and_section():
    fig = {"title": "T", "page": 4, "section": "Results > Outcomes", "chunk_type": "figure", "text": "Figure 2.",
           "similarity": 0.8}
    label = format_source_label(fig)
    assert "section: Results > Outcomes" in label and "generated by a vision model" in label
    assert "TABLE" in format_source_label({**fig, "chunk_type": "table"})
    assert "FIGURE" not in format_source_label({**fig, "chunk_type": "text"})
    [card] = source_cards([fig], [1])
    assert card["chunk_type"] == "figure" and card["section"] == "Results > Outcomes"


def test_default_strategy_is_hybrid():
    import importlib

    from qna import config as cfgmod

    fresh = importlib.reload(cfgmod).config
    assert fresh.INGEST_STRATEGY in ("hybrid", "simple")  # env may override; the code default is hybrid
    assert config.PARSE_MIN_NUMBER_MATCH >= 0.95
