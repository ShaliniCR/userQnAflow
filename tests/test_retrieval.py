"""Ingestion schema, embedding (HyDE), vector search top 10, rerank top 5."""
import numpy as np

from qna import db, retrieval
from qna.config import config
from qna.ingest import chunk_text, extract_pages

from .conftest import SAMPLE_PDFS, fake_embed


def test_sample_pdfs_exist_with_manifest():
    pdfs = sorted(p.name for p in SAMPLE_PDFS.glob("*.pdf"))
    assert len(pdfs) == 3
    assert (SAMPLE_PDFS / "manifest.json").exists()


def test_chunking_respects_size_and_overlaps():
    text = " ".join(f"Sentence number {i} talks about sleep and memory." for i in range(80))
    chunks = chunk_text(text, size=400, overlap=80)
    assert len(chunks) > 5
    assert all(len(c) <= 460 for c in chunks)
    assert chunks[1].split()[0] in chunks[0]  # carried-over context


def test_pdf_text_extraction():
    pages = extract_pages(SAMPLE_PDFS / "draft_sleep_memory_review.pdf")
    assert len(pages) >= 1
    assert "slow-wave sleep" in " ".join(pages).lower()


def test_ingested_chunks_follow_the_publication_schema(library):
    assert set(library) == {
        "draft_glp1_obesity_review.pdf", "draft_microbiome_immunotherapy_review.pdf", "draft_sleep_memory_review.pdf",
    }
    doc = db.publications().find_one({"doi": "10.5555/researchos.draft.001"})
    for field in ("text", "embedding", "title", "doi", "pmid", "page", "metadata"):
        assert field in doc
    assert len(doc["embedding"]) == config.EMBEDDING_DIM == 768
    assert doc["page"] >= 1
    assert doc["metadata"]["source_file"] == "draft_glp1_obesity_review.pdf"


def test_reingesting_replaces_chunks(library):
    from qna.ingest import ingest_folder
    before = db.publications().count_documents({})
    ingest_folder(SAMPLE_PDFS, embed_fn=fake_embed)
    assert db.publications().count_documents({}) == before


def test_hyde_fuses_question_and_passage_in_one_embedding_call(embed_spy):
    qvec, svec, used = retrieval.query_vectors("How does sleep help memory?", "Slow-wave sleep consolidates memory.")
    assert used is True
    assert len(embed_spy.calls) == 1 and len(embed_spy.calls[0][0]) == 2
    assert embed_spy.calls[0][1] == "RETRIEVAL_QUERY"
    assert qvec != svec
    assert abs(np.linalg.norm(svec) - 1.0) < 1e-5


def test_hyde_can_be_disabled(embed_spy, monkeypatch):
    monkeypatch.setattr(config, "HYDE_ENABLED", False)
    qvec, svec, used = retrieval.query_vectors("q about sleep", "passage")
    assert used is False and qvec == svec
    assert len(embed_spy.calls[0][0]) == 1


def test_vector_search_returns_top_k_by_similarity(library, monkeypatch):
    monkeypatch.setattr(config, "RETRIEVE_K", 10)
    vec = fake_embed(["semaglutide weight loss trials obesity"])[0]
    results, info = retrieval.vector_search(vec)
    assert info["method"] == "in_app_cosine"
    assert len(results) == 10
    scores = [r["vector_score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert "GLP-1" in results[0]["title"]


def test_rerank_keeps_top_5_and_drops_irrelevant(library):
    q = "semaglutide tirzepatide weight loss trials"
    qvec = fake_embed([q])[0]
    cands, _ = retrieval.vector_search(qvec)
    top = retrieval.rerank(cands, qvec, q)
    assert 1 <= len(top) <= 5
    assert all("embedding" not in t for t in top)
    assert all({"similarity", "keyword", "relevance"} <= set(t) for t in top)
    assert "GLP-1" in top[0]["title"]


def test_rerank_threshold_filters_everything_for_unrelated_question(library, monkeypatch):
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.45)
    q = "best pizza dough hydration percentage"
    qvec = fake_embed([q])[0]
    cands, _ = retrieval.vector_search(qvec)
    assert retrieval.rerank(cands, qvec, q) == []


def test_mmr_prefers_diverse_chunks():
    base = fake_embed(["sleep spindles slow oscillations memory"])[0]
    other = fake_embed(["sleep deprivation attention memory"])[0]
    cands = [
        {"_id": "a", "title": "A", "text": "sleep spindles", "embedding": base},
        {"_id": "a2", "title": "A", "text": "sleep spindles", "embedding": base},  # exact duplicate
        {"_id": "b", "title": "B", "text": "sleep deprivation", "embedding": other},
    ]
    q = "sleep memory"
    top = retrieval.rerank(cands, fake_embed([q])[0], q, k=2, mmr_lambda=0.5)
    assert {t["_id"] for t in top} != {"a", "a2"}


def test_atlas_vector_search_stage(monkeypatch, mongo):
    captured = {}

    class FakeColl:
        def aggregate(self, pipeline):
            captured["pipeline"] = pipeline
            return [{"_id": "x", "title": "T", "text": "t", "score": 0.9, "embedding": [0.0] * 768}]

    monkeypatch.setattr(db, "vector_index_ready", lambda: True)
    monkeypatch.setattr(db, "publications", lambda: FakeColl())
    results, info = retrieval.vector_search([0.1] * 768)
    stage = captured["pipeline"][0]["$vectorSearch"]
    assert stage["index"] == config.VECTOR_INDEX and stage["path"] == "embedding"
    assert stage["limit"] == config.RETRIEVE_K and stage["numCandidates"] >= 100
    assert info["method"] == "atlas_vector_search"
    assert abs(results[0]["vector_score"] - 0.8) < 1e-9  # (1 + cos) / 2 converted back to cosine


def test_atlas_failure_falls_back_to_local(monkeypatch, library):
    class Boom:
        def aggregate(self, pipeline):
            raise RuntimeError("index missing")

        def find(self, *a, **k):
            return db.get_db()[config.PUBLICATIONS_COLLECTION].find(*a, **k)

    monkeypatch.setattr(db, "vector_index_ready", lambda: True)
    monkeypatch.setattr(db, "publications", lambda: Boom())
    results, info = retrieval.vector_search(fake_embed(["sleep memory"])[0])
    assert info["method"] == "in_app_cosine" and results
