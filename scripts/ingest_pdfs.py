"""Ingest the PDFs listed in a folder's manifest.json into the Publication Collection.

    python scripts/ingest_pdfs.py                          # sample_pdfs/, hybrid chunking
    python scripts/ingest_pdfs.py --create-index
    python scripts/ingest_pdfs.py --strategy simple        # plain text chunks, no vision model
    python scripts/ingest_pdfs.py --only 31535829.pdf 34449189.pdf

Hybrid parsing results are cached in .parse_cache/, so running it again only re-chunks and re-embeds.
Build manifest.json for PDFs named by PubMed ID with scripts/build_manifest.py.
"""
import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qna import db  # noqa: E402
from qna.config import config  # noqa: E402
from qna.ingest import create_vector_index, ingest_folder  # noqa: E402
from qna.page_parser import ParseQuotaError  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default=str(Path(__file__).resolve().parent.parent / "sample_pdfs"))
    ap.add_argument("--strategy", choices=["hybrid", "simple"], default=None,
                    help=f"chunking strategy (default from INGEST_STRATEGY: {config.INGEST_STRATEGY})")
    ap.add_argument("--only", nargs="*", help="ingest only these file names from the manifest")
    ap.add_argument("--create-index", action="store_true", help="also create the Atlas vector search index")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "httpcore", "google_genai", "google_genai.models", "pypdf"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    skipped: dict = {}
    stopped = ""
    results: dict = {}
    try:
        results = ingest_folder(Path(args.folder), strategy=args.strategy, only=args.only, skipped=skipped)
    except ParseQuotaError as e:
        stopped = str(e)
    print()
    if stopped:
        print(f"STOPPED: {stopped}\nPapers finished before this are saved and parsed pages are cached; "
              "run the same command again once the quota or spending cap allows it.\n")
    for name, why in skipped.items():
        print(f"SKIPPED {name}: {why}")
    for name, n in results.items():
        types = Counter(d["chunk_type"] for d in db.publications().find(
            {"metadata.source_file": name}, {"chunk_type": 1}))
        print(f"{name}: {n} chunks ({', '.join(f'{v} {k}' for k, v in sorted(types.items()))})")
    total = Counter(d.get("chunk_type", "text") for d in db.publications().find({}, {"chunk_type": 1}))
    print(f"Library: {sum(total.values())} chunks ({', '.join(f'{v} {k}' for k, v in sorted(total.items()))})")
    if args.create_index:
        try:
            print(create_vector_index(config.EMBEDDING_DIM))
        except Exception as e:
            print(f"Could not create the Atlas index ({e}). In-app cosine search will be used instead.")


if __name__ == "__main__":
    main()
