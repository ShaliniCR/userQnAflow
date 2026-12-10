"""Ingest the PDFs listed in a folder's manifest.json into the Publication Collection.

    python scripts/ingest_pdfs.py                 # sample_pdfs/
    python scripts/ingest_pdfs.py path/to/folder --create-index
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qna.config import config  # noqa: E402
from qna.ingest import create_vector_index, ingest_folder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="?", default=str(Path(__file__).resolve().parent.parent / "sample_pdfs"))
    ap.add_argument("--create-index", action="store_true", help="also create the Atlas vector search index")
    args = ap.parse_args()
    for name, n in ingest_folder(Path(args.folder)).items():
        print(f"{name}: {n} chunks")
    if args.create_index:
        try:
            print(create_vector_index(config.EMBEDDING_DIM))
        except Exception as e:
            print(f"Could not create the Atlas index ({e}). In-app cosine search will be used instead.")


if __name__ == "__main__":
    main()
