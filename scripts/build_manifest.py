"""Write manifest.json for a folder of PDFs named by PubMed ID (e.g. 31535829.pdf).

Title, authors, journal, year and DOI come from PubMed (NCBI E-utilities esummary). Only the PMIDs are sent.

    python scripts/build_manifest.py                  # sample_pdfs/
    python scripts/build_manifest.py path/to/folder
"""
import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


def fetch_summaries(pmids):
    query = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(pmids), "retmode": "json", "tool": "researchos-agent"})
    req = urllib.request.Request(f"{ESUMMARY}?{query}", headers={"User-Agent": "researchos-agent"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["result"]


def entry_for(pmid, file_name, s):
    doi = next((a["value"] for a in s.get("articleids", []) if a.get("idtype") == "doi"), "")
    names = [a["name"] for a in s.get("authors", []) if a.get("authtype") == "Author"]
    authors = ", ".join(names[:6]) + (" et al." if len(names) > 6 else "")
    year = re.match(r"\d{4}", s.get("pubdate", "") or s.get("epubdate", ""))
    return {
        "file": file_name,
        "pmid": pmid,
        "title": (s.get("title") or "").rstrip(".") or file_name,
        "doi": doi or f"pmid:{pmid}",  # DOI is the publication key; fall back to the PMID
        "authors": authors,
        "journal": s.get("fulljournalname") or s.get("source", ""),
        "year": int(year.group()) if year else None,
        "status": "published",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="?", default=str(Path(__file__).resolve().parent.parent / "sample_pdfs"))
    folder = Path(ap.parse_args().folder)
    files = sorted(p.name for p in folder.glob("*.pdf") if p.stem.isdigit())
    skipped = sorted(p.name for p in folder.glob("*.pdf") if not p.stem.isdigit())
    if not files:
        sys.exit(f"No PDFs named <PMID>.pdf in {folder}")
    result = fetch_summaries([Path(f).stem for f in files])
    manifest = []
    for f in files:
        pmid = Path(f).stem
        s = result.get(pmid) or {}
        if "error" in s or not s:
            print(f"{f}: not found in PubMed, skipped")
            continue
        manifest.append(entry_for(pmid, f, s))
        e = manifest[-1]
        print(f"{f}: {e['title'][:70]} ({e['journal']}, {e['year']})")
    for f in skipped:
        print(f"{f}: file name is not a PMID, skipped")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {folder / 'manifest.json'} ({len(manifest)} publications)")


if __name__ == "__main__":
    main()
