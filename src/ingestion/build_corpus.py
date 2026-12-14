import csv
import hashlib
import json
from pathlib import Path

from src.ingestion.parsers import parse_file

RAW = Path("data/raw")
OUT = Path("data/processed")
TEXT_DIR = OUT / "text"
DOCS = OUT / "documents.jsonl"

DOC_TYPE = {"10-K": "annual_report", "10-Q": "quarterly_report", "8-K": "press_release"}
COMPANIES = ["Tesla", "Ford", "General Motors", "Rivian", "Lucid"]


def guess_company(name):
    name = name.replace("_", " ").lower()
    for company in COMPANIES:
        if company.lower() in name:
            return company
    return "General"


def collect_candidates():
    items = []

    # 1) SEC filings (HTML)
    sec_manifest = RAW / "manifest.csv"
    if sec_manifest.exists():
        with open(sec_manifest, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                items.append({
                    "doc_id": row["doc_id"], "path": row["path"],
                    "source": "SEC EDGAR", "doc_format": "html",
                    "company": row["company"], "doc_type": DOC_TYPE[row["form"]],
                    "date": row["filing_date"], "url": row["url"],
                })

    # 2) Wikipedia (JSON)
    for path in sorted((RAW / "wiki").glob("*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        items.append({
            "doc_id": "wiki_" + path.stem, "path": str(path),
            "source": "Wikipedia", "doc_format": "json",
            "company": guess_company(meta["title"]), "doc_type": "background_article",
            "date": meta["revision_time"][:10], "url": meta["url"],
        })

    # 3) Investor PDFs
    sources = {}
    pdf_csv = RAW / "pdf_sources.csv"
    if pdf_csv.exists():
        with open(pdf_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sources[row["filename"]] = row
    for path in sorted((RAW / "pdf").glob("*.pdf")):
        row = sources.get(path.name, {})
        items.append({
            "doc_id": "pdf_" + path.stem, "path": str(path),
            "source": "Company investor site", "doc_format": "pdf",
            "company": row.get("company") or guess_company(path.stem),
            "doc_type": "investor_presentation",
            "date": row.get("date", ""), "url": row.get("url", ""),
        })
    return items


def main():
    TEXT_DIR.mkdir(parents=True, exist_ok=True)

    done = {}
    if DOCS.exists():
        with open(DOCS, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                done[rec["doc_id"]] = rec
    seen_hashes = {r["text_sha256"]: r["doc_id"] for r in done.values()}

    new = 0
    with open(DOCS, "a", encoding="utf-8") as out:
        for item in collect_candidates():
            if item["doc_id"] in done:
                continue  # already processed: this is what makes it incremental
            text = parse_file(item["path"])
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            text_path = TEXT_DIR / f"{item['doc_id']}.txt"
            text_path.write_text(text, encoding="utf-8")
            item.update(
                n_chars=len(text),
                text_sha256=digest,
                text_path=str(text_path),
                exact_duplicate_of=seen_hashes.get(digest),
            )
            seen_hashes.setdefault(digest, item["doc_id"])
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
            new += 1
            print(f"added {item['doc_id']} ({len(text)} chars)")

    print(f"\nAdded {new} new documents. Total now: {len(done) + new}")


if __name__ == "__main__":
    main()