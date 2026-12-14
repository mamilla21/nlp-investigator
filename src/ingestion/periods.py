import json
import re
from datetime import datetime
from pathlib import Path

DOCS = Path("data/processed/documents.jsonl")
DATE = r"([A-Za-z]+)\s+(\d{1,2}),?\s*(\d{4})"
PATTERNS = {
    "annual_report": re.compile(r"for the fiscal year ended[\s|:]*" + DATE, re.I),
    "quarterly_report": re.compile(r"for the quarterly period ended[\s|:]*" + DATE, re.I),
}
WORD_Q = {"first": 1, "second": 2, "third": 3, "fourth": 4}
PR_WORDS = re.compile(r"\b(first|second|third|fourth) quarter(?: of)?(?: fiscal)?\s+(20\d\d)\b", re.I)
PR_Q = re.compile(r"\bQ([1-4])\s*(20\d\d)\b", re.I)


def find_period(doc, text):
    head = text[:6000]
    kind = doc["doc_type"]
    if kind in PATTERNS:
        m = PATTERNS[kind].search(head)
        if not m:
            return None, None
        end = datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%B %d %Y")
        if kind == "annual_report":
            label = f"FY{end.year}"
        else:
            label = f"Q{(end.month - 1) // 3 + 1} {end.year}"
        return end.date().isoformat(), label
    if kind == "press_release":
        m = PR_WORDS.search(head)
        if m:
            return None, f"Q{WORD_Q[m.group(1).lower()]} {m.group(2)}"
        m = PR_Q.search(head)
        if m:
            return None, f"Q{m.group(1)} {m.group(2)}"
    return None, None


def main():
    with open(DOCS, encoding="utf-8") as f:
        docs = [json.loads(line) for line in f]

    missing = 0
    for doc in docs:
        text = Path(doc["text_path"]).read_text(encoding="utf-8")
        doc["period_end"], doc["period_label"] = find_period(doc, text)
        doc["period_source"] = "text" if doc["period_label"] else None
        if doc["period_label"] is None and doc["doc_type"] == "annual_report":
            year = int(doc["date"][:4]) - 1  # assumes a calendar fiscal year
            doc["period_end"], doc["period_label"] = f"{year}-12-31", f"FY{year}"
            doc["period_source"] = "inferred"
        if doc["period_label"] is None and doc["doc_type"] != "background_article":
            missing += 1

    with open(DOCS, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print("Documents whose period was inferred or is still missing:")
    for doc in sorted(docs, key=lambda d: (d["company"], d["date"])):
        if doc["doc_type"] != "background_article" and doc["period_source"] != "text":
            print(f"  {doc['company']:15s} {doc['doc_type']:17s} filed {doc['date']}  ->  "
                  f"{doc['period_label']} ({doc['period_source']})")
    print(f"\nStill no period for {missing} non-wiki documents")


if __name__ == "__main__":
    main()