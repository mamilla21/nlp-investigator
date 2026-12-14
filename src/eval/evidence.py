import argparse
import json
import re
from pathlib import Path

from src.retrieval.bm25 import build_or_update, load_chunks

DOCS = Path("data/processed/documents.jsonl")


def load_docs():
    docs = {}
    with open(DOCS, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            docs[d["doc_id"]] = d
    return docs


def norm(text):
    return re.sub(r"\s+", " ", text).lower()


def grep(phrase, docs, context=150, max_per_doc=2):
    needle = norm(phrase)
    hits = 0
    for d in docs.values():
        text = norm(Path(d["text_path"]).read_text(encoding="utf-8"))
        start, shown = 0, 0
        while shown < max_per_doc:
            i = text.find(needle, start)
            if i < 0:
                break
            snippet = text[max(0, i - context): i + len(needle) + context]
            print(f"\n{d['doc_id']}  [{d['company']}, {d['doc_type']}, period {d.get('period_label')}]")
            print("   ...", snippet, "...")
            start = i + len(needle)
            shown += 1
            hits += 1
    print(f"\n{hits} match(es) for: {phrase}")


def search(words, docs, top, company, period):
    chunks = load_chunks(Path("data/processed/chunks_1000.jsonl"))
    bm25, _ = build_or_update(chunks, Path("data/processed/bm25_1000.pkl"))
    shown = 0
    for chunk_id, score in bm25.search(words, 500):
        r = chunks[chunk_id]
        d = docs[r["doc_id"]]
        if company and d["company"].lower() != company.lower():
            continue
        if period and d.get("period_label") != period:
            continue
        print(f"\n--- {chunk_id}  [{d['company']}, {d['doc_type']}, period {d.get('period_label')}]  score {score:.1f}")
        print(r["text"])
        shown += 1
        if shown >= top:
            break


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="show full text of the best BM25 chunks")
    s.add_argument("words", nargs="+")
    s.add_argument("--company")
    s.add_argument("--period")
    s.add_argument("--top", type=int, default=5)
    g = sub.add_parser("grep", help="find an exact phrase in all documents")
    g.add_argument("phrase", nargs="+")
    args = ap.parse_args()

    docs = load_docs()
    if args.cmd == "grep":
        grep(" ".join(args.phrase), docs)
    else:
        search(" ".join(args.words), docs, args.top, args.company, args.period)


if __name__ == "__main__":
    main()