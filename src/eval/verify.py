import json
from collections import Counter
from pathlib import Path

from src.eval.evidence import load_docs, norm

QUERIES = Path("evaluation/queries.jsonl")


def main():
    docs = load_docs()
    texts, ids = {}, set()
    problems, rows = 0, []
    with open(QUERIES, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            q = json.loads(line)
            rows.append(q)
            if q["id"] in ids:
                print(f"{q['id']}: DUPLICATE ID")
                problems += 1
            ids.add(q["id"])
            if q["answerable"] and not q["gold_evidence"]:
                print(f"{q['id']}: answerable but has no gold evidence")
                problems += 1
            if not q["answerable"] and q["gold_evidence"]:
                print(f"{q['id']}: unanswerable but has gold evidence")
                problems += 1
            for ev in q["gold_evidence"]:
                doc = docs.get(ev["doc_id"])
                if doc is None:
                    print(f"{q['id']}: unknown doc_id {ev['doc_id']}")
                    problems += 1
                    continue
                if ev["doc_id"] not in texts:
                    texts[ev["doc_id"]] = norm(Path(doc["text_path"]).read_text(encoding="utf-8"))
                if norm(ev["quote"]) not in texts[ev["doc_id"]]:
                    print(f"{q['id']}: quote NOT FOUND in {ev['doc_id']}: {ev['quote'][:70]}")
                    problems += 1

    print(f"\n{len(rows)} questions, {problems} problem(s)")
    print("by split:", dict(Counter(q["split"] for q in rows)))
    print("by type :", dict(Counter(q["type"] for q in rows)))
    print("answerable:", sum(q["answerable"] for q in rows),
          " unanswerable:", sum(not q["answerable"] for q in rows))
    print("verified by a human:", sum(q.get("verified", False) for q in rows), "of", len(rows))


if __name__ == "__main__":
    main()