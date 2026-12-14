import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from src.eval.evidence import norm
from src.retrieval.engine import Engine

QUERIES = Path("evaluation/queries.jsonl")
RESULTS = Path("evaluation/results")
MODES = ["bm25", "dense", "hybrid", "router_no_filters", "router_no_weights", "router"]
KS = (5, 10)


def load_queries(split):
    rows = []
    with open(QUERIES, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            q = json.loads(line)
            if q["answerable"] and (split == "all" or q["split"] == split):
                for ev in q["gold_evidence"]:
                    ev["quote_norm"] = norm(ev["quote"])
                rows.append(q)
    return rows


def run_mode(engine, mode, query):
    if mode == "router_no_filters":
        return engine.search(query, "router", use_filters=False)
    if mode == "router_no_weights":
        return engine.search(query, "router", use_weights=False)
    return engine.search(query, mode)


def score_query(q, ranked, chunks, norm_chunks):
    items = q["gold_evidence"]
    first = [None] * len(items)   # rank at which each gold quote was first found
    rel = []
    for pos, (chunk_id, _) in enumerate(ranked, start=1):
        text = norm_chunks[chunk_id]
        doc_id = chunks[chunk_id]["doc_id"]
        new_hit = False
        for i, ev in enumerate(items):
            if first[i] is None and ev["doc_id"] == doc_id and ev["quote_norm"] in text:
                first[i] = pos
                new_hit = True
        rel.append(1 if new_hit else 0)

    out = {}
    for k in KS:
        out[f"recall@{k}"] = sum(1 for r in first if r is not None and r <= k) / len(items)
    hits = [r for r in first if r is not None]
    out["mrr"] = 1 / min(hits) if hits else 0.0
    dcg = sum(r / math.log2(pos + 1) for pos, r in enumerate(rel[:10], start=1))
    ideal = sum(1 / math.log2(j + 1) for j in range(1, min(len(items), 10) + 1))
    out["ndcg@10"] = dcg / ideal
    return out, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--final", action="store_true", help="required to run on test/all")
    ap.add_argument("--size", type=int, default=1000)
    args = ap.parse_args()
    if args.split != "dev" and not args.final:
        print("Refusing: test questions are for the FINAL evaluation only. Add --final if this is it.")
        return

    queries = load_queries(args.split)
    if not queries:
        print("No answerable questions in this split.")
        return
    engine = Engine(args.size)
    norm_chunks = {cid: norm(r["text"]) for cid, r in engine.chunks.items()}

    by_doc = defaultdict(list)
    for cid, r in engine.chunks.items():
        by_doc[r["doc_id"]].append(cid)
    for q in queries:
        for ev in q["gold_evidence"]:
            if not any(ev["quote_norm"] in norm_chunks[c] for c in by_doc.get(ev["doc_id"], [])):
                print(f"WARNING {q['id']}: gold quote is split across chunks, it can never be matched: {ev['quote'][:60]}")

    summary, per_query = [], []
    for mode in MODES:
        sums = defaultdict(float)
        start = time.perf_counter()
        for q in queries:
            ranked = run_mode(engine, mode, q["question"])
            scores, first = score_query(q, ranked, engine.chunks, norm_chunks)
            for k, v in scores.items():
                sums[k] += v
            per_query.append({"split": args.split, "mode": mode, "id": q["id"], "type": q["type"],
                              "first_ranks": json.dumps(first), **{k: round(v, 3) for k, v in scores.items()}})
        ms = (time.perf_counter() - start) * 1000 / len(queries)
        summary.append({"mode": mode, **{k: round(v / len(queries), 3) for k, v in sums.items()},
                        "ms_per_query": round(ms)})

    print(f"\n{len(queries)} answerable questions, split={args.split}, chunk size {args.size}\n")
    header = ["mode", "recall@5", "recall@10", "mrr", "ndcg@10", "ms_per_query"]
    print("".join(f"{h:>20s}" if i else f"{h:<22s}" for i, h in enumerate(header)))
    for row in summary:
        print("".join(f"{row[h]:>20}" if i else f"{row[h]:<22}" for i, h in enumerate(header)))

    RESULTS.mkdir(parents=True, exist_ok=True)
    for name, rows in ((f"retrieval_summary_{args.split}.csv", summary),
                       (f"retrieval_per_query_{args.split}.csv", per_query)):
        with open(RESULTS / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"\nSaved CSV files in {RESULTS}")


if __name__ == "__main__":
    main()