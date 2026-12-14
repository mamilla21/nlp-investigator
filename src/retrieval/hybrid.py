import argparse
import time
from pathlib import Path

from src.retrieval.bm25 import build_or_update, load_chunks, tokenize
from src.retrieval.dense import DenseIndex


def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def collapse_near_duplicates(ranked, chunks, threshold=0.9):
    """Hide chunks whose words are almost the same as a higher-ranked chunk."""
    kept, kept_sets, hidden = [], [], {}
    for chunk_id, score in ranked:
        words = set(tokenize(chunks[chunk_id]["text"]))
        dup_of = None
        for (kept_id, _), kept_words in zip(kept, kept_sets):
            if len(words & kept_words) / max(1, len(words | kept_words)) >= threshold:
                dup_of = kept_id
                break
        if dup_of:
            hidden[dup_of] = hidden.get(dup_of, 0) + 1
        else:
            kept.append((chunk_id, score))
            kept_sets.append(words)
    return kept, hidden


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="+")
    ap.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    ap.add_argument("--size", type=int, default=1000)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--depth", type=int, default=50)
    ap.add_argument("--model", default="all-MiniLM-L6-v2")
    args = ap.parse_args()
    query = " ".join(args.query)

    chunks = load_chunks(Path(f"data/processed/chunks_{args.size}.jsonl"))
    bm25, _ = build_or_update(chunks, Path(f"data/processed/bm25_{args.size}.pkl"))
    dense = DenseIndex(args.model, args.size)
    dense.update(chunks)

    t = time.perf_counter()
    bm = bm25.search(query, args.depth)
    t_bm = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    de = dense.search(query, args.depth)
    t_de = (time.perf_counter() - t) * 1000

    if args.mode == "bm25":
        ranked = bm
    elif args.mode == "dense":
        ranked = de
    else:
        ranked = rrf([bm, de])

    bm_rank = {c: i for i, (c, _) in enumerate(bm, 1)}
    de_rank = {c: i for i, (c, _) in enumerate(de, 1)}
    shown, hidden = collapse_near_duplicates(ranked[: args.top * 4], chunks)

    print(f"mode={args.mode}   bm25 search {t_bm:.1f} ms   dense search {t_de:.1f} ms")
    for chunk_id, score in shown[: args.top]:
        r = chunks[chunk_id]
        print(f"\n{score:7.4f}  {chunk_id}  [{r['company']}, {r['doc_type']}, {r['date']}]"
              f"  (bm25 #{bm_rank.get(chunk_id, '-')}, dense #{de_rank.get(chunk_id, '-')})")
        print("   ", r["text"][:200].replace("\n", " "))
        if chunk_id in hidden:
            print(f"    (+{hidden[chunk_id]} near-identical chunk(s) hidden)")


if __name__ == "__main__":
    main()