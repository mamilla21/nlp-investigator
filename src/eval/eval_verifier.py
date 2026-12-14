"""Independent evaluation of the verifier on evaluation/queries.jsonl.
python -m src.eval.eval_verifier --split dev       (test needs --final)
"""
import argparse, csv, json, re
from collections import Counter, defaultdict
from pathlib import Path
from src.nlu.investigate import Investigator


def norm(s):
    return " ".join(s.lower().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if a.split in ("test", "all") and not a.final:
        raise SystemExit("Test split is locked. Add --final only for the last run.")
    qs = [json.loads(l) for l in open("evaluation/queries.jsonl", encoding="utf-8")]
    qs = [q for q in qs if a.split == "all" or q["split"] == a.split]
    inv = Investigator()
    rows, tp, fp, fn, tn, hits, n_ans = 0, 0, 0, 0, 0, 0, 0
    by_type = defaultdict(Counter)
    out = []
    for q in qs:
        r = inv.investigate(q["question"])
        pred_missing = r["status"] == "missing_information"
        gold_missing = not q["answerable"]
        tp += pred_missing and gold_missing
        fp += pred_missing and not gold_missing
        fn += (not pred_missing) and gold_missing
        tn += (not pred_missing) and not gold_missing
        hit = ""
        if q["answerable"]:
            n_ans += 1
            texts = {}
            for cid in r["chunk_ids"]:
                ch = inv.chunks[cid]
                texts.setdefault(ch["doc_id"], []).append(norm(ch["text"]))
            ok = all(any(norm(g["quote"]) in t for t in texts.get(g["doc_id"], [])) for g in q["gold_evidence"]) \
                if q["gold_evidence"] else False
            hit = int(ok)
            hits += ok
        by_type[q["type"]][r["status"]] += 1
        out.append([q["id"], q["type"], q["answerable"], r["status"], r["confidence"], hit, len(r["conflicts"]),
                    ";".join(c["label"] for c in r["conflicts"])])
        print(q["id"], q["type"], "answerable" if q["answerable"] else "UNANSWERABLE", "->", r["status"], hit)
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    n = len(qs)
    print(f"\nQuestions: {n}   (answerable {n_ans}, unanswerable {tp + fn})")
    print(f"Abstention (missing_information): precision {p:.3f} recall {rc:.3f} F1 {f1:.3f}   TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"Verifier accuracy {(tp + tn) / n:.3f}   vs baseline 'always answer' {(tn + fp) / n:.3f}")
    print(f"Evidence hit (all gold quotes in retrieved chunks, answerable only): {hits}/{n_ans} = {hits / max(1, n_ans):.3f}")
    print("Status by question type:")
    for t, c in sorted(by_type.items()):
        print("  ", t, dict(c))
    Path("evaluation/results").mkdir(parents=True, exist_ok=True)
    with open(f"evaluation/results/verifier_{a.split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "type", "answerable", "status", "confidence", "evidence_hit", "n_conflicts", "conflict_labels"])
        w.writerows(out)


if __name__ == "__main__":
    main()