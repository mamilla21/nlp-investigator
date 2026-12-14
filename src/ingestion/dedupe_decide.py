import json
from pathlib import Path

import numpy as np

from src.ingestion.dedupe import DOCS, SIG_PATH, THRESHOLD, similarity

OUT = Path("data/processed/near_duplicates.json")

meta = {}
with open(DOCS, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        meta[r["doc_id"]] = r

saved = np.load(SIG_PATH)
sigs = {k: saved[k] for k in saved.files}
ids = list(sigs)

rows = []
for i in range(len(ids)):
    for j in range(i + 1, len(ids)):
        s = similarity(sigs[ids[i]], sigs[ids[j]])
        if s < THRESHOLD:
            continue
        a, b = meta[ids[i]], meta[ids[j]]
        same = (a["company"] == b["company"] and a["doc_type"] == b["doc_type"]
                and a["date"] == b["date"])
        rows.append({
            "similarity": round(s, 3),
            "doc_a": ids[i], "doc_b": ids[j],
            "date_a": a["date"], "date_b": b["date"],
            "verdict": "duplicate" if same else "similar_but_distinct",
        })

rows.sort(key=lambda r: -r["similarity"])
OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")

n_dup = sum(r["verdict"] == "duplicate" for r in rows)
print(f"Pairs at or above {THRESHOLD}: {len(rows)}")
print(f"  true duplicates (same company, type and date): {n_dup}")
print(f"  similar but distinct (kept, linked):           {len(rows) - n_dup}")
for r in rows:
    print(f"  {r['similarity']:.2f} {r['verdict']:20s} {r['date_a']} vs {r['date_b']}  {r['doc_a'][:12]} / {r['doc_b'][:12]}")