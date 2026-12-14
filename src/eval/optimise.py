"""Part G: resource experiments on the dev questions (not the test set).
 (a) retrieval depth k vs recall and latency, for every retrieval mode
 (b) exact FAISS index (Flat) vs approximate indexes (HNSW, IVF)
 (c) embedding model MiniLM vs bge-small
python -m src.eval.optimise
"""
import csv, json, time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.retrieval.engine import Engine

PROC = Path("data/processed")
OUTDIR = Path("evaluation/results")
OUTDIR.mkdir(parents=True, exist_ok=True)


def norm(s):
    return " ".join(s.lower().split())


chunks = {}
for l in open(PROC / "chunks_1000.jsonl", encoding="utf-8"):
    r = json.loads(l)
    chunks[r["chunk_id"]] = r["doc_id"], norm(r["text"])
qs = [json.loads(l) for l in open("evaluation/queries.jsonl", encoding="utf-8")]
qs = [q for q in qs if q["split"] == "dev" and q["answerable"] and q["gold_evidence"]]
print(f"{len(qs)} dev questions with gold evidence")


def hit(cid, g):
    d, t = chunks[cid]
    return d == g["doc_id"] and norm(g["quote"]) in t


def recall(ids, gold, k):
    return sum(any(hit(c, g) for c in ids[:k]) for g in gold) / len(gold)


rows = []


def run_modes(eng, modes, tag):
    for mode in modes:
        for k in (1, 3, 5, 10, 20):
            t = time.time()
            rec = []
            for q in qs:
                ids = [c for c, _ in eng.search(q["question"], mode, top_k=k)]
                rec.append(recall(ids, q["gold_evidence"], k))
            ms = (time.time() - t) * 1000 / len(qs)
            rows.append({"experiment": tag, "setting": f"{mode} k={k}", "recall": round(float(np.mean(rec)), 3),
                         "ms_per_query": round(ms, 1)})
            print(rows[-1], flush=True)


eng = Engine()
run_modes(eng, ["bm25", "dense", "hybrid", "router"], "depth/mode MiniLM")

idx = faiss.read_index(str(PROC / "dense_all-MiniLM-L6-v2_1000.faiss"))
ids_all = json.load(open(PROC / "dense_all-MiniLM-L6-v2_1000_ids.json"))
if isinstance(ids_all, dict):
    ids_all = [ids_all[str(i)] for i in range(idx.ntotal)]
n, d = idx.ntotal, idx.d
vecs = idx.reconstruct_n(0, n)
model = SentenceTransformer("all-MiniLM-L6-v2")
qv = model.encode([q["question"] for q in qs], normalize_embeddings=True).astype("float32")
_, exact_I = idx.search(qv, 10)

variants = {"Flat (exact)": idx}
t = time.time()
h = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
h.hnsw.efConstruction = 100
h.add(vecs)
h.hnsw.efSearch = 64
variants["HNSW M=32 ef=64"] = h
build_h = time.time() - t
t = time.time()
quant = faiss.IndexFlatIP(d)
ivf = faiss.IndexIVFFlat(quant, d, 128, faiss.METRIC_INNER_PRODUCT)
ivf.train(vecs)
ivf.add(vecs)
ivf.nprobe = 8
variants["IVF nlist=128 nprobe=8"] = ivf
build_i = time.time() - t
builds = {"Flat (exact)": 0.0, "HNSW M=32 ef=64": build_h, "IVF nlist=128 nprobe=8": build_i}
for name, ix in variants.items():
    t = time.time()
    for _ in range(5):
        for i in range(len(qs)):
            ix.search(qv[i:i + 1], 10)
    ms = (time.time() - t) * 1000 / (5 * len(qs))
    _, I = ix.search(qv, 10)
    overlap = np.mean([len(set(I[i]) & set(exact_I[i])) / 10 for i in range(len(qs))])
    rec = np.mean([recall([ids_all[j] for j in I[i]], qs[i]["gold_evidence"], 10) for i in range(len(qs))])
    rows.append({"experiment": "index type", "setting": name, "recall": round(float(rec), 3),
                 "ms_per_query": round(ms, 3), "overlap_with_exact": round(float(overlap), 3),
                 "build_s": round(builds[name], 1)})
    print(rows[-1], flush=True)

if list(PROC.glob("dense_*bge*1000.faiss")):
    try:
        eng2 = Engine(model="BAAI/bge-small-en-v1.5")
        run_modes(eng2, ["dense", "hybrid", "router"], "depth/mode bge-small")
    except Exception as e:
        print("bge experiment failed:", e)
else:
    print("bge index not found")

keys = sorted({k for r in rows for k in r})
with open(OUTDIR / "optimisation.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print("Wrote", OUTDIR / "optimisation.csv")
