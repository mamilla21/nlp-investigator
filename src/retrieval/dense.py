import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.retrieval.bm25 import load_chunks


def paths(model_name, size):
    slug = model_name.replace("/", "_")
    base = Path("data/processed")
    return base / f"dense_{slug}_{size}.faiss", base / f"dense_{slug}_{size}_ids.json"


class DenseIndex:
    def __init__(self, model_name="all-MiniLM-L6-v2", size=1000):
        self.model = SentenceTransformer(model_name)
        self.index_path, self.ids_path = paths(model_name, size)
        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            self.ids = json.loads(self.ids_path.read_text(encoding="utf-8"))
        else:
            dim = self.model.get_sentence_embedding_dimension()
            self.index = faiss.IndexFlatIP(dim)  # inner product = cosine on normalized vectors
            self.ids = []

    def update(self, chunks):
        known = set(self.ids)
        new_ids = [cid for cid in chunks if cid not in known]  # incremental
        if not new_ids:
            return 0
        texts = [chunks[c]["text"] for c in new_ids]
        embs = self.model.encode(texts, batch_size=64, normalize_embeddings=True,
                                 show_progress_bar=True)
        self.index.add(np.asarray(embs, dtype="float32"))
        self.ids += new_ids
        faiss.write_index(self.index, str(self.index_path))
        self.ids_path.write_text(json.dumps(self.ids), encoding="utf-8")
        return len(new_ids)

    def search(self, query, top_k=10):
        q = self.model.encode([query], normalize_embeddings=True)
        scores, idxs = self.index.search(np.asarray(q, dtype="float32"), top_k)
        return [(self.ids[i], float(s)) for s, i in zip(scores[0], idxs[0]) if i >= 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="+")
    ap.add_argument("--size", type=int, default=1000)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--model", default="all-MiniLM-L6-v2")
    args = ap.parse_args()

    chunks = load_chunks(Path(f"data/processed/chunks_{args.size}.jsonl"))
    dense = DenseIndex(args.model, args.size)
    start = time.time()
    new = dense.update(chunks)
    if new:
        print(f"Embedded {new} chunks in {time.time() - start:.0f} seconds")
    print(f"Index has {len(dense.ids)} vectors")
    for chunk_id, score in dense.search(" ".join(args.query), args.top):
        r = chunks[chunk_id]
        print(f"\n{score:6.3f}  {chunk_id}  [{r['company']}, {r['doc_type']}, {r['date']}]")
        print("   ", r["text"][:200].replace("\n", " "))


if __name__ == "__main__":
    main()