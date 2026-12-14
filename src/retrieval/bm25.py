import argparse
import json
import math
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

TOKEN_RE = re.compile(r"\d[\d,]*(?:\.\d+)?|[a-z]+")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.postings = defaultdict(dict)  # word -> {chunk number: times it appears}
        self.doc_len = []
        self.doc_ids = []
        self.total_len = 0

    def add(self, doc_id, text):
        tokens = tokenize(text)
        idx = len(self.doc_ids)
        self.doc_ids.append(doc_id)
        self.doc_len.append(len(tokens))
        self.total_len += len(tokens)
        for term, tf in Counter(tokens).items():
            self.postings[term][idx] = tf

    def search(self, query, top_k=10):
        n_docs = len(self.doc_ids)
        avg_len = self.total_len / n_docs
        scores = defaultdict(float)
        for term in set(tokenize(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            n = len(plist)
            idf = math.log(1 + (n_docs - n + 0.5) / (n + 0.5))
            for idx, tf in plist.items():
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[idx] / avg_len)
                scores[idx] += idf * tf * (self.k1 + 1) / norm
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        return [(self.doc_ids[i], s) for i, s in ranked]

    def state(self):
        return {"k1": self.k1, "b": self.b, "postings": dict(self.postings),
                "doc_len": self.doc_len, "doc_ids": self.doc_ids, "total_len": self.total_len}

    @classmethod
    def from_state(cls, s):
        obj = cls(s["k1"], s["b"])
        obj.postings = defaultdict(dict, s["postings"])
        obj.doc_len, obj.doc_ids, obj.total_len = s["doc_len"], s["doc_ids"], s["total_len"]
        return obj


def load_chunks(path):
    chunks = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            chunks[r["chunk_id"]] = r
    return chunks


def build_or_update(chunks, index_path):
    if index_path.exists():
        with open(index_path, "rb") as f:
            index = BM25.from_state(pickle.load(f))
    else:
        index = BM25()
    known = set(index.doc_ids)
    new = 0
    for chunk_id, r in chunks.items():
        if chunk_id not in known:  # incremental: only add new chunks
            index.add(chunk_id, r["text"])
            new += 1
    if new:
        with open(index_path, "wb") as f:
            pickle.dump(index.state(), f)
    return index, new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="+")
    ap.add_argument("--size", type=int, default=1000)
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()

    chunks = load_chunks(Path(f"data/processed/chunks_{args.size}.jsonl"))
    index, new = build_or_update(chunks, Path(f"data/processed/bm25_{args.size}.pkl"))
    print(f"Index: {len(index.doc_ids)} chunks ({new} newly added)")
    for chunk_id, score in index.search(" ".join(args.query), args.top):
        r = chunks[chunk_id]
        print(f"\n{score:6.2f}  {chunk_id}  [{r['company']}, {r['doc_type']}, {r['date']}]")
        print("   ", r["text"][:200].replace("\n", " "))


if __name__ == "__main__":
    main()