from pathlib import Path

from src.retrieval.bm25 import build_or_update, load_chunks
from src.retrieval.dense import DenseIndex
from src.retrieval.hybrid import rrf
from src.retrieval.router import (build_plan, load_docs, newest_filing_per_company,
                                  passes, weighted_rrf)


class Engine:
    def __init__(self, size=1000, model="all-MiniLM-L6-v2"):
        self.chunks = load_chunks(Path(f"data/processed/chunks_{size}.jsonl"))
        self.bm25, _ = build_or_update(self.chunks, Path(f"data/processed/bm25_{size}.pkl"))
        self.dense = DenseIndex(model, size)
        self.dense.update(self.chunks)
        self.docs = load_docs()
        self.newest = newest_filing_per_company(self.docs)
        self.last_plan = None

    def search(self, query, mode="router", top_k=10, depth=50,
               use_weights=True, use_filters=True):
        if mode == "bm25":
            return self.bm25.search(query, top_k)
        if mode == "dense":
            return self.dense.search(query, top_k)
        if mode == "hybrid":
            return rrf([self.bm25.search(query, depth), self.dense.search(query, depth)])[:top_k]

        plan = build_plan(query, self.bm25)
        weights = plan["weights"] if use_weights else (1.0, 1.0)
        text = plan["search_text"]
        if not use_filters:
            plan = {**plan, "companies": [], "doc_types": [], "periods": set(), "latest": False}
            text = query
        self.last_plan = plan
        has_filter = bool(plan["companies"] or plan["doc_types"] or plan["periods"] or plan["latest"])

        d = 1000 if has_filter else depth
        bm = self.bm25.search(text, d)
        de = self.dense.search(text, d)
        if has_filter:
            def keep(item):
                return passes(plan, self.docs[self.chunks[item[0]]["doc_id"]], self.newest)
            bm = [x for x in bm if keep(x)][:depth]
            de = [x for x in de if keep(x)][:depth]
        return weighted_rrf([bm, de], weights)[:top_k]