"""Investigation pipeline: decompose -> retrieve -> evidence -> contradiction check -> verifier.
Usage: python -m src.nlu.investigate "your question"
"""
import argparse, json, re
from itertools import combinations
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CHUNKS = Path("data/processed/chunks_1000.jsonl")
DOCS = Path("data/processed/documents.jsonl")
NLI_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"
ALIASES = {"general motors": "General Motors", "tesla": "Tesla", "ford": "Ford", "gm": "General Motors",
           "rivian": "Rivian", "lucid": "Lucid"}
QW = {"first": 1, "second": 2, "third": 3, "fourth": 4}
STOP = set("what was were is are the of in for a an and to by from did does do how much many which who when "
           "where that this with as at on its it their than into over under per between during after before "
           "quarter months month ended year fiscal".split())
UNIT_RE = re.compile(r"\b(thousand|million|billion)s?\b", re.I)
HISTORY_RE = re.compile(r"\b(former|formerly|previously|used to|no longer|still|changed|change|update|now|earlier|originally)\b", re.I)


def toks(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 1]


def needed_periods(q):
    out = set()
    for m in re.finditer(r"\bQ([1-4])\s*(20\d\d)", q, re.I):
        out.add(f"Q{m.group(1)} {m.group(2)}")
    for m in re.finditer(r"\b(first|second|third|fourth) quarter(?: of)?\s*(20\d\d)", q, re.I):
        out.add(f"Q{QW[m.group(1).lower()]} {m.group(2)}")
    for m in re.finditer(r"\b(?:FY\s*|fiscal year\s*|full[- ]year\s*)(20\d\d)", q, re.I):
        out.add(f"FY{m.group(1)}")
    return out


def best_sentences(text, q, n=2):
    qt = set(toks(q))
    cands = []
    for line in text.splitlines():
        for s in re.split(r"(?<=[.!?])\s+", line):
            s = " ".join(s.split())
            if len(s) >= 25:
                t = set(toks(s))
                if t:
                    cands.append((len(qt & t) / (len(t) ** 0.5), s[:300]))
    cands.sort(reverse=True)
    return [s for sc, s in cands[:n] if sc > 0]


class Investigator:
    def __init__(self):
        import spacy
        from src.retrieval.engine import Engine
        self.engine = Engine()
        self.chunks = {}
        for l in open(CHUNKS, encoding="utf-8"):
            r = json.loads(l)
            self.chunks[r["chunk_id"]] = r
        self.docs = {}
        for l in open(DOCS, encoding="utf-8"):
            r = json.loads(l)
            self.docs[r["doc_id"]] = r
        self.labels = {(d["company"], d.get("period_label") or "") for d in self.docs.values()}
        self.corpus_blob = " ".join(c["text"] for c in self.chunks.values()).lower()
        self.nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
        self.tok = AutoTokenizer.from_pretrained(NLI_MODEL)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).eval()
        self.id2label = {int(k): v.lower() for k, v in self.nli_model.config.id2label.items()}

    # ---------- helpers ----------
    def companies(self, q):
        found = []
        for a in sorted(ALIASES, key=len, reverse=True):
            if re.search(rf"\b{re.escape(a)}\b", q, re.I) and ALIASES[a] not in found:
                found.append(ALIASES[a])
        return found

    @torch.no_grad()
    def nli(self, premise, hypothesis):
        enc = self.tok(premise, hypothesis, truncation=True, max_length=256, return_tensors="pt")
        p = torch.softmax(self.nli_model(**enc).logits[0], -1).tolist()
        return {self.id2label[i]: p[i] for i in range(len(p))}

    # ---------- D: decomposition and multi-step retrieval ----------
    def decompose(self, q):
        comps = self.companies(q)
        steps, kind = [q], "single"
        if len(comps) >= 2:
            base = q
            for a in ALIASES:
                base = re.sub(rf"\b{re.escape(a)}('s)?\b", "", base, flags=re.I)
            base = re.sub(r"\b(compare|comparison|versus|vs\.?|between|and|both|with)\b", "", base, flags=re.I)
            base = " ".join(base.split())
            steps = [f"{c} {base}" for c in comps]
            kind = "per_entity"
        if HISTORY_RE.search(q):
            kind += "+history"
        return steps, kind

    def retrieve(self, steps, kind, k=5):
        ids, seen = [], set()
        for s in steps:
            modes = ["router"] + (["hybrid"] if "history" in kind else [])
            for m in modes:
                for cid, _ in self.engine.search(s, m, top_k=k):
                    if cid not in seen:
                        seen.add(cid)
                        ids.append(cid)
        return ids

    def evidence(self, q, ids):
        items, seen = [], set()
        for cid in ids:
            ch = self.chunks[cid]
            d = self.docs.get(ch["doc_id"], {})
            for s in best_sentences(ch["text"], q):
                if s in seen:
                    continue
                seen.add(s)
                items.append({"chunk_id": cid, "doc_id": ch["doc_id"], "company": ch["company"],
                              "date": ch["date"], "period": d.get("period_label") or "", "sentence": s})
        return items

    # ---------- E: contradiction vs. benign differences ----------
    def find_conflicts(self, ev):
        pairs = []
        for a, b in combinations(ev, 2):
            if a["doc_id"] == b["doc_id"]:
                continue
            ta, tb = set(toks(a["sentence"])), set(toks(b["sentence"]))
            j = len(ta & tb) / max(1, len(ta | tb))
            if j >= 0.25:
                pairs.append((j, a, b))
        pairs.sort(key=lambda x: -x[0])
        out = []
        for j, a, b in pairs[:30]:
            c = max(self.nli(a["sentence"], b["sentence"])["contradiction"],
                    self.nli(b["sentence"], a["sentence"])["contradiction"])
            if c < 0.6:
                continue
            ua = {m.group(1).lower() for m in UNIT_RE.finditer(a["sentence"])}
            ub = {m.group(1).lower() for m in UNIT_RE.finditer(b["sentence"])}
            if a["company"] != b["company"]:
                label = "entity_difference"
            elif ua and ub and ua != ub:
                label = "unit_difference"
            elif a["period"] and b["period"] and a["period"] != b["period"]:
                label = "period_difference"
            elif a["date"] != b["date"]:
                newer = a if a["date"] > b["date"] else b
                label = f"temporal_update (newer: {newer['doc_id']})"
            else:
                label = "real_conflict"
            out.append({"label": label, "contradiction_prob": round(c, 3), "a": a, "b": b})
        return out

    # ---------- F: verifier ----------
    def period_available(self, label, comps):
        alts = {label}
        if label.startswith("Q4 "):
            alts.add("FY" + label[3:])
        m = re.search(r"(20\d\d)$", label)
        if m:
            alts.add(label[: m.start()] + str(int(m.group(1)) + 1))
        cs = comps or {c for c, _ in self.labels}
        return any((c, a) in self.labels for c in cs for a in alts)

    def verify(self, q, ids, conflicts, kind):
        comps = self.companies(q)
        for p in sorted(needed_periods(q)):
            if not self.period_available(p, comps):
                return "missing_information", 0.0, [f"no document covers {p}"]
        blob = " ".join(self.chunks[c]["text"] for c in ids).lower()
        for ent in self.nlp(q).ents:
            t = ent.text.strip()
            if ent.label_ not in ("ORG", "PERSON", "GPE") or re.search(r"\d", t):
                continue
            if any(a in t.lower() for a in ALIASES):
                continue
            where = blob if ent.label_ == "ORG" else self.corpus_blob
            if t.lower() not in where:
                return "missing_information", 0.0, [f"'{t}' not found in the evidence"]
        if any(c["label"] == "real_conflict" for c in conflicts):
            return "conflicting_evidence", 0.5, ["NLI found a real contradiction between sources"]
        qt = {w for w in toks(q) if not re.fullmatch(r"q?\d+", w) and w not in {a.replace(" ", "") for a in ALIASES}
              and w not in {x for a in ALIASES for x in a.split()}}
        top = " ".join(self.chunks[c]["text"] for c in ids[:3]).lower()
        cov = sum(1 for w in qt if w in top) / max(1, len(qt))
        if cov >= 0.5:
            if "per_entity" in kind or "history" in kind:
                return "inference", round(cov, 2), ["answer combines several sources"]
            return "supported", round(cov, 2), ["evidence covers the question terms"]
        return "uncertain", round(cov, 2), ["evidence covers only part of the question"]

    def investigate(self, q):
        steps, kind = self.decompose(q)
        ids = self.retrieve(steps, kind)
        ev = self.evidence(q, ids)
        conflicts = self.find_conflicts(ev)
        status, conf, reasons = self.verify(q, ids, conflicts, kind)
        return {"question": q, "steps": steps, "kind": kind, "status": status, "confidence": conf,
                "reasons": reasons, "chunk_ids": ids, "evidence": ev, "conflicts": conflicts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="+")
    q = " ".join(ap.parse_args().question)
    r = Investigator().investigate(q)
    print("STEPS:", r["steps"], r["kind"])
    print("STATUS:", r["status"], r["confidence"], r["reasons"])
    for e in r["evidence"][:6]:
        print(f"  [{e['company']} {e['date']} {e['period']}] {e['doc_id']}\n     {e['sentence']}")
    for c in r["conflicts"]:
        print("CONFLICT-CHECK:", c["label"], c["contradiction_prob"], "|", c["a"]["doc_id"], "vs", c["b"]["doc_id"])


if __name__ == "__main__":
    main()