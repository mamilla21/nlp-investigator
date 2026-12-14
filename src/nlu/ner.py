"""NER + relation extraction.
extract : rule-based relations over the corpus (spaCy entities) -> data/processed/triples.jsonl
sample  : 40 sentences, predictions of spaCy (baseline) and BERT (transformer) -> evaluation/ner_to_label.csv
eval    : precision/recall/F1 of both models vs your labels, and precision of extracted triples
"""
import argparse, csv, json, random, re
from collections import defaultdict
from pathlib import Path

DOCS = Path("data/processed/documents.jsonl")
TRIPLES = Path("data/processed/triples.jsonl")
NER_CSV = Path("evaluation/ner_to_label.csv")
TRIPLE_CSV = Path("evaluation/triples_to_check.csv")
SPACY_MAP = {"ORG": "ORG", "PERSON": "PER", "GPE": "LOC", "LOC": "LOC"}

ROLE_RE = re.compile(r"\b(Chief (?:Executive|Financial|Operating|Technology|Accounting) Officer|CEO|CFO|COO|CTO|Vice Chair(?:man|woman)?|Chair(?:man|woman)?|President)\b")
TRIG_RE = re.compile(r"\b(appoint\w*|named|names|serves?|serving|resign\w*|retir\w*|succeed\w*|elected|joined|step\w* down|promoted)\b", re.I)
JV_RE = re.compile(r"joint venture|partnership with|strategic partnership|agreement with|collaborat\w+|partnered with|supply agreement", re.I)
ACQ_RE = re.compile(r"\b(acquired|acquires|acquisition of|to acquire|purchased)\b", re.I)
HQ_RE = re.compile(r"headquartered in|headquarters (?:is|are|in|located)|moved (?:its )?headquarters", re.I)
FOUND_RE = re.compile(r"\b(founded|co-founded)\b", re.I)
PREFILTER = re.compile("|".join(r.pattern for r in (ROLE_RE, JV_RE, ACQ_RE, HQ_RE, FOUND_RE)), re.I)


def load_docs():
    return [json.loads(l) for l in open(DOCS, encoding="utf-8")]


def doc_sentences(d):
    text = Path(d["text_path"]).read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        if " | " in line:          # skip table rows
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line):
            s = " ".join(s.split())
            if 40 <= len(s) <= 400:
                yield s


def load_spacy():
    import spacy
    return spacy.load("en_core_web_sm", disable=["lemmatizer"])


def spacy_ents(doc):
    seen, out = set(), []
    for e in doc.ents:
        t = SPACY_MAP.get(e.label_)
        if t and (t, e.text) not in seen:
            seen.add((t, e.text)); out.append((t, e.text))
    return out


def relations(doc):
    """doc = spaCy doc of one sentence -> list of (subject, relation, object, trigger)"""
    s = doc.text
    ents = spacy_ents(doc)
    orgs = [x for t, x in ents if t == "ORG"]
    pers = [x for t, x in ents if t == "PER"]
    locs = [x for t, x in ents if t == "LOC"]
    out = []
    if pers and ROLE_RE.search(s) and TRIG_RE.search(s):
        trig = TRIG_RE.search(s).group(0).lower()
        for p in pers:
            for r in set(m.group(0) for m in ROLE_RE.finditer(s)):
                out.append((p, "role:" + r, None, trig))
    if JV_RE.search(s) and len(orgs) >= 2:
        trig = JV_RE.search(s).group(0).lower()
        for o in orgs[1:]:
            if o != orgs[0]:
                out.append((orgs[0], "partner_of", o, trig))
    if ACQ_RE.search(s) and len(orgs) >= 2:
        trig = ACQ_RE.search(s).group(0).lower()
        for o in orgs[1:]:
            if o != orgs[0]:
                out.append((orgs[0], "acquisition_involving", o, trig))
    if HQ_RE.search(s) and orgs and locs:
        out.append((orgs[0], "headquartered_in", locs[0], HQ_RE.search(s).group(0).lower()))
    if FOUND_RE.search(s) and orgs and pers:
        out.append((orgs[0], "founded_by", pers[0], FOUND_RE.search(s).group(0).lower()))
    return out


def cmd_extract(args):
    nlp = load_spacy()
    docs = load_docs()
    seen, triples = set(), []
    for i, d in enumerate(docs, 1):
        cands = [s for s in doc_sentences(d) if PREFILTER.search(s)][: args.cap]
        for sdoc in nlp.pipe(cands, batch_size=64):
            for subj, rel, obj, trig in relations(sdoc):
                obj = obj or d["company"]
                key = (subj, rel, obj, d["doc_id"])
                if key in seen:
                    continue
                seen.add(key)
                triples.append({"subject": subj, "relation": rel, "object": obj, "trigger": trig,
                                "sentence": sdoc.text, "doc_id": d["doc_id"], "company": d["company"],
                                "date": d["date"], "doc_type": d["doc_type"]})
        print(f"[{i}/{len(docs)}] {d['doc_id']}: {len(triples)} triples so far")
    with open(TRIPLES, "w", encoding="utf-8") as f:
        for t in triples:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    by_rel = defaultdict(int)
    for t in triples:
        by_rel[t["relation"].split(":")[0]] += 1
    print("Total triples:", len(triples), dict(by_rel))
    random.seed(13)
    pick = random.sample(triples, min(30, len(triples)))
    NER_CSV.parent.mkdir(exist_ok=True)
    with open(TRIPLE_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "relation", "object", "sentence", "correct"])
        for t in pick:
            w.writerow([t["subject"], t["relation"], t["object"], t["sentence"], ""])
    print("Wrote", TRIPLE_CSV, "- fill the 'correct' column with y or n")


def fmt(ents):
    return "; ".join(f"{t}:{x}" for t, x in ents)


def parse(s):
    out = set()
    for part in s.split(";"):
        part = part.strip()
        if ":" in part:
            t, x = part.split(":", 1)
            out.add((t.strip().upper(), " ".join(x.lower().split())))
    return out


def cmd_sample(args):
    from transformers import pipeline
    nlp = load_spacy()
    bert = pipeline("token-classification", model="dslim/bert-base-NER", aggregation_strategy="simple")
    random.seed(13)
    docs = load_docs()
    random.shuffle(docs)
    sents = []
    for d in docs:
        c = [s for s in doc_sentences(d) if len(re.findall(r"(?<!^)\b[A-Z][a-z]+", s)) >= 2]
        random.shuffle(c)
        sents += [(d["doc_id"], s) for s in c[:2]]
        if len(sents) >= args.n:
            break
    sents = sents[: args.n]
    NER_CSV.parent.mkdir(exist_ok=True)
    with open(NER_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "sentence", "gold", "spacy", "bert"])
        for doc_id, s in sents:
            sp = spacy_ents(nlp(s))
            bt, seen = [], set()
            for r in bert(s):
                t = r["entity_group"]
                x = r["word"].replace(" ##", "").strip()
                if t in ("PER", "ORG", "LOC") and (t, x) not in seen:
                    seen.add((t, x)); bt.append((t, x))
            w.writerow([doc_id, s, "", fmt(sp), fmt(bt)])
    print("Wrote", NER_CSV, "with", len(sents), "sentences")


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def cmd_eval(args):
    rows = list(csv.DictReader(open(NER_CSV, encoding="utf-8")))
    rows = [r for r in rows if r["gold"].strip()]
    print(f"NER: {len(rows)} labelled sentences")
    for model in ("spacy", "bert"):
        tot = defaultdict(lambda: [0, 0, 0])
        for r in rows:
            gold = parse(r["gold"]) if r["gold"].strip().upper() != "NONE" else set()
            pred = parse(r[model])
            for t in ("ORG", "PER", "LOC", "ALL"):
                g = {e for e in gold if t == "ALL" or e[0] == t}
                p = {e for e in pred if t == "ALL" or e[0] == t}
                tot[t][0] += len(g & p); tot[t][1] += len(p - g); tot[t][2] += len(g - p)
        for t in ("ALL", "ORG", "PER", "LOC"):
            p, r_, f = prf(*tot[t])
            print(f"  {model:6s} {t:3s}  P={p:.3f} R={r_:.3f} F1={f:.3f}")
    if TRIPLE_CSV.exists():
        tr = [r for r in csv.DictReader(open(TRIPLE_CSV, encoding="utf-8")) if r["correct"].strip()]
        if tr:
            ok = sum(r["correct"].strip().lower().startswith("y") for r in tr)
            print(f"Relations: precision {ok}/{len(tr)} = {ok/len(tr):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--cap", type=int, default=4000); e.set_defaults(fn=cmd_extract)
    s = sub.add_parser("sample"); s.add_argument("--n", type=int, default=40); s.set_defaults(fn=cmd_sample)
    v = sub.add_parser("eval"); v.set_defaults(fn=cmd_eval)
    a = ap.parse_args()
    a.fn(a)