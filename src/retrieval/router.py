import argparse
import json
import re
import time
from datetime import date
from pathlib import Path

from wordfreq import zipf_frequency

from src.retrieval.bm25 import build_or_update, load_chunks, tokenize
from src.retrieval.dense import DenseIndex
from src.retrieval.hybrid import collapse_near_duplicates

DOCS = Path("data/processed/documents.jsonl")
RARE_DF = 30         # a word in this many chunks or fewer is rare in the corpus
ENGLISH_RARE = 3.5   # and below this wordfreq score it is rare in everyday English
LATEST_DAYS = 45     # "latest" = filings within this many days of the newest one
YEARS = (2024, 2025, 2026)

# Two switches for the ablation experiment (change True/False and re-run the evaluation)
DATE_PHRASES = True         # understand "three months ended September 30, 2026"
STRIP_COMPANY_NAMES = False  # drop the company name from the search text when it is a filter

ALIASES = {"tesla": "Tesla", "ford": "Ford", "gm": "General Motors",
           "general motors": "General Motors", "rivian": "Rivian", "lucid": "Lucid"}
WORD_Q = {"first": 1, "second": 2, "third": 3, "fourth": 4}

QUARTER_RE = re.compile(r"\bQ([1-4])(?:\s*['’]?\s*(20\d\d))?\b", re.I)
QWORD_RE = re.compile(r"\b(first|second|third|fourth) quarter(?:\s+(?:of\s+)?(20\d\d))?", re.I)
FY_RE = re.compile(r"\b(?:fy|fiscal(?: year)?)\s*['’]?\s*(20\d\d)\b", re.I)
YEAR_RE = re.compile(r"\b(20\d\d)\b")
PERIOD_END_RE = re.compile(
    r"(\b(?:(?:three|six|nine|twelve)\s+months|quarter|year)\s+(?:ended|ending)\s+|\b(?:as\s+of|at)\s+)?"
    r"\b(March 31|June 30|September 30|December 31),?\s+(20\d\d)\b", re.I)
LATEST_RE = re.compile(r"\b(latest|most recent|newest)\b", re.I)
RELATION_RE = re.compile(
    r"\b(competitors?|compet\w+|rivals?|partner\w*|suppliers?|acquir\w+|subsidiar\w+|"
    r"owned by|invest\w* in|versus|vs|compared (?:to|with)|between)\b", re.I)
DOC_TYPE_WORDS = [
    (re.compile(r"\b(10-k|annual report)\b", re.I), "annual_report"),
    (re.compile(r"\b(10-q|quarterly report)\b", re.I), "quarterly_report"),
    (re.compile(r"\b(press release|8-k)\b", re.I), "press_release"),
    (re.compile(r"\b(wikipedia)\b", re.I), "background_article"),
]


def load_docs():
    docs = {}
    with open(DOCS, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            docs[d["doc_id"]] = d
    return docs


def newest_filing_per_company(docs):
    newest = {}
    for d in docs.values():
        if d["doc_type"] != "background_article":
            newest[d["company"]] = max(newest.get(d["company"], "0000-00-00"), d["date"])
    return newest


def parse_periods(query):
    labels, covered = set(), set()
    if DATE_PHRASES:
        for m in PERIOD_END_RE.finditer(query):
            prefix = (m.group(1) or "").lower().strip()
            month_day = m.group(2).lower()
            y = int(m.group(3))
            covered.add(str(y))
            if month_day == "march 31":
                labels.add(f"Q1 {y}")
            elif month_day == "june 30":
                labels.add(f"Q2 {y}")
            elif month_day == "september 30":
                labels.add(f"Q3 {y}")
            elif prefix.startswith(("year", "twelve")):
                labels.add(f"FY{y}")
            else:
                labels.update({f"FY{y}", f"Q4 {y}"})
                if prefix.startswith(("as of", "at")):
                    labels.update({f"Q1 {y + 1}", f"Q2 {y + 1}", f"Q3 {y + 1}"})
    for m in QUARTER_RE.finditer(query):
        year = m.group(2)
        for y in ([int(year)] if year else YEARS):
            labels.add(f"Q{m.group(1)} {y}")
        if year:
            covered.add(year)
    for m in QWORD_RE.finditer(query):
        year = m.group(2)
        for y in ([int(year)] if year else YEARS):
            labels.add(f"Q{WORD_Q[m.group(1).lower()]} {y}")
        if year:
            covered.add(year)
    for m in FY_RE.finditer(query):
        labels.add(f"FY{m.group(1)}")
        covered.add(m.group(1))
    for year in YEAR_RE.findall(query):
        if year not in covered:
            labels.update({f"FY{year}", f"Q1 {year}", f"Q2 {year}", f"Q3 {year}", f"Q4 {year}"})
    return labels


def strip_filter_words(query):
    """Words that became filters should not also be searched as text."""
    q = query
    if DATE_PHRASES:
        q = PERIOD_END_RE.sub(" ", q)
    q = QUARTER_RE.sub(" ", q)
    q = QWORD_RE.sub(" ", q)
    q = FY_RE.sub(" ", q)
    q = YEAR_RE.sub(" ", q)
    q = LATEST_RE.sub(" ", q)
    for pattern, _ in DOC_TYPE_WORDS:
        q = pattern.sub(" ", q)
    return re.sub(r"\s+", " ", q).strip()


def strip_company_names(text):
    for alias in sorted(ALIASES, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(alias)}(?:['’]s)?\b", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def build_plan(query, bm25):
    companies = sorted({name for alias, name in ALIASES.items()
                        if re.search(rf"\b{re.escape(alias)}\b", query, re.I)})
    doc_types = sorted({t for pattern, t in DOC_TYPE_WORDS if pattern.search(query)})
    periods = parse_periods(query)
    latest = bool(LATEST_RE.search(query))
    relation = bool(RELATION_RE.search(query))
    search_text = strip_filter_words(query) or query

    if relation:
        companies = []         # relationship questions need the other companies too
    if STRIP_COMPANY_NAMES and companies:
        stripped = strip_company_names(search_text)
        if stripped:
            search_text = stripped

    skip = {w for alias in ALIASES for w in alias.split()}
    rare = [t for t in sorted(set(tokenize(search_text)))
            if t not in skip
            and 0 < len(bm25.postings.get(t, {})) <= RARE_DF
            and zipf_frequency(t, "en") < ENGLISH_RARE]

    kinds = []
    if rare:
        kinds.append("exact")
        weights = (1.5, 1.0)   # (BM25, dense)
    else:
        kinds.append("semantic")
        weights = (0.7, 1.5)
    if periods or latest:
        kinds.append("temporal")
    if relation:
        kinds.append("relationship")
    return {"kinds": kinds, "weights": weights, "companies": companies,
            "doc_types": doc_types, "periods": periods, "latest": latest,
            "rare": rare, "search_text": search_text}


def passes(plan, doc, newest):
    if plan["companies"] and doc["company"] not in plan["companies"]:
        return False
    if plan["doc_types"] and doc["doc_type"] not in plan["doc_types"]:
        return False
    if plan["periods"] and doc.get("period_label") not in plan["periods"]:
        return False
    if plan["latest"]:
        if doc["doc_type"] == "background_article":
            return False
        gap = (date.fromisoformat(newest[doc["company"]]) - date.fromisoformat(doc["date"])).days
        if gap > LATEST_DAYS:
            return False
    return True


def weighted_rrf(rankings, weights, k=60):
    scores = {}
    for ranking, w in zip(rankings, weights):
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0) + w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="+")
    ap.add_argument("--fixed", action="store_true", help="equal weights, no filters")
    ap.add_argument("--size", type=int, default=1000)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--model", default="all-MiniLM-L6-v2")
    args = ap.parse_args()
    query = " ".join(args.query)

    chunks = load_chunks(Path(f"data/processed/chunks_{args.size}.jsonl"))
    bm25, _ = build_or_update(chunks, Path(f"data/processed/bm25_{args.size}.pkl"))
    dense = DenseIndex(args.model, args.size)
    dense.update(chunks)
    docs = load_docs()
    newest = newest_filing_per_company(docs)

    plan = build_plan(query, bm25)
    if args.fixed:
        plan.update(weights=(1.0, 1.0), companies=[], doc_types=[], periods=set(),
                    latest=False, search_text=query)
    has_filter = bool(plan["companies"] or plan["doc_types"] or plan["periods"] or plan["latest"])

    print(f"question kinds : {', '.join(plan['kinds'])}")
    print(f"search text    : {plan['search_text']}")
    if plan["rare"]:
        print(f"rare terms     : {plan['rare']}")
    print(f"weights        : BM25 {plan['weights'][0]} / dense {plan['weights'][1]}")
    print(f"filters        : companies={plan['companies'] or '-'}  doc types={plan['doc_types'] or '-'}  "
          f"periods={sorted(plan['periods']) or '-'}  latest={plan['latest']}")
    if "relationship" in plan["kinds"]:
        print("note           : relationship question, company filter off, entity retrieval not built yet")

    depth = 1000 if has_filter else 50
    start = time.perf_counter()
    bm = bm25.search(plan["search_text"], depth)
    de = dense.search(plan["search_text"], depth)
    if has_filter:
        def keep(item):
            return passes(plan, docs[chunks[item[0]]["doc_id"]], newest)
        bm = [x for x in bm if keep(x)][:50]
        de = [x for x in de if keep(x)][:50]
    ranked = weighted_rrf([bm, de], plan["weights"])
    ms = (time.perf_counter() - start) * 1000

    if not ranked:
        print("\nNo chunks match the filters. (Possible 'missing information' signal.)")
        return

    bm_rank = {c: i for i, (c, _) in enumerate(bm, 1)}
    de_rank = {c: i for i, (c, _) in enumerate(de, 1)}
    shown, hidden = collapse_near_duplicates(ranked[: args.top * 4], chunks)
    print(f"search time    : {ms:.0f} ms")
    for chunk_id, score in shown[: args.top]:
        r = chunks[chunk_id]
        d = docs[r["doc_id"]]
        print(f"\n{score:7.4f}  {chunk_id}  [{r['company']}, {r['doc_type']}, filed {r['date']}, "
              f"period {d.get('period_label')}]  (bm25 #{bm_rank.get(chunk_id, '-')}, dense #{de_rank.get(chunk_id, '-')})")
        print("   ", r["text"][:200].replace("\n", " "))
        if chunk_id in hidden:
            print(f"    (+{hidden[chunk_id]} near-identical chunk(s) hidden)")


if __name__ == "__main__":
    main()