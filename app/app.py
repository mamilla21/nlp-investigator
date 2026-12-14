import csv, json, os, re, subprocess, sys, time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import pandas as pd
import streamlit as st
from src.nlu.investigate import Investigator

st.set_page_config(page_title="Multi-document investigator", layout="wide")
st.title("Multi-document investigation system")
st.caption("EV makers: Tesla, Ford, General Motors, Rivian, Lucid. SEC filings, Wikipedia articles and PDFs.")


@st.cache_resource(show_spinner="Loading models and indexes (first time takes about 30 s)...")
def get_inv():
    return Investigator()


STATUS = {
    "supported": ("success", "SUPPORTED: the retrieved evidence covers the question."),
    "inference": ("info", "INFERENCE: the answer combines several sources or time points."),
    "conflicting_evidence": ("error", "CONFLICTING EVIDENCE: sources really contradict each other."),
    "missing_information": ("warning", "MISSING INFORMATION: the corpus cannot answer this. The system abstains."),
    "uncertain": ("warning", "UNCERTAIN: evidence covers only part of the question."),
}
BENIGN = {"entity_difference", "unit_difference", "period_difference"}

tab_ask, tab_cmp, tab_up, tab_docs = st.tabs(["Ask", "Compare retrieval", "Upload", "Corpus"])

with tab_ask:
    q = st.text_input("Question", "Compare Tesla and Ford net income in Q3 2026", key="q_ask")
    if st.button("Investigate") and q:
        inv = get_inv()
        t = time.time()
        r = inv.investigate(q)
        ms = (time.time() - t) * 1000
        kind, text = STATUS[r["status"]]
        getattr(st, kind)(f"{text}  (confidence {r['confidence']}, {ms:.0f} ms)")
        st.write("**Reasons:**", "; ".join(r["reasons"]))
        st.write("**Search plan:**", r["steps"], "-", r["kind"])
        if r["evidence"]:
            st.subheader("Evidence")
            st.dataframe(pd.DataFrame([{"company": e["company"], "date": e["date"], "period": e["period"],
                                        "document": e["doc_id"], "chunk": e["chunk_id"], "sentence": e["sentence"]}
                                       for e in r["evidence"]]), use_container_width=True)
        st.subheader("Contradiction check between sources")
        if not r["conflicts"]:
            st.write("No contradicting pairs found.")
        for c in r["conflicts"]:
            tag = "not a real contradiction" if c["label"] in BENIGN or c["label"].startswith("temporal") else "REAL CONFLICT"
            st.markdown(f"**{c['label']}** ({tag}, NLI contradiction prob {c['contradiction_prob']})")
            st.text(f"A [{c['a']['company']} {c['a']['date']}]: {c['a']['sentence']}\n"
                    f"B [{c['b']['company']} {c['b']['date']}]: {c['b']['sentence']}")

with tab_cmp:
    q2 = st.text_input("Question", "Who is the chief financial officer of Ford?", key="q_cmp")
    k = st.slider("Results per method", 3, 10, 5)
    if st.button("Compare") and q2:
        inv = get_inv()
        cols = st.columns(4)
        for col, mode in zip(cols, ["bm25", "dense", "hybrid", "router"]):
            t = time.time()
            res = inv.engine.search(q2, mode, top_k=k)
            col.subheader(mode)
            col.caption(f"{(time.time() - t) * 1000:.0f} ms")
            for cid, score in res:
                ch = inv.chunks[cid]
                col.markdown(f"**{cid}**  \n{ch['company']}, {ch['doc_type']}, {ch['date']}, score {score:.3f}")
                col.text(ch["text"][:250])

with tab_up:
    st.write("Add a PDF. It is parsed, chunked and added to the BM25 and dense indexes without rebuilding everything.")
    up = st.file_uploader("PDF file", type=["pdf"])
    comp = st.selectbox("Company", ["Tesla", "Ford", "General Motors", "Rivian", "Lucid"])
    if up and st.button("Add to corpus"):
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", up.name)
        (ROOT / "data/raw/pdf").mkdir(parents=True, exist_ok=True)
        (ROOT / "data/raw/pdf" / name).write_bytes(up.getbuffer())
        p = ROOT / "data/raw/pdf_sources.csv"
        if not p.exists():
            p.write_text("filename,company,date,url\n", encoding="utf-8")
        if not p.read_bytes().endswith(b"\n"):
            with open(p, "a", encoding="utf-8") as f:
                f.write("\n")
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"{name},{comp},{date.today().isoformat()},uploaded by user\n")
        steps = [["-m", "src.ingestion.build_corpus"], ["-m", "src.ingestion.chunker"],
                 ["-m", "src.retrieval.bm25", "warmup"], ["-m", "src.retrieval.dense", "warmup"]]
        with st.spinner("Indexing..."):
            for s in steps:
                out = subprocess.run([sys.executable] + s, capture_output=True, text=True, cwd=ROOT)
                st.text((out.stdout + out.stderr)[-300:])
        st.cache_resource.clear()
        st.success("Added. Search for it in the other tabs.")

with tab_docs:
    docs = pd.DataFrame([json.loads(l) for l in open(ROOT / "data/processed/documents.jsonl", encoding="utf-8")])
    cols = [c for c in ["doc_id", "company", "doc_type", "doc_format", "date", "period_label", "n_chars", "source"] if c in docs]
    st.write(f"{len(docs)} documents")
    st.dataframe(docs[cols], use_container_width=True)
    tp = ROOT / "data/processed/triples.jsonl"
    if tp.exists():
        tr = pd.DataFrame([json.loads(l) for l in open(tp, encoding="utf-8")])
        tr["rel"] = tr["relation"].str.split(":").str[0]
        st.subheader("Extracted relations")
        sel = st.multiselect("Relation type", sorted(tr["rel"].unique()), default=["role"])
        st.dataframe(tr[tr["rel"].isin(sel)][["subject", "relation", "object", "company", "date", "doc_id", "sentence"]],
                     use_container_width=True)