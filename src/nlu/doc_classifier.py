"""Third transformer task: document-type classification.
Baseline: TF-IDF + logistic regression. Transformer: MiniLM embeddings + logistic regression.
Evaluation: leave-one-company-out. python -m src.nlu.doc_classifier
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline

docs = [json.loads(l) for l in open("data/processed/documents.jsonl", encoding="utf-8")]


def label(d):
    return "background_article" if d["doc_type"] in ("encyclopedia_article", "background_article") else d["doc_type"]


texts = [Path(d["text_path"]).read_text(encoding="utf-8", errors="ignore")[:3000] for d in docs]
y = np.array([label(d) for d in docs])
groups = np.array([d["company"] for d in docs])
print("classes:", dict(Counter(y)))

emb = SentenceTransformer("all-MiniLM-L6-v2").encode(texts, normalize_embeddings=True, batch_size=16)

results = {}
for name in ("tfidf_baseline", "minilm_embeddings"):
    pred = np.empty(len(y), dtype=object)
    for tr, te in LeaveOneGroupOut().split(texts, y, groups):
        if name == "tfidf_baseline":
            m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True),
                              LogisticRegression(max_iter=2000))
            m.fit([texts[i] for i in tr], y[tr])
            pred[te] = m.predict([texts[i] for i in te])
        else:
            m = LogisticRegression(max_iter=2000)
            m.fit(emb[tr], y[tr])
            pred[te] = m.predict(emb[te])
    acc, f1 = accuracy_score(y, pred), f1_score(y, pred, average="macro")
    wrong = [(docs[i]["doc_id"], y[i], pred[i]) for i in range(len(y)) if y[i] != pred[i]]
    results[name] = {"accuracy": round(acc, 3), "macro_f1": round(f1, 3), "errors": len(wrong)}
    print(f"{name}: accuracy {acc:.3f} macro-F1 {f1:.3f}, {len(wrong)} errors")
    for w in wrong[:10]:
        print("   wrong:", w)

Path("evaluation/results").mkdir(parents=True, exist_ok=True)
json.dump(results, open("evaluation/results/doc_classifier.json", "w"), indent=2)
