import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import make_pipeline

DOCS = Path("data/processed/documents.jsonl")
MODEL_PATH = Path("models/doc_classifier.joblib")
EXCERPT = 3000  # use only the first 3000 characters of each document


def load_records():
    records = []
    with open(DOCS, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            text = Path(r["text_path"]).read_text(encoding="utf-8")
            r["excerpt"] = text[:EXCERPT]
            records.append(r)
    return records


def new_model():
    return make_pipeline(
        TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=50000),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )


def evaluate(records):
    companies = sorted({r["company"] for r in records if r["company"] != "General"})
    y_true, y_pred, y_base = [], [], []
    for held_out in companies:
        train = [r for r in records if r["company"] != held_out]
        test = [r for r in records if r["company"] == held_out]
        X_train = [r["excerpt"] for r in train]
        y_train = [r["doc_type"] for r in train]
        X_test = [r["excerpt"] for r in test]
        y_test = [r["doc_type"] for r in test]

        model = new_model().fit(X_train, y_train)
        pred = model.predict(X_test)
        base = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(train), 1)), y_train)
        base_pred = base.predict(np.zeros((len(test), 1)))

        print(f"held out {held_out:15s} model={accuracy_score(y_test, pred):.2f}  "
              f"baseline={accuracy_score(y_test, base_pred):.2f}  (n={len(test)})")
        y_true += y_test
        y_pred += list(pred)
        y_base += list(base_pred)

    print(f"\nOVERALL accuracy: model={accuracy_score(y_true, y_pred):.3f}  "
          f"majority baseline={accuracy_score(y_true, y_base):.3f}\n")
    print(classification_report(y_true, y_pred, zero_division=0))


_model = None


def predict_doc_type(text):
    """Used later by the app: returns (label, confidence)."""
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    probs = _model.predict_proba([text[:EXCERPT]])[0]
    i = probs.argmax()
    return _model.classes_[i], float(probs[i])


def main():
    records = load_records()
    evaluate(records)
    final = new_model().fit([r["excerpt"] for r in records], [r["doc_type"] for r in records])
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    print("Saved final model to", MODEL_PATH)


if __name__ == "__main__":
    main()