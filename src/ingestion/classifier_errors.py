from src.ingestion.classifier import load_records, new_model

records = load_records()
companies = sorted({r["company"] for r in records if r["company"] != "General"})

for held_out in companies:
    train = [r for r in records if r["company"] != held_out]
    test = [r for r in records if r["company"] == held_out]
    model = new_model().fit([r["excerpt"] for r in train], [r["doc_type"] for r in train])
    X_test = [r["excerpt"] for r in test]
    preds = model.predict(X_test)
    conf = model.predict_proba(X_test).max(axis=1)
    for r, pred, c in zip(test, preds, conf):
        if pred != r["doc_type"]:
            print(f"{r['doc_id']}: true={r['doc_type']} predicted={pred} (confidence {c:.2f})")
            print("    ", r["excerpt"][:150].replace("\n", " "))