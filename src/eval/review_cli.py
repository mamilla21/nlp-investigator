import json, shutil
from pathlib import Path

Q = Path("evaluation/queries.jsonl")


def norm(s):
    return " ".join(s.split())


docs = {}
for l in open("data/processed/documents.jsonl", encoding="utf-8"):
    d = json.loads(l)
    docs[d["doc_id"]] = d
qs = [json.loads(l) for l in open(Q, encoding="utf-8")]
shutil.copy(Q, "evaluation/queries.jsonl.bak")


def save():
    with open(Q, "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")


def context(g):
    t = norm(Path(docs[g["doc_id"]]["text_path"]).read_text(encoding="utf-8", errors="ignore"))
    quote = norm(g["quote"])
    i = t.lower().find(quote.lower())
    return t[max(0, i - 500): i + len(quote) + 200] if i >= 0 else "QUOTE NOT FOUND IN DOCUMENT"


todo = [q for q in qs if q["answerable"] and q["gold_evidence"] and not q.get("verified")]
print(len(todo), "questions to check. Press q to stop any time; progress is saved.")
for n, q in enumerate(todo, 1):
    print("=" * 80)
    print(f"[{n}/{len(todo)}] {q['id']} ({q['type']})")
    print("QUESTION:", q["question"])
    print("ANSWER:  ", q["answer"])
    for g in q["gold_evidence"]:
        print("-- source:", g["doc_id"])
        print(context(g))
    a = input("Does the source text clearly prove the answer? y = yes, n = no, s = not sure/skip, q = quit > ").strip().lower()
    if a == "q":
        break
    if a == "y":
        q["verified"] = True
        save()
    elif a == "n":
        q["verified"] = False
        q["review_note"] = "marked wrong by human"
        save()
print("verified by a human:", sum(bool(x.get("verified")) for x in qs), "of", len(qs))
