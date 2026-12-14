import csv
P = "evaluation/ner_to_label.csv"
rows = list(csv.DictReader(open(P, encoding="utf-8")))
fields = list(rows[0].keys())
n = 0
for r in rows:
    if r["gold"].strip():
        continue
    print("=" * 70)
    print(r["sentence"])
    a = input("entities like ORG:Tesla; PER:Elon Musk; LOC:Austin   (- = none, Enter = skip, q = quit) > ").strip()
    if a.lower() == "q":
        break
    if a == "":
        continue
    r["gold"] = "NONE" if a == "-" else a
    n += 1
    if n >= 20:
        break
with open(P, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print("labelled", n)
