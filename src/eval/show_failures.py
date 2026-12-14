import csv
import json

questions = {}
with open("evaluation/queries.jsonl", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            q = json.loads(line)
            questions[q["id"]] = q

with open("evaluation/results/retrieval_per_query_dev.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["mode"] == "router" and float(row["recall@10"]) < 1:
            print(row["id"], row["type"], "first ranks:", row["first_ranks"])
            print("   ", questions[row["id"]]["question"])