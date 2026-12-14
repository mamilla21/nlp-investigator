import os
import subprocess
import sys
from pathlib import Path

COMPANIES = ["Tesla", "Ford", "General Motors", "Rivian", "Lucid"]
QUERIES = [
    "chief executive officer appointed",
    "joint venture partnership agreement",
    "recall",
    "tariffs impact",
    "restructuring layoffs",
    "new plant factory production",
    "competitors compete with",
    "founded headquartered history",
]

env = dict(os.environ, PYTHONIOENCODING="utf-8")
out = Path("evaluation/evidence_dump2.txt")

with open(out, "w", encoding="utf-8") as f:
    for company in COMPANIES:
        for q in QUERIES:
            print(company, q, flush=True)
            f.write(f"\n\n######## {company} | {q}\n")
            cmd = [sys.executable, "-m", "src.eval.evidence", "search", *q.split(),
                   "--company", company, "--top", "2"]
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env)
            f.write(r.stdout)
            if r.returncode != 0:
                f.write("ERROR: " + r.stderr[-300:])

print("Done. File saved:", out)