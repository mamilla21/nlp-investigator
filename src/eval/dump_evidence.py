import os
import subprocess
import sys
from pathlib import Path

COMPANIES = ["Tesla", "Ford", "General Motors", "Rivian", "Lucid"]
PERIODS = ["Q3 2026", "FY2025"]
METRICS = [
    "total revenues",
    "net income loss",
    "gross profit",
    "cash and cash equivalents",
    "capital expenditures",
    "research and development",
]

env = dict(os.environ, PYTHONIOENCODING="utf-8")
out = Path("evaluation/evidence_dump.txt")

with open(out, "w", encoding="utf-8") as f:
    for company in COMPANIES:
        for period in PERIODS:
            for metric in METRICS:
                print(company, period, metric, flush=True)
                f.write(f"\n\n######## {company} | {period} | {metric}\n")
                cmd = [sys.executable, "-m", "src.eval.evidence", "search", *metric.split(),
                       "--company", company, "--period", period, "--top", "2"]
                r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env)
                f.write(r.stdout)
                if r.returncode != 0:
                    f.write("ERROR: " + r.stderr[-300:])

print("Done. File saved:", out)