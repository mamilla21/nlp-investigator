import csv, json
import time
from datetime import datetime, timezone
from pathlib import Path
import requests

USER_AGENT = "Akash Mamilla aakash.mamilla@gmail.com"  
TITLES = [
    "Tesla, Inc.", "Ford Motor Company", "General Motors", "Rivian",
    "Lucid Motors", "Lucid Air", "Rivian R1T", "Ford F-150 Lightning",
    "Electric vehicle", "Tesla Cybertruck",
]
OUT = Path("data/raw/wiki")
OUT.mkdir(parents=True, exist_ok=True)
API = "https://en.wikipedia.org/w/api.php"

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})

rows = []
for title in TITLES:
    params = {
        "action": "query", "format": "json", "prop": "extracts|revisions",
        "explaintext": 1, "redirects": 1, "titles": title, "rvprop": "ids|timestamp",
    }
    data = session.get(API, params=params, timeout=30).json()
    page = next(iter(data["query"]["pages"].values()))
    if "missing" in page:
        print("MISSING:", title)
        continue
    rev = page["revisions"][0]
    doc = {
        "title": page["title"], "pageid": page["pageid"],
        "revision_id": rev["revid"], "revision_time": rev["timestamp"],
        "url": f"https://en.wikipedia.org/?curid={page['pageid']}",
        "license": "CC BY-SA 4.0", "text": page["extract"],
    }
    name = "".join(c if c.isalnum() else "_" for c in page["title"])
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    rows.append({"doc_id": name, "source": "Wikipedia", "url": doc["url"],
                 "revision_id": rev["revid"], "path": str(path),
                 "chars": len(doc["text"]),
                 "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print(f"saved {path.name} ({len(doc['text'])} characters)")
    time.sleep(1)

with open("data/raw/manifest_wiki.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)