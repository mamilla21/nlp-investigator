import csv, hashlib, re, time
from datetime import datetime, timezone
from pathlib import Path
import requests

# CHANGE THIS to your real name and email. The SEC requires it.
USER_AGENT = "Akash Mamilla aakash.mamilla@gmail.com"

COMPANIES = {
    "Tesla": "1318605",
    "Ford": "37996",
    "General Motors": "1467858",
    "Rivian": "1874178",
    "Lucid": "1811210",
}
LIMITS = {"10-K": 2, "10-Q": 4, "8-K": 6}   # how many of each form per company
MIN_DATE = "2024-01-01"
RAW = Path("data/raw/sec")
MANIFEST = Path("data/raw/manifest.csv")

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})


def get(url):
    time.sleep(0.25)  # stay under the SEC limit of 10 requests per second
    r = session.get(url, timeout=30)
    r.raise_for_status()
    return r


def find_exhibit(cik, acc_nodash):
    """Earnings press releases are stored as exhibit 99 inside an 8-K."""
    idx = get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/index.json").json()
    for item in idx["directory"]["item"]:
        name = item["name"].lower()
        if re.search(r"ex-?99", name) and name.endswith((".htm", ".html")):
            return item["name"]
    return None


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for company, cik in COMPANIES.items():
        sub = get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json").json()
        print(f"\n{company}: SEC says the name is '{sub['name']}'")  # check this matches!
        recent = sub["filings"]["recent"]
        counts = {k: 0 for k in LIMITS}
        out_dir = RAW / company.replace(" ", "_")
        out_dir.mkdir(exist_ok=True)

        for i, form in enumerate(recent["form"]):
            date = recent["filingDate"][i]
            if form not in LIMITS or counts[form] >= LIMITS[form] or date < MIN_DATE:
                continue
            acc = recent["accessionNumber"][i]
            acc_nodash = acc.replace("-", "")
            doc = recent["primaryDocument"][i]
            if form == "8-K":
                doc = find_exhibit(cik, acc_nodash)
                if doc is None:
                    continue  # this 8-K has no press release, skip it
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{doc}"
            path = out_dir / f"{form}_{date}_{acc_nodash}.htm"
            if not path.exists():  # makes re-running safe (incremental)
                content = get(url).content
                path.write_bytes(content)
                print(f"  saved {path.name}")
            else:
                content = path.read_bytes()
            counts[form] += 1
            rows.append({
                "doc_id": path.stem, "company": company, "source": "SEC EDGAR",
                "form": form, "filing_date": date, "url": url, "path": str(path),
                "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content),
                "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })

    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nDone. {len(rows)} documents. Manifest: {MANIFEST}")


if __name__ == "__main__":
    main()