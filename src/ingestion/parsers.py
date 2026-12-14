import json
import re
from pathlib import Path

import pymupdf
from bs4 import BeautifulSoup
import warnings
from bs4 import XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

def clean_text(text):
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_html(path):
    soup = BeautifulSoup(Path(path).read_bytes(), "lxml")

    # remove code, styles and the hidden XBRL data block
    for tag in soup(["script", "style", "ix:header"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        tag.decompose()

    # turn each table into lines like: label | value | value
    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            cleaned = []
            for c in cells:
                if not c or c == "$":
                    continue
                if c in (")", "%", ")%") and cleaned:
                    cleaned[-1] += c
                    continue
                cleaned.append(c)
            if cleaned:
                rows.append(" | ".join(cleaned))
        table.replace_with("\n" + "\n".join(rows) + "\n")

    # keep paragraph breaks
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for tag in soup.find_all(["p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6"]):
        tag.insert_before("\n")
        tag.insert_after("\n")

    return clean_text(soup.get_text(""))


def parse_json(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return clean_text(data["text"])


def parse_pdf(path):
    with pymupdf.open(path) as doc:
        pages = [page.get_text() for page in doc]
    return clean_text("\n\n".join(pages))


def parse_file(path):
    suffix = Path(path).suffix.lower()
    if suffix in (".htm", ".html"):
        return parse_html(path)
    if suffix == ".json":
        return parse_json(path)
    if suffix == ".pdf":
        return parse_pdf(path)
    raise ValueError(f"Unsupported file type: {suffix}")


if __name__ == "__main__":
    samples = [
        next(Path("data/raw/sec").rglob("8-K_*.htm"), None),
        next(Path("data/raw/sec").rglob("10-K_*.htm"), None),
        next(Path("data/raw/wiki").glob("*.json"), None),
        next(Path("data/raw/pdf").glob("*.pdf"), None),
    ]
    for p in samples:
        if p is None:
            print("=" * 70, "\n(no file found for one format yet)")
            continue
        text = parse_file(p)
        print("=" * 70)
        print(p.name, "|", len(text), "characters")
        print(text[:500])