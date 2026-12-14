import argparse
import json
import re
from pathlib import Path

DOCS = Path("data/processed/documents.jsonl")


def split_long(line, size):
    """Split a very long paragraph at sentence ends."""
    if len(line) <= size:
        return [line]
    parts, current = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", line):
        while len(sent) > size:  # one giant sentence: cut it hard
            if current:
                parts.append(current)
                current = ""
            parts.append(sent[:size])
            sent = sent[size:]
        if current and len(current) + len(sent) + 1 > size:
            parts.append(current)
            current = sent
        else:
            current = (current + " " + sent).strip()
    if current:
        parts.append(current)
    return parts


def chunk_text(text, size, overlap):
    pieces = []
    for line in text.split("\n"):
        line = line.strip()
        if line:
            pieces.extend(split_long(line, size))

    chunks, current, length = [], [], 0
    for piece in pieces:
        if current and length + len(piece) + 1 > size:
            chunks.append("\n".join(current))
            tail, tail_len = [], 0  # keep the last pieces as overlap
            for p in reversed(current):
                if tail_len + len(p) > overlap:
                    break
                tail.insert(0, p)
                tail_len += len(p) + 1
            current, length = tail, tail_len
        current.append(piece)
        length += len(piece) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=1000)
    ap.add_argument("--overlap", type=int, default=150)
    args = ap.parse_args()
    out_path = Path(f"data/processed/chunks_{args.size}.jsonl")

    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                done.add(json.loads(line)["doc_id"])

    n_docs = 0
    with open(DOCS, encoding="utf-8") as f, open(out_path, "a", encoding="utf-8") as out:
        for line in f:
            doc = json.loads(line)
            if doc["doc_id"] in done:
                continue  # incremental: skip documents already chunked
            text = Path(doc["text_path"]).read_text(encoding="utf-8")
            for k, chunk in enumerate(chunk_text(text, args.size, args.overlap)):
                rec = {
                    "chunk_id": f"{doc['doc_id']}::{k:04d}",
                    "doc_id": doc["doc_id"], "chunk_index": k,
                    "company": doc["company"], "doc_type": doc["doc_type"],
                    "date": doc["date"], "source": doc["source"], "text": chunk,
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_docs += 1

    lengths = []
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            lengths.append(len(json.loads(line)["text"]))
    print(f"Chunked {n_docs} new documents into {out_path}")
    print(f"Total chunks: {len(lengths)}")
    print(f"Average length: {sum(lengths) / len(lengths):.0f} chars, longest: {max(lengths)}")


if __name__ == "__main__":
    main()