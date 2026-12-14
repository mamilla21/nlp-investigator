import json
import random
import re
import zlib
from pathlib import Path

import numpy as np

DOCS = Path("data/processed/documents.jsonl")
SIG_PATH = Path("data/processed/minhash_signatures.npz")
NUM_PERM = 128          # numbers per fingerprint
SHINGLE = 5             # words per phrase
THRESHOLD = 0.80        # similarity above this = near-duplicate
PRIME = (1 << 61) - 1

rng = np.random.RandomState(42)
A = rng.randint(1, 2**31 - 1, size=NUM_PERM).astype(np.uint64)
B = rng.randint(0, 2**31 - 1, size=NUM_PERM).astype(np.uint64)


def minhash(text):
    words = re.findall(r"\w+", text.lower())
    n = max(1, len(words) - SHINGLE + 1)
    shingles = {" ".join(words[i:i + SHINGLE]) for i in range(n)}
    hashes = np.array([zlib.crc32(s.encode()) for s in shingles], dtype=np.uint64)
    sig = np.full(NUM_PERM, np.iinfo(np.uint64).max, dtype=np.uint64)
    for start in range(0, len(hashes), 20000):
        chunk = hashes[start:start + 20000]
        vals = (A[:, None] * chunk[None, :] + B[:, None]) % PRIME
        sig = np.minimum(sig, vals.min(axis=1))
    return sig


def similarity(sig_a, sig_b):
    return float(np.mean(sig_a == sig_b))


def make_variant(text, seed):
    """Fake a near-duplicate by dropping about 5% of the lines."""
    r = random.Random(seed)
    return "\n".join(line for line in text.split("\n") if r.random() > 0.05)


def main():
    docs = []
    with open(DOCS, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            docs.append((r["doc_id"], Path(r["text_path"])))

    sigs = {}
    if SIG_PATH.exists():
        saved = np.load(SIG_PATH)
        sigs = {k: saved[k] for k in saved.files}

    new = 0
    for doc_id, path in docs:
        if doc_id not in sigs:  # incremental: only fingerprint new documents
            sigs[doc_id] = minhash(path.read_text(encoding="utf-8"))
            new += 1
    np.savez(SIG_PATH, **sigs)
    print(f"Fingerprinted {new} new documents ({len(sigs)} total)\n")

    ids = list(sigs)
    pairs = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            pairs.append((similarity(sigs[ids[i]], sigs[ids[j]]), ids[i], ids[j]))
    pairs.sort(reverse=True)

    print("Most similar pairs in the real corpus:")
    for s, a, b in pairs[:10]:
        print(f"  {s:.2f}  {a}  <->  {b}")
    flagged = [p for p in pairs if p[0] >= THRESHOLD]
    print(f"\nPairs at or above {THRESHOLD}: {len(flagged)}")

    print("\nSelf-test: 10 documents with about 5% of lines removed")
    sample = docs[::6][:10]
    detected = 0
    for k, (doc_id, path) in enumerate(sample):
        variant_sig = minhash(make_variant(path.read_text(encoding="utf-8"), k))
        s = similarity(sigs[doc_id], variant_sig)
        detected += s >= THRESHOLD
        print(f"  {s:.2f}  {doc_id}")
    print(f"Detected {detected} of {len(sample)} as near-duplicates")


if __name__ == "__main__":
    main()