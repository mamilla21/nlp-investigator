"""Fine-tune the NLI model on table-claim pairs built from the corpus; compare with the pretrained baseline.
python -m src.nlu.finetune
"""
import hashlib, json, random, re
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE = "cross-encoder/nli-MiniLM2-L6-H768"
OUT = Path("models/nli_finetuned")
CHUNKS = Path("data/processed/chunks_1000.jsonl")
NUM_RE = re.compile(r"[\(\$]?\d[\d,]*(\.\d+)?%?\)?")
random.seed(13)


def fake(n):
    v = float(n.replace(",", ""))
    f = abs(v * random.choice([0.5, 0.8, 0.9, 1.1, 1.2, 1.5, 2.0]) + random.choice([-3, -1, 1, 3]))
    if "." in n:
        s = f"{f:,.{len(n.split('.')[1])}f}"
    else:
        s = f"{round(f):,}" if "," in n else str(round(f))
    return s


def make_pairs():
    by_doc = defaultdict(list)
    for l in open(CHUNKS, encoding="utf-8"):
        c = json.loads(l)
        rows = []
        for line in c["text"].splitlines():
            cells = [x.strip() for x in line.split("|")]
            if len(cells) < 3:
                continue
            label = cells[0]
            nums = [x.strip("()$%") for x in cells[1:] if NUM_RE.fullmatch(x)]
            if 3 <= len(label) <= 60 and re.search(r"[A-Za-z]{3}", label) and len(nums) >= 2:
                rows.append((label, nums, line[:200]))
        random.shuffle(rows)
        for i, (label, nums, line) in enumerate(rows[:2]):
            n = random.choice(nums)
            others = [r[0] for r in rows if r[0] != label]
            by_doc[c["doc_id"]].append(("entail", line, f"{label} was {n}."))
            f = fake(n)
            if f not in nums:
                by_doc[c["doc_id"]].append(("contra", line, f"{label} was {f}."))
            if others:
                by_doc[c["doc_id"]].append(("neutral", line, f"{random.choice(others)} was {n}."))
    train, ev = [], []
    for d, ps in by_doc.items():
        (ev if int(hashlib.sha1(d.encode()).hexdigest(), 16) % 5 == 0 else train).extend(ps)
    return train, ev


def balance(ps, cap):
    groups = defaultdict(list)
    for p in ps:
        groups[p[0]].append(p)
    k = min(cap, min(len(g) for g in groups.values()))
    out = []
    for g in groups.values():
        random.shuffle(g)
        out += g[:k]
    random.shuffle(out)
    return out


def batches(ps, size):
    for i in range(0, len(ps), size):
        yield ps[i:i + size]


def encode(tok, batch, l2i):
    enc = tok([p for _, p, _ in batch], [h for _, _, h in batch], truncation=True, max_length=128,
              padding=True, return_tensors="pt")
    y = torch.tensor([l2i[{"entail": "entailment", "contra": "contradiction", "neutral": "neutral"}[k]]
                      for k, _, _ in batch])
    return enc, y


@torch.no_grad()
def evaluate(model, tok, ps, l2i):
    model.eval()
    ok, tot = 0, defaultdict(lambda: [0, 0])
    for b in batches(ps, 32):
        enc, y = encode(tok, b, l2i)
        pred = model(**enc).logits.argmax(-1)
        for (k, _, _), p, t in zip(b, pred, y):
            tot[k][1] += 1
            tot[k][0] += int(p == t)
            ok += int(p == t)
    return ok / len(ps), {k: round(v[0] / v[1], 3) for k, v in tot.items()}


def main():
    train, ev = make_pairs()
    train, ev = balance(train, 1500), balance(ev, 250)
    print(f"train pairs {len(train)}, eval pairs {len(ev)} (split by document)")
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE)
    l2i = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    base_acc, base_cls = evaluate(model, tok, ev, l2i)
    print("BASELINE (pretrained) accuracy:", round(base_acc, 3), base_cls)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    for epoch in range(2):
        model.train()
        random.shuffle(train)
        for i, b in enumerate(batches(train, 16)):
            enc, y = encode(tok, b, l2i)
            loss = torch.nn.functional.cross_entropy(model(**enc).logits, y)
            loss.backward(); opt.step(); opt.zero_grad()
            if i % 20 == 0:
                print(f"epoch {epoch + 1} step {i} loss {loss.item():.3f}", flush=True)
    ft_acc, ft_cls = evaluate(model, tok, ev, l2i)
    print("FINE-TUNED accuracy:", round(ft_acc, 3), ft_cls)
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT); tok.save_pretrained(OUT)
    Path("evaluation/results").mkdir(parents=True, exist_ok=True)
    json.dump({"train_pairs": len(train), "eval_pairs": len(ev), "baseline_acc": base_acc, "baseline_per_class": base_cls,
               "finetuned_acc": ft_acc, "finetuned_per_class": ft_cls},
              open("evaluation/results/finetune.json", "w"), indent=2)


if __name__ == "__main__":
    main()