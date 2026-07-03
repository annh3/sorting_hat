"""Quick trial: small domain-adaptation corpus from Amazon Books reviews."""
import json, os, re
from collections import defaultdict
from datasets import load_dataset

TARGET_BOOKS = 5_000
MAX_REVIEWS_PER_BOOK = 6
MIN_WORDS = 30
MAX_STREAM = 1_000_000
OUT = "da_corpus_trial.jsonl"

REVIEWS = "hf://datasets/McAuley-Lab/Amazon-Reviews-2023/raw/review_categories/Books.jsonl"
META = "hf://datasets/McAuley-Lab/Amazon-Reviews-2023/raw/meta_categories/meta_Books.jsonl"
ws = re.compile(r"\s+")
clean = lambda t: ws.sub(" ", (t or "")).strip()

# pass 1: group reviews by book
by_book = defaultdict(list)
stream = load_dataset("json", data_files=REVIEWS, split="train", streaming=True)
for i, r in enumerate(stream):
    if i >= MAX_STREAM:
        break
    if i % 100_000 == 0:
        usable = sum(1 for v in by_book.values() if len(v) >= 2)
        print(f"{i:,} seen | {usable:,} usable books")
    asin = r.get("parent_asin")
    if not asin or not r.get("verified_purchase"):
        continue
    if asin not in by_book and len(by_book) >= TARGET_BOOKS:
        continue
    if len(by_book[asin]) >= MAX_REVIEWS_PER_BOOK:
        continue
    text = clean(r.get("text", ""))
    if len(text.split()) < MIN_WORDS or "http" in text:
        continue
    by_book[asin].append(
        {"rating": r.get("rating"), "title": clean(r.get("title", "")),
         "text": " ".join(text.split()[:400])})

by_book = {a: v for a, v in by_book.items() if len(v) >= 2}
print(f"pass1 done: {len(by_book):,} books")
json.dump({a: v for a, v in by_book.items()}, open("pass1_checkpoint.json", "w"))

# pass 2: attach metadata (raw line streaming — avoids Arrow schema casts)
from huggingface_hub import HfFileSystem

wanted, meta = set(by_book), {}
fs = HfFileSystem()
META_PATH = "datasets/McAuley-Lab/Amazon-Reviews-2023/raw/meta_categories/meta_Books.jsonl"

with fs.open(META_PATH, "r") as f:
    for i, line in enumerate(f):
        if i % 200_000 == 0:
            print(f"meta: {i:,} scanned | {len(meta):,} matched")
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            continue
        a = m.get("parent_asin")
        if a in wanted:
            d = m.get("description") or []
            meta[a] = {"t": clean(m.get("title", "")),
                       "d": clean(" ".join(d) if isinstance(d, list) else d)}
            if len(meta) == len(wanted):
                break
print(f"pass2 done: {len(meta):,} matched")

# write docs
n = 0
with open(OUT, "w") as f:
    for asin, revs in by_book.items():
        m = meta.get(asin)
        if not m or not m["t"]:
            continue
        parts = [m["t"]] + ([m["d"]] if m["d"] else []) + ["Reader reviews:"]
        parts += [f"[{int(r['rating'])} stars] {r['title']}\n{r['text']}" for r in revs]
        f.write(json.dumps({"text": "\n\n".join(parts)}) + "\n")
        n += 1
print(f"wrote {n:,} docs to {OUT}")
