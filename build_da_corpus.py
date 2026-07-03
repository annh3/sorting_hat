"""
Build a domain-adaptation corpus from Amazon Reviews 2023 (Books).

Output: sharded JSONL files of {"text": ...} documents, where each document is
    book title + description + a handful of that book's reviews.
This gives the LM co-occurrence structure between books and how readers talk
about them, which is the point of the Stage 0 pass. Plain {"text": ...} JSONL
is deliberately trainer-agnostic — point tinker at it as unmasked LM data.

Two passes:
  1. Stream reviews (20GB, streamed not downloaded), filter for substance,
     group up to MAX_REVIEWS_PER_BOOK per parent_asin, until TARGET_BOOKS.
  2. Stream metadata once to attach title/description, then write shards.

Run:  python build_da_corpus.py
"""

import json
import os
import re
from collections import defaultdict

from datasets import load_dataset

# ----------------------------- knobs -----------------------------------
TARGET_BOOKS = 100_000        # distinct books to collect (memory scales with this)
MAX_REVIEWS_PER_BOOK = 8      # reviews kept per book
MIN_REVIEW_WORDS = 30         # drop "great book fast shipping"
MAX_REVIEW_WORDS = 600        # truncate rambles (word-level)
REQUIRE_VERIFIED = True
MAX_STREAM_REVIEWS = 20_000_000   # safety cap on pass 1
OUT_DIR = "da_corpus"
SHARD_SIZE = 10_000           # docs per output shard
# ------------------------------------------------------------------------

REVIEWS_URI = "hf://datasets/McAuley-Lab/Amazon-Reviews-2023/raw/review_categories/Books.jsonl"
META_URI = "hf://datasets/McAuley-Lab/Amazon-Reviews-2023/raw/meta_categories/meta_Books.jsonl"

_ws = re.compile(r"\s+")


def clean(text: str) -> str:
    return _ws.sub(" ", (text or "")).strip()


def keep_review(r: dict) -> bool:
    if REQUIRE_VERIFIED and not r.get("verified_purchase", False):
        return False
    words = clean(r.get("text", "")).split()
    if len(words) < MIN_REVIEW_WORDS:
        return False
    # crude spam/format filters
    text = " ".join(words).lower()
    if text.count("http") > 0:
        return False
    return True


def truncate_words(text: str, n: int) -> str:
    words = text.split()
    return " ".join(words[:n]) + (" ..." if len(words) > n else "")


def pass1_collect_reviews():
    """Stream reviews, group by parent_asin."""
    stream = load_dataset(
        "json", data_files=REVIEWS_URI, split="train", streaming=True
    )
    by_book = defaultdict(list)
    full_books = 0
    seen = 0

    for r in stream:
        seen += 1
        if seen % 500_000 == 0:
            print(f"  pass1: {seen:,} reviews seen | "
                  f"{len(by_book):,} books started | {full_books:,} full")
        if seen >= MAX_STREAM_REVIEWS or full_books >= TARGET_BOOKS:
            break

        asin = r.get("parent_asin")
        if not asin:
            continue
        bucket = by_book.get(asin)
        if bucket is not None and len(bucket) >= MAX_REVIEWS_PER_BOOK:
            continue
        # only start new books while under target (existing ones keep filling)
        if bucket is None and len(by_book) >= TARGET_BOOKS * 2:
            continue
        if not keep_review(r):
            continue

        by_book[asin].append({
            "rating": r.get("rating"),
            "title": clean(r.get("title", "")),
            "text": truncate_words(clean(r.get("text", "")), MAX_REVIEW_WORDS),
        })
        if len(by_book[asin]) == MAX_REVIEWS_PER_BOOK:
            full_books += 1

    # keep books with at least 2 substantive reviews
    by_book = {a: revs for a, revs in by_book.items() if len(revs) >= 2}
    print(f"pass1 done: {len(by_book):,} books with >=2 reviews "
          f"(from {seen:,} reviews streamed)")
    return by_book


def pass2_attach_meta(by_book: dict):
    """Stream metadata once, keep title/description for collected books."""
    stream = load_dataset(
        "json", data_files=META_URI, split="train", streaming=True
    )
    wanted = set(by_book)
    meta = {}
    seen = 0
    for item in stream:
        seen += 1
        if seen % 500_000 == 0:
            print(f"  pass2: {seen:,} items scanned | {len(meta):,} matched")
        asin = item.get("parent_asin")
        if asin in wanted:
            desc = item.get("description") or []
            if isinstance(desc, list):
                desc = " ".join(d for d in desc if d)
            meta[asin] = {
                "book_title": clean(item.get("title", "")),
                "description": clean(desc),
            }
            if len(meta) == len(wanted):
                break
    print(f"pass2 done: matched metadata for {len(meta):,}/{len(wanted):,} books")
    return meta


def format_doc(m: dict, reviews: list) -> str:
    parts = [m["book_title"]]
    if m["description"]:
        parts.append(m["description"])
    parts.append("Reader reviews:")
    for r in reviews:
        stars = int(r["rating"]) if r["rating"] else "?"
        head = f"[{stars} stars] {r['title']}".strip()
        parts.append(f"{head}\n{r['text']}")
    return "\n\n".join(parts)


def write_shards(by_book: dict, meta: dict):
    os.makedirs(OUT_DIR, exist_ok=True)
    shard, n_docs, n_shards = [], 0, 0

    def flush():
        nonlocal shard, n_shards
        if not shard:
            return
        path = os.path.join(OUT_DIR, f"shard_{n_shards:05d}.jsonl")
        with open(path, "w") as f:
            for doc in shard:
                f.write(json.dumps({"text": doc}) + "\n")
        n_shards += 1
        shard = []

    for asin, reviews in by_book.items():
        m = meta.get(asin)
        if not m or not m["book_title"]:
            continue
        shard.append(format_doc(m, reviews))
        n_docs += 1
        if len(shard) >= SHARD_SIZE:
            flush()
    flush()
    print(f"wrote {n_docs:,} docs across {n_shards} shards in {OUT_DIR}/")


if __name__ == "__main__":
    books = pass1_collect_reviews()
    metadata = pass2_attach_meta(books)
    write_shards(books, metadata)
