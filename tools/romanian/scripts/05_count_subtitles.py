"""Word frequencies from the Romanian OpenSubtitles corpus (OPUS v2024, monolingual), with cleaning.

Cleaning:
  1. Unicode NFC + cedilla -> comma-below (ş ţ -> ș ț), lowercase.
  2. Duplicate-subtitle removal. The corpus has no document boundaries and the same film often appears
     several times (different uploads). Lines are grouped into segments using content-defined anchors
     (a hash of the last K lines that is 0 mod M). A segment is skipped if its closing anchor was seen
     before -> repeated blocks of dialogue are counted once, while short frequent lines ("Da.") that
     recur in different contexts still count.
  3. Diacritic-less text removal. Many Romanian subtitles are typed without diacritics (si, sa, tara),
     which would split counts between "și" and "si". Segments with >=150 letters and zero Romanian
     diacritics are skipped, and so are segments containing a stripped marker (si, daca, asa, ...),
     which catches subtitles with only partial diacritics.
Tokens: maximal runs of Romanian letters (hyphenated clitics like "într-o", "mi-e" split at '-').

Usage: python -I 05_count_subtitles.py <ro.txt.gz> <out_tsv> [--workers 8]
Output: word \t count \t per_million, sorted by count; plus <out_tsv>.stats.json
"""
import argparse
import gzip
import hashlib
import json
import re
import time
from collections import Counter
from multiprocessing import Pool

CEDILLA_FIX = str.maketrans({"ş": "ș", "ţ": "ț", "Ş": "Ș", "Ţ": "Ț", "ã": "ă", "Ã": "Ă"})
TOKEN_RE = re.compile(r"[a-zăâîșț]+")
DIACRITICS = set("ăâîșț")
K, M = 4, 12          # anchor window (lines) and modulus (mean segment ~12 lines)
MIN_LETTERS_FOR_DIACRITIC_CHECK = 150
# Diacritic-stripped spellings of very frequent words that are (practically) never real words themselves.
STRIPPED_MARKERS = {"si", "daca", "asa", "inca", "dupa", "fara", "pana", "cand", "intr", "dintr"}


def count_batch(lines):
    c = Counter()
    for line in lines:
        c.update(TOKEN_RE.findall(line))
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-lines", type=int, default=0, help="for testing")
    a = ap.parse_args()

    stats = Counter()
    seen = set()
    window = []
    segment = []
    batch, pending = [], []
    total = Counter()
    t0 = time.time()

    def flush_segment(anchor_is_new):
        text_letters = sum(len(l) for l in segment)
        has_dia = any(ch in DIACRITICS for l in segment for ch in l)
        stats["segments"] += 1
        stats["lines"] += len(segment)
        if not anchor_is_new:
            stats["segments_duplicate"] += 1
            stats["lines_duplicate"] += len(segment)
            return
        if text_letters >= MIN_LETTERS_FOR_DIACRITIC_CHECK and not has_dia:
            stats["segments_no_diacritics"] += 1
            stats["lines_no_diacritics"] += len(segment)
            return
        if any(t in STRIPPED_MARKERS for l in segment for t in TOKEN_RE.findall(l)):
            stats["segments_stripped_markers"] += 1
            stats["lines_stripped_markers"] += len(segment)
            return
        stats["lines_kept"] += len(segment)
        batch.extend(segment)

    with Pool(a.workers) as pool, gzip.open(a.corpus, "rt", encoding="utf-8", errors="replace") as f:
        for n, raw in enumerate(f):
            if a.max_lines and n >= a.max_lines:
                break
            line = raw.translate(CEDILLA_FIX).lower().strip()
            segment.append(line)
            window.append(line)
            if len(window) > K:
                window.pop(0)
            h = int.from_bytes(hashlib.blake2b("\n".join(window).encode(), digest_size=8).digest(), "little")
            if len(window) == K and h % M == 0:
                is_new = h not in seen
                seen.add(h)
                flush_segment(is_new)
                segment = []
            if len(batch) >= 200_000:
                pending.append(pool.apply_async(count_batch, (batch,)))
                batch = []
                while len(pending) > a.workers * 2:
                    total.update(pending.pop(0).get())
            if n % 20_000_000 == 0 and n:
                print(f"{n / 1e6:.0f}M lines, {time.time() - t0:.0f}s, anchors {len(seen) / 1e6:.1f}M", flush=True)
        flush_segment(True)
        if batch:
            pending.append(pool.apply_async(count_batch, (batch,)))
        for p in pending:
            total.update(p.get())

    n_tokens = sum(total.values())
    with open(a.out, "w", encoding="utf-8") as out:
        for w, c in total.most_common():
            out.write(f"{w}\t{c}\t{c * 1e6 / n_tokens:.5f}\n")
    stats = dict(stats)
    stats.update({"tokens_counted": n_tokens, "types": len(total), "seconds": round(time.time() - t0),
                  "anchor_window_K": K, "anchor_modulus_M": M})
    with open(a.out + ".stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
