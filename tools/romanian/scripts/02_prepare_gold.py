"""Build the reference (gold) syllabification set from DEXonline lemma hyphenations (DOOM norm).

Each word becomes a sequence of per-character boundary labels:
  label[i] = 1  -> a syllable break comes right after character i
  label[i] = 0  -> no break after character i
  label[i] = -1 -> unknown (masked out of the loss; used for DOOM-style partial entries)

Usage: python -I 02_prepare_gold.py <lexeme.tsv> <out_dir>
Outputs: gold_full.tsv, gold_partial.tsv, split_{train,dev,test}.tsv, gold_report.txt
"""
import csv
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from romanian import normalize, is_romanian_word  # noqa: E402

csv.field_size_limit(10**7)


def labels_from_full(variant):
    word = variant.replace("-", "")
    labels = [0] * len(word)
    pos = -1
    for ch in variant:
        if ch == "-":
            labels[pos] = 1
        else:
            pos += 1
    labels[-1] = 0          # never a break after the last character
    return word, labels


def labels_from_partial(word, fragment):
    """Align a DOOM fragment ('hi-dro-', '-si-u-ne', '-mi-nal-') to the word. Return labels or None."""
    lead, trail = fragment.startswith("-"), fragment.endswith("-")
    core = fragment.strip("-")
    if not core:
        return None
    letters = core.replace("-", "")
    if lead and not trail:
        if not word.endswith(letters):
            return None
        start = len(word) - len(letters)
    elif trail and not lead:
        if not word.startswith(letters):
            return None
        start = 0
    else:
        if word.count(letters) != 1:
            return None
        start = word.index(letters)
    end = start + len(letters)            # exclusive
    labels = [-1] * len(word)
    _, inner = labels_from_full(core)
    for k, lab in enumerate(inner):
        labels[start + k] = lab
    if lead and start > 0:
        labels[start - 1] = 1             # break right before the fragment
    if end < len(word):
        labels[end - 1] = 1 if trail else -1
    else:
        labels[end - 1] = 0
    return labels


def main(lexeme_tsv, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    full, partial = {}, {}
    conflicts = []
    with open(lexeme_tsv, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            h = r["hyphenations"].strip()
            if not h:
                continue
            stats["with_hyphenation"] += 1
            if r["modelType"] == "SP":
                stats["skip_proper_noun"] += 1
                continue
            word = normalize(r["formNoAccent"])
            if not is_romanian_word(word):
                stats["skip_not_single_word"] += 1
                continue
            variants = [normalize(v) for v in re.split(r"[,;]", h) if v.strip()]
            if len(variants) > 1:
                stats["multi_variant_first_kept"] += 1
            v = variants[0].strip()
            if v == "monosilabic":
                v = word
            if v.replace("-", "") == word:
                w, labels = labels_from_full(v)
                if w in full and full[w] != labels:
                    conflicts.append(w)
                    continue
                full[w] = labels
                stats["full"] += 1
            elif v.startswith("-") or v.endswith("-"):
                labels = labels_from_partial(word, v)
                if labels is None:
                    stats["partial_unalignable"] += 1
                    continue
                partial[word] = labels
                stats["partial"] += 1
            else:
                stats["other_unusable"] += 1
    for w in list(partial):
        if w in full:
            del partial[w]
            stats["partial_dropped_has_full"] += 1
    for w in conflicts:
        full.pop(w, None)
    stats["full_conflicting_homographs_dropped"] = len(set(conflicts))

    def dump(path, items):
        with open(path, "w", encoding="utf-8") as f:
            for w, labels in items:
                f.write(w + "\t" + " ".join(map(str, labels)) + "\n")

    words = sorted(full)
    random.Random(13).shuffle(words)
    n = len(words)
    n_test = n_dev = n // 10
    test, dev, train_full = words[:n_test], words[n_test:n_test + n_dev], words[n_test + n_dev:]
    dump(out / "gold_full.tsv", [(w, full[w]) for w in sorted(full)])
    dump(out / "gold_partial.tsv", [(w, partial[w]) for w in sorted(partial)])
    dump(out / "split_test.tsv", [(w, full[w]) for w in test])
    dump(out / "split_dev.tsv", [(w, full[w]) for w in dev])
    dump(out / "split_train.tsv",
         [(w, full[w]) for w in train_full] + [(w, partial[w]) for w in sorted(partial)])
    known = sum(1 for w in partial for x in partial[w] if x != -1)
    lines = [f"{k}: {v}" for k, v in stats.items()]
    lines += [f"unique full words: {len(full)}", f"unique partial words: {len(partial)}",
              f"labelled positions in partial words: {known}",
              f"split: train={len(train_full)} full + {len(partial)} partial, dev={len(dev)}, test={len(test)}"]
    (out / "gold_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
