"""Evaluate the DOOM rule-based syllabifier on the same dev/test split as the neural models."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from romanian import syllabify_rules, hyphenated_to_labels  # noqa: E402


def read(path):
    with open(path, encoding="utf-8") as f:
        return [(w, [int(x) for x in l.split()]) for w, l in (ln.rstrip("\n").split("\t") for ln in f)]


def score(items, preds):
    exact = tp = fp = fn = 0
    for (w, g), p in zip(items, preds):
        exact += int(g == p)
        for a, b in zip(g, p):
            tp += a == 1 and b == 1
            fp += a == 0 and b == 1
            fn += a == 1 and b == 0
    pr, rc = tp / (tp + fp), tp / (tp + fn)
    return {"word_acc": exact / len(items), "boundary_p": pr, "boundary_r": rc, "boundary_f1": 2 * pr * rc / (pr + rc)}


gold, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
res = {}
for split in ("dev", "test"):
    items = read(gold / f"split_{split}.tsv")
    preds = [hyphenated_to_labels(syllabify_rules(w)) for w, _ in items]
    res[split] = score(items, preds)
    if split == "test":
        with open(out / "test_predictions.tsv", "w", encoding="utf-8") as f:
            for (w, g), p in zip(items, preds):
                f.write(f"{w}\t{' '.join(map(str, g))}\t{' '.join(map(str, p))}\n")
(out / "result.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
