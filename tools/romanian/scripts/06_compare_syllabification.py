"""Compare syllabifiers on the DOOM test set, including the existing WuggyCode Romanian plugin
("upstream", RoLEX-based) as an external reference.

Metrics per system:
  strict   : exact match with DOOM's first (phonetic) variant
  lenient  : exact match with ANY DOOM-accepted variant (e.g. pres-cri-e / pre-scri-e)
  error types (strict, first error per word): vowel sequence (hiatus vs diphthong),
               consonant cluster, final -i, other
Also scores every system on the subset of test words that upstream covers, for a like-for-like comparison.

Usage: python -I 06_compare_syllabification.py <lexeme.tsv> <gold_dir> <syllabifier_dir> <upstream_txt> <out_json>
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).parent))
from romanian import VOWELS, hyphenated_to_labels, normalize  # noqa: E402

csv.field_size_limit(10**7)


def load_variants(lexeme_tsv):
    var = defaultdict(set)
    with open(lexeme_tsv, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if not r["hyphenations"].strip():
                continue
            w = normalize(r["formNoAccent"])
            for v in re.split(r"[,;]", r["hyphenations"]):
                v = normalize(v)
                if v == "monosilabic":
                    v = w
                if v.replace("-", "") == w:
                    var[w].add(tuple(hyphenated_to_labels(v)))
    return var


def read_preds(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            w, g, p = line.rstrip("\n").split("\t")
            out[w] = (tuple(int(x) for x in g.split()), tuple(int(x) for x in p.split()))
    return out


def error_type(word, gold, pred):
    for i, (g, p) in enumerate(zip(gold, pred)):
        if g != p:
            a, b = word[i], word[i + 1] if i + 1 < len(word) else ""
            if i + 2 == len(word) and b == "i":
                return "final_i"
            if a in VOWELS and b in VOWELS:
                return "vowel_sequence"
            if a not in VOWELS or b not in VOWELS:
                return "consonant_cluster"
            return "other"
    return None


def evaluate(words, gold, pred, variants):
    strict = sum(gold[w] == pred[w] for w in words)
    lenient = sum(pred[w] in variants.get(w, {gold[w]}) for w in words)
    errs = Counter(error_type(w, gold[w], pred[w]) for w in words if gold[w] != pred[w])
    return {"n": len(words), "strict": strict / len(words), "lenient": lenient / len(words),
            "errors_strict": dict(errs)}


def main(lexeme_tsv, gold_dir, syl_dir, upstream_txt, out_json):
    variants = load_variants(lexeme_tsv)
    syl_dir = Path(syl_dir)
    systems = {}
    for d in sorted(syl_dir.iterdir()):
        p = d / "test_predictions.tsv"
        if p.exists():
            systems[d.name] = read_preds(p)
    ref = next(iter(systems.values()))
    gold = {w: g for w, (g, _) in ref.items()}
    words = sorted(gold)
    upstream = {}
    with open(upstream_txt, encoding="utf-8") as f:
        for line in f:
            w, h, _ = line.rstrip("\n").split("\t")
            upstream[w] = tuple(hyphenated_to_labels(h))
    covered = [w for w in words if w in upstream]

    res = {"n_test": len(words), "n_upstream_covered": len(covered), "systems": {}}
    for name, preds in systems.items():
        pred = {w: p for w, (_, p) in preds.items()}
        res["systems"][name] = {"all_test": evaluate(words, gold, pred, variants),
                                "upstream_covered": evaluate(covered, gold, pred, variants)}
    res["systems"]["upstream_rolex"] = {"upstream_covered": evaluate(covered, gold, upstream, variants)}

    # mean +- sd across seeds for each configuration
    groups = defaultdict(list)
    for name in systems:
        groups[re.sub(r"-s\d+$", "", name)].append(name)
    summary = {}
    for g, names in groups.items():
        for subset in ("all_test", "upstream_covered"):
            for m in ("strict", "lenient"):
                vals = [res["systems"][n][subset][m] for n in names]
                summary.setdefault(g, {})[f"{subset}.{m}"] = (
                    f"{mean(vals):.4f}" + (f" ± {stdev(vals):.4f}" if len(vals) > 1 else "") + f" (n_seeds={len(vals)})")
    res["summary"] = summary
    Path(out_json).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print("upstream on covered:", json.dumps(res["systems"]["upstream_rolex"], ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
