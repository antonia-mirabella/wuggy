"""Build the cleaned, syllabified Romanian lexicon used as input for the Wuggy language plugin.

Word list  = subtitle word types that are attested Romanian forms in DEXonline (lemmas or inflected forms),
             excluding forms that are ONLY proper nouns, with count >= --min-count.
Frequency  = per million tokens of the cleaned OpenSubtitles count.
Syllables  = priority: (1) DOOM full gold  (2) neural syllabifier, with DOOM partial gold forced where known
             (3) final-i rule: word-final consonant+i is non-syllabic in inflected forms
                 (pomi, copaci, citești), unless one of the form's analyses is a lemma, infinitive,
                 simple-perfect, imperative or invariable form (ci-ti, fu-gi!, ta-xi).

Usage: python -I 07_build_lexicon.py --counts C --dex D --gold G --model M --out O [--min-count 3]
Outputs: O/lexicon.tsv (word, syllabified, per_million) and O/lexicon_full.tsv (+ provenance, raw count, POS)
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from romanian import VOWELS, is_romanian_word, labels_to_hyphenated, normalize  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("syl", Path(__file__).parent / "04_train_syllabifier.py")
syl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(syl)

csv.field_size_limit(10**7)
PROPER_NOUN_INFL = set(range(98, 106))
SYLLABIC_I_INFL = {49, 51, 72, 74, 84, 85}     # infinitive, imperative 2sg, perfect simple 1sg/3sg, invariable, unique form
VOWELS_Y = VOWELS | {"y"}


def load_gold(gold_dir):
    full, partial = {}, {}
    for name, target in (("gold_full.tsv", full), ("gold_partial.tsv", partial)):
        with open(Path(gold_dir) / name, encoding="utf-8") as f:
            for line in f:
                w, labs = line.rstrip("\n").split("\t")
                target[w] = [int(x) for x in labs.split()]
    return full, partial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True)
    ap.add_argument("--dex", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--model", required=True, help="directory with model.pt + result.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-count", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = Counter()

    # ---- DEXonline forms ----
    lexemes = {}
    with open(Path(a.dex) / "lexeme.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            lexemes[r["id"]] = (normalize(r["formNoAccent"]), r["modelType"])
    analyses = defaultdict(set)          # form -> {(is_lemma_form, inflectionId, modelType)}
    with open(Path(a.dex) / "inflected_form.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            form = normalize(r["formNoAccent"])
            if not is_romanian_word(form) or r["lexemeId"] not in lexemes:
                continue
            lemma, mtype = lexemes[r["lexemeId"]]
            analyses[form].add((form == lemma, int(r["inflectionId"]), mtype))
    stats["dex_distinct_forms"] = len(analyses)

    # ---- subtitle counts ----
    counts, total_tokens = {}, 0
    with open(a.counts, encoding="utf-8") as f:
        for line in f:
            w, c, _ = line.rstrip("\n").split("\t")
            c = int(c)
            total_tokens += c
            counts[w] = c
    stats["subtitle_types"] = len(counts)
    stats["subtitle_tokens"] = total_tokens

    words = []
    for w, c in counts.items():
        if c < a.min_count:
            stats["drop_below_min_count"] += 1
            continue
        an = analyses.get(w)
        if not an:
            stats["drop_not_in_dex"] += 1
            continue
        if all(infl in PROPER_NOUN_INFL or mt == "SP" for _, infl, mt in an):
            stats["drop_proper_noun_only"] += 1
            continue
        words.append(w)
    stats["lexicon_size"] = len(words)
    stats["lexicon_token_coverage"] = round(sum(counts[w] for w in words) / total_tokens, 4)

    # ---- syllabification ----
    full, partial = load_gold(a.gold)
    cfg = json.loads((Path(a.model) / "result.json").read_text())["config"]
    model = syl.CharTagger(len(syl.ALPHABET) + 1, hidden=cfg["hidden"], layers=cfg["layers"],
                           cell=cfg["cell"], bidirectional=not cfg["uni"])
    model.load_state_dict(torch.load(Path(a.model) / "model.pt"))
    need = [w for w in words if w not in full]
    preds = dict(zip(need, syl.predict_labels(model, need)))

    rows = []
    for w in words:
        if w in full:
            labels, source = list(full[w]), "doom_full"
        else:
            labels, source = preds[w], "model"
            if w in partial:
                for i, g in enumerate(partial[w]):
                    if g != -1:
                        labels[i] = g
                source = "model+doom_partial"
            an = analyses[w]
            syllabic_i_possible = any(is_lemma or infl in SYLLABIC_I_INFL for is_lemma, infl, _ in an)
            if len(w) >= 3 and w[-1] == "i" and w[-2] not in VOWELS_Y and not syllabic_i_possible:
                breaks = [i for i, x in enumerate(labels) if x == 1]
                # final syllable whose only vowel is the final -i (po-mi, co-pa-ci) -> merge it leftwards
                if breaks and not any(ch in VOWELS_Y for ch in w[breaks[-1] + 1:-1]):
                    labels[breaks[-1]] = 0
                    source += "+final_i_rule"
                    stats["final_i_rule_applied"] += 1
        stats[f"source_{source}"] += 1
        h = labels_to_hyphenated(w, labels)
        if any(not any(ch in VOWELS_Y for ch in s) for s in h.split("-")):
            stats["warn_syllable_without_vowel"] += 1
        pos = sorted({mt for _, _, mt in analyses[w]})
        rows.append((w, h, counts[w] * 1e6 / total_tokens, counts[w], source, ",".join(pos)))

    rows.sort(key=lambda r: -r[3])
    with open(out / "lexicon.tsv", "w", encoding="utf-8") as f:
        for w, h, pm, *_ in rows:
            f.write(f"{w}\t{h}\t{pm:.5f}\n")
    with open(out / "lexicon_full.tsv", "w", encoding="utf-8") as f:
        f.write("word\tsyllabified\tper_million\tcount\tsource\tdex_model_types\n")
        for w, h, pm, c, src, pos in rows:
            f.write(f"{w}\t{h}\t{pm:.5f}\t{c}\t{src}\t{pos}\n")
    syl_len = Counter(r[1].count("-") + 1 for r in rows)
    stats["syllable_count_distribution"] = dict(sorted(syl_len.items()))
    (out / "lexicon_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
