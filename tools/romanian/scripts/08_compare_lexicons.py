"""Compare this lexicon with the existing WuggyCode Romanian plugin data ("upstream": RoLEX word list,
Wikipedia frequencies): coverage, frequency register, data hygiene, syllable structure.

Usage: python -I 08_compare_lexicons.py <our_lexicon_full.tsv> <upstream_txt> <out_json>
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

from wordfreq import zipf_frequency

sys.path.insert(0, str(Path(__file__).parent))
from romanian import VOWELS, is_romanian_word  # noqa: E402


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return cov / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))


def load(path, header=False):
    d = {}
    with open(path, encoding="utf-8") as f:
        if header:
            next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            d[p[0]] = (p[1], float(p[2]))
    return d


def describe(lex):
    n_syl = Counter(h.count("-") + 1 for h, _ in lex.values())
    return {"entries": len(lex),
            "mean_syllables": round(sum(k * v for k, v in n_syl.items()) / len(lex), 3),
            "syllables_dist": dict(sorted(n_syl.items())),
            "non_romanian_chars": sum(not is_romanian_word(w) for w in lex),
            "cedilla_letters": sum(any(c in w for c in "şţ") for w in lex),
            "syllable_without_vowel": sum(any(not any(c in VOWELS | {"y"} for c in s) for s in h.split("-"))
                                          for h, _ in lex.values()),
            "stripped_diacritic_forms_present": [w for w in ("si", "daca", "asa", "fara", "pana", "dupa", "cand", "inca")
                                                 if w in lex]}


def main(ours_path, upstream_path, out_json):
    ours = load(ours_path, header=True)
    up = load(upstream_path)
    shared = sorted(set(ours) & set(up))
    res = {"ours": describe(ours), "upstream": describe(up),
           "shared_words": len(shared), "only_ours": len(set(ours) - set(up)), "only_upstream": len(set(up) - set(ours))}
    fo = [ours[w][1] for w in shared]
    fu = [up[w][1] for w in shared]
    res["spearman_ours_vs_upstream_freq"] = round(spearman(fo, fu), 4)

    # register: log-ratio of per-million frequencies on frequent shared words
    lr = sorted(((math.log2((ours[w][1] + 0.1) / (up[w][1] + 0.1)), w) for w in shared
                 if ours[w][1] + up[w][1] > 20))
    res["most_wikipedia_heavy"] = [(w, round(up[w][1], 1), round(ours[w][1], 1)) for _, w in lr[:30]]
    res["most_subtitle_heavy"] = [(w, round(up[w][1], 1), round(ours[w][1], 1)) for _, w in lr[-30:][::-1]]

    # cross-check with wordfreq (multi-source: subtitles, Wikipedia, web, ...)
    sample = shared[:: max(1, len(shared) // 20000)]
    z = [zipf_frequency(w, "ro") for w in sample]
    res["spearman_vs_wordfreq"] = {
        "ours": round(spearman([ours[w][1] for w in sample], z), 4),
        "upstream": round(spearman([up[w][1] for w in sample], z), 4), "n": len(sample),
        "note": "wordfreq mixes subtitles, Wikipedia, web and other sources, so it is not neutral ground"}

    # syllabification agreement on shared words
    agree = sum(ours[w][0] == up[w][0] for w in shared)
    res["syllabification_agreement_on_shared"] = round(agree / len(shared), 4)
    diffs = [(w, ours[w][0], up[w][0]) for w in shared if ours[w][0] != up[w][0]]
    diffs.sort(key=lambda t: -ours[t[0]][1])
    res["top_frequency_syllabification_differences"] = diffs[:60]
    Path(out_json).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "top_frequency_syllabification_differences"},
                     indent=1, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main(*sys.argv[1:])
