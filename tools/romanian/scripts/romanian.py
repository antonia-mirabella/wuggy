"""Shared Romanian text utilities: normalization, alphabet, and a DOOM rule-based syllabifier."""
import re
import unicodedata

# Old cedilla forms (ş ţ, U+015F/U+0163) are the most common encoding error in Romanian text.
# The correct letters are comma-below (ș ț, U+0219/U+021B).
CEDILLA_FIX = str.maketrans({"ş": "ș", "ţ": "ț", "Ş": "Ș", "Ţ": "Ț",
                             "ã": "ă", "Ã": "Ă"})   # ã is a frequent mis-encoding of ă
VOWELS = set("aăâeiîou")
LETTERS = set("aăâbcdefghiîjklmnopqrsștțuvwxyz")
WORD_RE = re.compile(r"^[aăâbcdefghiîjklmnopqrsștțuvwxyz]+$")


def normalize(s):
    s = unicodedata.normalize("NFC", s).translate(CEDILLA_FIX).lower()
    return s.replace("’", "'").strip()


def is_romanian_word(w):
    return bool(WORD_RE.match(w))


# ---------------------------------------------------------------------------
# Rule-based syllabifier following the DOOM (2005, 2021) orthographic hyphenation rules.
# Serves as a transparent baseline for the neural syllabifier.
# ---------------------------------------------------------------------------
OBSTRUENTS = set("bcdfghptv")
LIQUIDS = set("lr")
# 3-consonant groups where the first TWO consonants go left (DOOM exceptions): punc-tu-al, somp-tu-os
LEFT2 = {"lpt", "mpt", "mpț", "nct", "ncț", "ncș", "ndv", "rct", "rtf", "stm"}
# Vowel pairs that are (almost) always one nucleus in standard orthography
DIPHTHONGS_RISING = {"ea", "oa", "eo", "ia", "ie", "io", "iu", "ua", "uă"}
DIPHTHONGS_FALLING = {"ai", "ei", "oi", "ui", "ăi", "âi", "îi", "au", "eu", "ou", "ău", "âu", "îu", "iu", "ii"}


def _units(word):
    """Split into letters, keeping ch/gh (+ e/i) as single consonant units."""
    units, i = [], 0
    while i < len(word):
        if word[i] in "cg" and i + 1 < len(word) and word[i + 1] == "h":
            units.append(word[i:i + 2])
            i += 2
        else:
            units.append(word[i])
            i += 1
    return units


def _is_v(u):
    return u in VOWELS


def _vowel_groups(units):
    """Split a run of vowel letters into nuclei (heuristic: rising/falling diphthongs, else hiatus)."""
    groups, i = [], 0
    while i < len(units):
        if i + 2 < len(units) and units[i] + units[i + 1] in DIPHTHONGS_RISING and \
                units[i + 1] + units[i + 2] in DIPHTHONGS_FALLING:
            groups.append(units[i:i + 3]); i += 3          # triphthong: oai, eai, iau...
        elif i + 1 < len(units) and (units[i] + units[i + 1] in DIPHTHONGS_RISING
                                     or units[i] + units[i + 1] in DIPHTHONGS_FALLING):
            groups.append(units[i:i + 2]); i += 2
        else:
            groups.append(units[i:i + 1]); i += 1
    return groups


def syllabify_rules(word, final_i_nonsyllabic=False):
    """Return the word hyphenated with '-' according to DOOM consonant rules + vowel heuristics."""
    units = _units(word)
    # tokens: list of ('V', [units]) nuclei or ('C', unit)
    toks, i = [], 0
    while i < len(units):
        if _is_v(units[i]):
            j = i
            while j < len(units) and _is_v(units[j]):
                j += 1
            run = units[i:j]
            # Known limitation: whether two vowels form a diphthong (pia-tră) or a hiatus (di-a-bet)
            # depends on the individual word, so these simple heuristics get many vowel sequences wrong.
            for g in _vowel_groups(run):
                toks.append(("V", g))
            i = j
        else:
            toks.append(("C", units[i]))
            i += 1
    if final_i_nonsyllabic and len(toks) >= 2 and toks[-1] == ("V", ["i"]) and toks[-2][0] == "C":
        toks[-1] = ("C", "i")
    nuclei = [k for k, t in enumerate(toks) if t[0] == "V"]
    if len(nuclei) <= 1:
        return word
    breaks = set()                              # break BEFORE token index
    for a, b in zip(nuclei, nuclei[1:]):
        cons = [toks[k][1] for k in range(a + 1, b)]
        n = len(cons)
        if n == 0:
            breaks.add(b)
        elif n == 1:
            breaks.add(a + 1)
        elif n == 2:
            c1, c2 = cons[0][0], cons[1][0]
            if (cons[0] in OBSTRUENTS or len(cons[0]) == 2) and c2 in LIQUIDS:
                breaks.add(a + 1)                # a-cru, co-bră
            else:
                breaks.add(a + 2)                # ar-bo
        else:
            if "".join(cons[:3]) in LEFT2:
                breaks.add(a + 3)                # punc-tu-al
            else:
                breaks.add(a + 2)                # as-tru, des-cri-e
    out = []
    for k, t in enumerate(toks):
        if k in breaks:
            out.append("-")
        out.append("".join(t[1]) if t[0] == "V" else t[1])
    return "".join(out)


def hyphenated_to_labels(h):
    word = h.replace("-", "")
    labels = [0] * len(word)
    pos = -1
    for ch in h:
        if ch == "-":
            labels[pos] = 1
        else:
            pos += 1
    return labels


def labels_to_hyphenated(word, labels):
    return "".join(c + ("-" if l == 1 and k < len(word) - 1 else "") for k, (c, l) in enumerate(zip(word, labels)))
