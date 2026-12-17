"""Extract the lexical tables from the DEXonline database dump into TSV files.

No MySQL server is needed: the dump is streamed and the `INSERT INTO ... VALUES (...),(...);`
statements are parsed directly.

Usage: python -I 01_extract_dex.py <dex-database.sql.gz> <out_dir>
Outputs:
  lexeme.tsv          id, formNoAccent, form, hyphenations, pronunciations, modelType, frequency, compound, stopWord
  inflected_form.tsv  lexemeId, inflectionId, formNoAccent, form, recommended
  inflection.tsv      id, description, modelType
  model_type.tsv      code, description, canonical
"""
import gzip
import re
import sys
from pathlib import Path

TABLES = {
    "Lexeme": ["id", "formNoAccent", "form", "hyphenations", "pronunciations",
               "modelType", "frequency", "compound", "stopWord"],
    "InflectedForm": ["lexemeId", "inflectionId", "formNoAccent", "form", "recommended"],
    "Inflection": ["id", "description", "modelType"],
    "ModelType": ["code", "description", "canonical"],
}
OUT_NAMES = {"Lexeme": "lexeme.tsv", "InflectedForm": "inflected_form.tsv",
             "Inflection": "inflection.tsv", "ModelType": "model_type.tsv"}

ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "Z": "\x1a"}


def parse_values(s, start):
    """Yield rows (lists of str/None) from a MySQL VALUES list starting at index `start`."""
    i, n = start, len(s)
    while i < n:
        c = s[i]
        if c == "(":
            row, i = [], i + 1
            while True:
                c = s[i]
                if c == "'":
                    i += 1
                    buf = []
                    while True:
                        c = s[i]
                        if c == "\\":
                            nxt = s[i + 1]
                            buf.append(ESCAPES.get(nxt, nxt))
                            i += 2
                        elif c == "'":
                            if s[i + 1] == "'":
                                buf.append("'")
                                i += 2
                            else:
                                i += 1
                                break
                        else:
                            buf.append(c)
                            i += 1
                    row.append("".join(buf))
                else:
                    j = i
                    while s[j] not in ",)":
                        j += 1
                    tok = s[i:j].strip()
                    row.append(None if tok == "NULL" else tok)
                    i = j
                c = s[i]
                if c == ",":
                    i += 1
                elif c == ")":
                    i += 1
                    yield row
                    break
        elif c == ";":
            return
        else:
            i += 1


def clean(v):
    return "" if v is None else v.replace("\t", " ").replace("\n", " ")


def main(dump, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = {}          # table -> list of column names from CREATE TABLE
    current = None
    writers = {t: open(out_dir / OUT_NAMES[t], "w", encoding="utf-8") for t in TABLES}
    for t, w in writers.items():
        w.write("\t".join(TABLES[t]) + "\n")
    counts = {t: 0 for t in TABLES}
    create_re = re.compile(r"^CREATE TABLE `(\w+)`")
    col_re = re.compile(r"^\s+`(\w+)`")
    insert_re = re.compile(r"^INSERT INTO `(\w+)`(?: \(([^)]*)\))? VALUES ")
    with gzip.open(dump, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = create_re.match(line)
            if m:
                current = m.group(1)
                columns[current] = []
                continue
            if current is not None:
                if line.startswith(")"):
                    current = None
                else:
                    cm = col_re.match(line)
                    if cm:
                        columns[current].append(cm.group(1))
                continue
            m = insert_re.match(line)
            if not m or m.group(1) not in TABLES:
                continue
            table = m.group(1)
            cols = ([c.strip(" `") for c in m.group(2).split(",")] if m.group(2)
                    else columns[table])
            idx = [cols.index(c) for c in TABLES[table]]
            w = writers[table]
            for row in parse_values(line, m.end()):
                w.write("\t".join(clean(row[k]) for k in idx) + "\n")
                counts[table] += 1
    for w in writers.values():
        w.close()
    for t, c in counts.items():
        print(f"{t}: {c} rows")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
