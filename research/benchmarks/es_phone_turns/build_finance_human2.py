"""Writes the second people-written finance delivery: a frozen TEST half and a TRAINING half.

    python build_finance_human2.py ~/Downloads/llamadas-finanzas-396-frases.xlsx

Standard library only.

What came in
------------
On 2026-12-04 the maintainer handed over the template filled again: 396 sentences, 198 per sheet.
196 of them are the first delivery (``finance_human_source.csv``, already frozen as
``finance_human_bank/coop``); the other 200 are new. Same template, same writers, one reader per
sentence (``accion_2`` empty again).

What this script does with the 200 new sentences
------------------------------------------------
Splits them in two BEFORE any model sees them, per (sheet, label), with a fixed seed:

* ``finance_human2_bank`` / ``finance_human2_coop``: the TEST half, frozen like every other set
  (hashes in ``data/finance_human2_frozen.json``, written once). It is the only people-written
  set whose errors nobody has read, so it is the number a recipe is chosen on.
* ``data/finance_human_train.csv``: the TRAINING half, read by ``train/build_train.py
  --human-train``. The first delivery's 196 sentences are NOT training data in a measured recipe:
  they stay a test set.

A test sentence with a token-set Jaccard of 0.7 or more to any frozen sentence (the first delivery
included) is dropped and listed, as in ``build_finance_human.py``. Training sentences that close to
a test sentence are dropped later by ``build_train.py``, which checks every training sentence.

The labels also settle a policy question the first delivery left open: a question about a product
or a procedure («¿hay que pagar algo al afiliarse?») goes to the area, not to ``ninguno``.
"""
import csv
import datetime
import hashlib
import json
import random
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"
SOURCE = DATA / "finance_human2_source.csv"
TRAIN = DATA / "finance_human_train.csv"
FROZEN_FILE = DATA / "finance_human2_frozen.json"
FIRST = DATA / "finance_human_source.csv"
OTHER_SETS = ("cases", "clinic", "independent_cases", "independent_clinic", "frustration",
              "finance_external_bank", "finance_external_coop", "finance_bank", "finance_coop",
              "finance_bank_en", "finance_dev_bank", "finance_dev_coop", "finance_dev_bank_en",
              "finance_dev2_bank", "finance_dev2_coop", "finance_dev2_bank_en",
              "finance_human_bank", "finance_human_coop")
SHEETS = {"banco": ("finance_human2_bank", "bank", "hb2"), "coop": ("finance_human2_coop", "coop", "hc2")}
SPLIT_SEED = 20261204
M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def normalize(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9ñ ]+", " ", text).split()


def too_close(tokens, references):
    mine = set(tokens)
    return any(len(mine & theirs) / len(mine | theirs) >= 0.7 for theirs in references)


def read_xlsx(path):
    """{sheet name: [{"n", "frase", "accion"}]} from the filled template, without openpyxl."""
    book = zipfile.ZipFile(path)
    strings = [''.join(t.text or '' for t in si.iter(M + "t"))
               for si in ET.fromstring(book.read("xl/sharedStrings.xml")).findall(M + "si")]
    names = [s.get("name") for s in ET.fromstring(book.read("xl/workbook.xml")).find(M + "sheets")]
    sheets = {}
    for index, name in enumerate(names, 1):
        rows = []
        for row in ET.fromstring(book.read(f"xl/worksheets/sheet{index}.xml")).iter(M + "row"):
            cells = {}
            for cell in row.findall(M + "c"):
                column, value, inline = re.sub(r"\d", "", cell.get("r")), cell.find(M + "v"), cell.find(M + "is")
                if cell.get("t") == "s" and value is not None:
                    cells[column] = strings[int(value.text)]
                elif inline is not None:
                    cells[column] = "".join(t.text or "" for t in inline.iter(M + "t"))
                else:
                    cells[column] = value.text if value is not None else ""
            rows.append(cells)
        sheets[name] = [{"n": r.get("A", ""), "frase": r.get("B", "").strip(), "accion": r.get("C", "").strip()}
                        for r in rows[1:] if r.get("B", "").strip()]
    return sheets


def main():
    import finance
    if len(sys.argv) != 2:
        raise SystemExit(__doc__.split("\n\n")[1])
    outputs = {dataset: DATA / f"{dataset}.jsonl" for dataset, _, _ in SHEETS.values()}
    if FROZEN_FILE.exists() or TRAIN.exists() or any(path.exists() for path in outputs.values()):
        print("the second human finance delivery is already split and frozen; nothing to do")
        return
    first = {" ".join(normalize(r["frase"])) for r in csv.DictReader(FIRST.open(encoding="utf-8"))}
    sheets = read_xlsx(Path(sys.argv[1]).expanduser())
    new = []
    for sheet in SHEETS:
        for row in sheets[sheet]:
            if row["accion"] not in finance.labels(SHEETS[sheet][1]):
                raise SystemExit(f"{sheet} #{row['n']}: {row['accion']!r} is not a label of {SHEETS[sheet][1]}")
            if " ".join(normalize(row["frase"])) not in first:
                new.append({"sheet": sheet, **row})
    with SOURCE.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, ["sheet", "n", "frase", "accion"])
        writer.writeheader()
        writer.writerows(new)

    rng = random.Random(SPLIT_SEED)
    test, train = [], []
    for sheet in SHEETS:
        for label in sorted({r["accion"] for r in new if r["sheet"] == sheet}):
            group = [r for r in new if r["sheet"] == sheet and r["accion"] == label]
            rng.shuffle(group)
            half = (len(group) + 1) // 2
            test += group[:half]
            train += group[half:]

    references = []
    for name in OTHER_SETS:
        for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            if line:
                references.append(set(normalize(json.loads(line)["text"])))
    kept, dropped = {d: [] for d in outputs}, []
    for row in sorted(test, key=lambda r: (r["sheet"], int(r["n"]))):
        tokens = normalize(row["frase"])
        if too_close(tokens, references):
            dropped.append(f"{row['sheet']} #{row['n']}: {row['frase']}")
            continue
        references.append(set(tokens))
        kept[SHEETS[row["sheet"]][0]].append(row)

    frozen = {"written_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "writer": "people, through the template handed over by the maintainer (second delivery); one reader",
              "split_seed": SPLIT_SEED, "dropped_as_too_close": dropped, "files": {}}
    for sheet, (dataset, _, prefix) in SHEETS.items():
        lines = [json.dumps({"id": f"{prefix}-{i:03d}", "text": row["frase"], "gold": row["accion"],
                             "tags": [], "source_row": int(row["n"])}, ensure_ascii=False) + "\n"
                 for i, row in enumerate(kept[dataset], 1)]
        outputs[dataset].write_text("".join(lines), encoding="utf-8")
        frozen["files"][f"data/{outputs[dataset].name}"] = hashlib.sha256(outputs[dataset].read_bytes()).hexdigest()[:16]
        counts = {}
        for row in kept[dataset]:
            counts[row["accion"]] = counts.get(row["accion"], 0) + 1
        print(f"{outputs[dataset].name}: {len(kept[dataset])} cases {counts}")
    with TRAIN.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, ["sheet", "n", "frase", "accion"])
        writer.writeheader()
        writer.writerows(sorted(train, key=lambda r: (r["sheet"], int(r["n"]))))
    for path in (SOURCE, TRAIN):
        frozen["files"][f"data/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    FROZEN_FILE.write_text(json.dumps(frozen, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{TRAIN.name}: {len(train)} training sentences")
    for line in dropped:
        print("dropped, too close to a frozen sentence:", line)


if __name__ == "__main__":
    main()
