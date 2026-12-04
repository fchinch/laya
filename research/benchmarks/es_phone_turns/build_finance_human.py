"""Writes the finance sets written by people: ``finance_human_bank`` and ``finance_human_coop``.

    python build_finance_human.py

Standard library only. THE INDEPENDENT MEASUREMENT of the finance recipe.

Who wrote it
------------
Not the assistant running the experiments. The sentences and their labels come from a
spreadsheet the maintainer handed over on 2026-12-03 (``data/finance_human_source.csv``, the
filled template exported as is). The template asked for the first thing a caller says to a bank
or a credit-union voice agent, in the caller's own words, and for the action the agent should
take, picked from the menu in ``finance.py``. Its writers were asked not to look at any sentence
of the other sets. The ``banco_en`` sheet was left empty, so there is no English set.

Only one reader labelled each sentence (the ``accion_2`` column is empty), so this set does not
meet the two-reader rule of the generated sets; the labels were checked against the label
policy BEFORE any model ran on them and none was changed.

A sentence with a token-set Jaccard of 0.7 or more to any other frozen set is dropped and listed;
nothing else is filtered. The script writes the two files once, records their hashes in
``data/finance_human_frozen.json`` and refuses to write them again.
"""
import csv
import datetime
import hashlib
import json
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"
SOURCE = DATA / "finance_human_source.csv"
FROZEN_FILE = DATA / "finance_human_frozen.json"
OTHER_SETS = ("cases", "clinic", "independent_cases", "independent_clinic", "frustration",
              "finance_external_bank", "finance_external_coop", "finance_bank", "finance_coop",
              "finance_bank_en", "finance_dev_bank", "finance_dev_coop", "finance_dev_bank_en",
              "finance_dev2_bank", "finance_dev2_coop", "finance_dev2_bank_en")
# sheet of the template -> (dataset, menu in finance.MENUS, id prefix)
SHEETS = {"banco": ("finance_human_bank", "bank", "hb"), "coop": ("finance_human_coop", "coop", "hc")}


def normalize(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9ñ ]+", " ", text).split()


def too_close(tokens, references):
    mine = set(tokens)
    return any(len(mine & theirs) / len(mine | theirs) >= 0.7 for theirs in references)


def main():
    import finance
    outputs = {dataset: DATA / f"{dataset}.jsonl" for dataset, _, _ in SHEETS.values()}
    if FROZEN_FILE.exists() or any(path.exists() for path in outputs.values()):
        print("the human finance sets are already written and frozen; nothing to do")
        return
    references = []
    for name in OTHER_SETS:
        for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            if line:
                references.append(set(normalize(json.loads(line)["text"])))
    rows = {dataset: [] for dataset in outputs}
    dropped = []
    with SOURCE.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["sheet"] not in SHEETS or not row["frase"].strip():
                continue
            dataset, menu, _ = SHEETS[row["sheet"]]
            if row["accion"] not in finance.labels(menu):
                raise SystemExit(f"{row['sheet']} #{row['n']}: {row['accion']!r} is not a label of {menu}")
            tokens = normalize(row["frase"])
            if too_close(tokens, references):
                dropped.append(f"{row['sheet']} #{row['n']}: {row['frase']}")
                continue
            references.append(set(tokens))
            rows[dataset].append(row)
    frozen = {"written_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "writer": "people, through the template handed over by the maintainer; one reader",
              "dropped_as_too_close": dropped, "files": {}}
    for sheet, (dataset, _, prefix) in SHEETS.items():
        lines = [json.dumps({"id": f"{prefix}-{i:03d}", "text": row["frase"].strip(), "gold": row["accion"],
                             "tags": [], "source_row": int(row["n"])}, ensure_ascii=False) + "\n"
                 for i, row in enumerate(rows[dataset], 1)]
        outputs[dataset].write_text("".join(lines), encoding="utf-8")
        frozen["files"][f"data/{outputs[dataset].name}"] = hashlib.sha256(
            outputs[dataset].read_bytes()).hexdigest()[:16]
        counts = {}
        for row in rows[dataset]:
            counts[row["accion"]] = counts.get(row["accion"], 0) + 1
        print(f"{outputs[dataset].name}: {len(rows[dataset])} cases {counts}")
    frozen["files"]["data/finance_human_source.csv"] = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]
    FROZEN_FILE.write_text(json.dumps(frozen, ensure_ascii=False, indent=1), encoding="utf-8")
    for line in dropped:
        print("dropped, too close to a frozen sentence:", line)


if __name__ == "__main__":
    main()
