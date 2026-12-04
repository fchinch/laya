"""Builds ``finance_external_bank`` and ``finance_external_coop`` from a scenario file written
by another author, for another model's evaluation.

    python build_finance_external.py --scenarios /path/to/eval/scenarios.py

Source
------
``eval/scenarios.py`` of a separate project (a LoRA for the language model of the same voice
agent), written on 2026-12-02 by a different author (Claude, the assistant) BEFORE any model
was run on it, plus five questions a native Honduran speaker added the same day (tagged
``user``). Its two agents use exactly the menus of ``finance.py``: the same labels, and
descriptions that differ only in the human area ("hablar con una persona" there, "pide hablar
con una persona" here). The cases are read against ``finance.py``'s menus, as the voice agent
would send them.

That file grades a language model's ANSWER; its gold is the action the agent must take on the
turn. The mapping is mechanical and no gold is rewritten:

    speak            -> ninguno
    end              -> colgar
    transfer:<label> -> <label>

Dropped
-------
* Every scenario whose gold accepts more than one action (``a|b``): the frozen sets here have
  one right answer per case. Six of 63.
* Nothing else. Five scenarios carry previous turns (a question and the agent's answer before
  the caller's last sentence). Neither ``run.py`` nor the voice agent has a way to pass them:
  the turn router sends ``state = <the caller's last sentence>`` and nothing else
  (``TurnRouter.cs``). So the last sentence alone is exactly what the router sees in
  production. They are kept, with the tag ``history-in-source`` so they can be read apart:
  their gold was written by someone who could see the earlier turns.

The file is read as text and executed in an empty namespace; nothing is imported from the
other project and nothing is written there.
"""
import argparse
import hashlib
import json
from pathlib import Path

import finance

HERE = Path(__file__).parent
DEFAULT = Path.home() / "Desktop/old/personal/tekium-agent-lora/eval/scenarios.py"

PREFIX = {"bank": "fb", "coop": "fc"}


def map_gold(gold):
    if gold == "speak":
        return "ninguno"
    if gold == "end":
        return "colgar"
    if gold.startswith("transfer:"):
        return gold[len("transfer:"):]
    raise ValueError(f"unknown gold {gold!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", default=str(DEFAULT))
    args = parser.parse_args()

    source = Path(args.scenarios)
    raw = source.read_bytes()
    namespace = {}
    exec(compile(raw, str(source), "exec"), namespace)  # noqa: S102 - a data file we read
    scenarios = namespace["SCENARIOS"]

    kept = {"bank": [], "coop": []}
    dropped = []
    for sid, agent, history, text, gold, tags in scenarios:
        if "|" in gold:
            dropped.append((sid, gold))
            continue
        label = map_gold(gold)
        assert label in finance.labels(agent), (sid, label)
        row_tags = list(tags) + (["history-in-source"] if history else [])
        kept[agent].append({"text": text, "gold": label, "tags": row_tags,
                            "source_id": sid, "source_gold": gold})

    for agent, rows in kept.items():
        texts = [r["text"] for r in rows]
        assert len(set(texts)) == len(texts), "duplicated case"
        out = HERE / "data" / f"finance_external_{agent}.jsonl"
        lines = []
        for index, row in enumerate(rows, start=1):
            lines.append(json.dumps({"id": f"{PREFIX[agent]}-{index:03d}", **row},
                                    ensure_ascii=False) + "\n")
        out.write_text("".join(lines), encoding="utf-8")
        print(f"{out.name}: {len(rows)} cases")
        for label in finance.labels(agent):
            print(f"  {label:20s} {sum(1 for r in rows if r['gold'] == label)}")

    print(f"source {source.name} sha256 {hashlib.sha256(raw).hexdigest()}: "
          f"{len(scenarios)} scenarios, {sum(map(len, kept.values()))} kept")
    for sid, gold in dropped:
        print(f"  dropped {sid}: {gold}")


if __name__ == "__main__":
    main()
