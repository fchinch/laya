"""Runs the frozen cases against one Laya checkpoint and archives every decision.

    python run.py --model convaiinnovations/laya-multilingual --rung es_criteria
    python run.py --model /path/to/checkpoint --tag my-tag --dataset finance_bank

The finance sets have one rendering, the request exactly as the voice agent sends it
(finance_sets.RUNG), and the `lang` the agent passes for that menu.
"""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import finance_sets
import metrics
import prompts

HERE = Path(__file__).parent


def load_cases(dataset):
    path = HERE / "data" / f"{dataset}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="convaiinnovations/laya-multilingual")
    parser.add_argument("--subfolder", default=None)
    parser.add_argument("--rung", default=None,
                        choices=sorted(prompts.RUNGS) + [finance_sets.RUNG],
                        help="default es_criteria; the finance sets only have agent_menu")
    parser.add_argument("--dataset", default="cases",
                        choices=sorted(prompts.MENUS) + sorted(finance_sets.DATASETS))
    parser.add_argument("--lang", default=None,
                        help="default es; for a finance set, the language of its menu")
    parser.add_argument("--tag", default=None, help="suffix for the result file")
    parser.add_argument("--calibration", default=None)
    args = parser.parse_args()
    is_finance = args.dataset in finance_sets.DATASETS
    if is_finance:
        if args.rung not in (None, finance_sets.RUNG):
            parser.error(f"{args.dataset} only has the rendering {finance_sets.RUNG}")
        args.rung = finance_sets.RUNG
        args.lang = args.lang or finance_sets.lang(args.dataset)
    else:
        if args.rung == finance_sets.RUNG:
            parser.error(f"{finance_sets.RUNG} is the rendering of the finance sets only")
        args.rung = args.rung or "es_criteria"
        args.lang = args.lang or "es"

    def build(text):
        if is_finance:
            return finance_sets.build(args.dataset, text)
        return prompts.build(args.rung, text, args.dataset)

    labels = finance_sets.labels(args.dataset) if is_finance else prompts.labels(args.dataset)

    import laya
    import torch

    started = time.perf_counter()
    agent = laya.load(args.model, subfolder=args.subfolder, device="cpu",
                      calibration=args.calibration)
    load_ms = (time.perf_counter() - started) * 1000

    cases = load_cases(args.dataset)

    # One throwaway pass: the first forward pays for lazy initialisation and would
    # otherwise land in the latency of whichever case happens to come first.
    state, questions = build(cases[0]["text"])
    agent.system_one(state, questions, lang=args.lang)

    records = []
    for case in cases:
        state, questions = build(case["text"])
        t0 = time.perf_counter()
        result = agent.system_one(state, questions, lang=args.lang)
        latency = (time.perf_counter() - t0) * 1000
        answer = result["answers"]["accion"]
        records.append({
            "id": case["id"], "text": case["text"], "gold": case["gold"], "tags": case["tags"],
            "predicted": answer["choice"],
            "confidence": float(answer["answer_confidence"]),
            "probabilities": {k: float(v) for k, v in answer["probabilities"].items()},
            "latency_ms": latency,
        })

    report = {
        "meta": {
            "model": args.model, "subfolder": args.subfolder, "rung": args.rung,
            "dataset": args.dataset,
            "lang": args.lang, "calibration": args.calibration,
            "laya": getattr(laya, "__version__", None), "torch": torch.__version__,
            "threads": torch.get_num_threads(), "device": "cpu",
            "machine": platform.machine(), "system": platform.platform(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "load_ms": load_ms,
        },
        "summary": metrics.summarize(records, labels),
        "records": records,
    }

    name = args.tag or (
        args.model.rstrip("/").split("/")[-1] + (f"-{args.subfolder}" if args.subfolder else ""))
    out = HERE / "results" / f"{name}__{args.dataset}__{args.rung}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    s = report["summary"]
    print(f"{name} / {args.dataset} / {args.rung}: accuracy {s['accuracy']:.4f}  macro-F1 {s['macro_f1']:.4f}  "
          f"ECE {s['ece']:.4f}  wrong actions {s['wrong_actions']}  "
          f"p50 {s['latency_ms']['p50']:.0f} ms  (majority {s['majority_baseline']:.4f})")


if __name__ == "__main__":
    main()
