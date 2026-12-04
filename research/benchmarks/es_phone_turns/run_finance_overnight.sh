#!/usr/bin/env bash
# The finance run, end to end, unattended:
#
#   1. write and freeze the generated finance TEST sets   (glm-4.7-flash writes, two models read)
#   2. write the finance TRAINING sentences              (qwen3.6:35b, the teacher)
#   3. build train_finance.jsonl                          (es-phone mix + finance, seeded, offline)
#   4. check that no test sentence leaked                 (unit tests + audit)
#   5. fine-tune                                          (mps)
#   6. measure three checkpoints on the five first sets and the five finance sets
#   7. audit every number and print the table
#
#   caffeinate -i bash research/benchmarks/es_phone_turns/run_finance_overnight.sh
#
# Every step is idempotent: the generators cache every answer, the test sets refuse to be
# written twice, and a finished fine-tune is not repeated. A run that stopped half way is
# resumed by launching it again. Needs a local Ollama server with glm-4.7-flash:q8_0 and
# qwen3.6:35b-a3b-q8_0 pulled, and nothing else on the GPU from step 5 on.
#
# Overridable: START_FROM, EPOCHS, OUT, PY.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BENCH="$REPO/research/benchmarks/es_phone_turns"
RUNS="${RUNS:-$HOME/Desktop/old/personal/laya-runs}"
OUT="${OUT:-$RUNS/es-phone-finance-v1}"
LOGS="${OUT}-logs"
OLLAMA="${OLLAMA:-http://localhost:11434}"

# The repository's own environment: Python 3.12, torch 2.15, and this checkout of laya
# (0.5.10) installed in editable mode. It is the one environment here with torch and laya.
PY="${PY:-$REPO/.venv-0510/bin/python}"

# Starting checkpoint: es-phone-v5, not laya-multilingual.
#
# finetune_single_device.py --model-dir takes any directory laya.load reads, and v5 is one
# (encoder/, tokenizer/, model.safetensors, rl_agent_config.json; load_checkpoint loads it with
# strict=True). So continuing from v5 is supported, and it is the cheaper and the more honest
# experiment:
#   - the question is "can v5 learn the finance menus without losing the first five sets", and
#     the train mix keeps every es-phone case so forgetting shows up on the five frozen sets;
#   - v5 already fits the es-phone data (4 epochs, 4.97 h on 4,740 cases). Two more epochs on
#     the mix were estimated at 3.5 h and took about 5 minutes on mps in the 2026-12-03 run
#     (1,508 updates, micro-batch 8), so time is no longer the reason not to train from scratch;
#   - v5 itself rebuilds from the committed code (README: only v5 can be rebuilt), so the chain
#     laya-multilingual -> v5 -> finance-v1 stays reproducible.
# The cost: the es-phone sentences are seen 6 times in total instead of 4, and the learning
# rate schedule restarts at its peak. To train from scratch with the original recipe instead:
#   START_FROM=multilingual EPOCHS=4 caffeinate -i bash run_finance_overnight.sh
START_FROM="${START_FROM:-$RUNS/es-phone-v5}"
EPOCHS="${EPOCHS:-2}"

WRITER_TEST="glm-4.7-flash:q8_0"
TEACHER="qwen3.6:35b-a3b-q8_0"

mkdir -p "$LOGS"
LOG="$LOGS/run.log"
exec > >(tee -a "$LOG") 2>&1

step() { echo; echo "=== $(date '+%Y-%m-%d %H:%M:%S') $*"; }
elapsed() { echo "--- $(date '+%H:%M:%S') done in $(( $(date +%s) - $1 )) s"; }

step "preflight"
[ -x "$PY" ] || { echo "no python at $PY"; exit 1; }
"$PY" -c "import torch, laya; print('laya', laya.__version__, 'torch', torch.__version__, 'mps', torch.backends.mps.is_available())"
tags="$(curl -fsS "$OLLAMA/api/tags")" || { echo "Ollama is not answering at $OLLAMA"; exit 1; }
for model in "$WRITER_TEST" "$TEACHER"; do
  grep -q "\"$model\"" <<<"$tags" || { echo "Ollama does not have $model"; exit 1; }
done
if [ "$START_FROM" != "multilingual" ]; then
  [ -f "$START_FROM/model.safetensors" ] || { echo "no checkpoint at $START_FROM"; exit 1; }
fi
echo "repo $REPO, python $PY, start from $START_FROM, $EPOCHS epochs, out $OUT"
cd "$BENCH"

# 1. The test sentences, written and frozen before any Laya checkpoint sees them.
step "1/7 finance test sets (writer $WRITER_TEST, readers $WRITER_TEST + $TEACHER)"
t=$(date +%s)
"$PY" generate_finance_tests.py --url "$OLLAMA/api/chat"
elapsed "$t"

# 2. The training sentences. The teacher only writes; the label comes from the brief.
step "2/7 finance training sentences (teacher $TEACHER)"
t=$(date +%s)
(cd train && "$PY" generate.py --set finance --url "$OLLAMA/api/chat" --model "$TEACHER")
elapsed "$t"

# 3. The mix. Offline and seeded.
step "3/7 build train_finance.jsonl"
(cd train && "$PY" build_train.py --finance --out train_finance.jsonl)

# 4. Nothing below runs if a test sentence reached the training file or the archive broke.
step "4/7 tests and audit before training"
(cd "$REPO" && "$PY" -m unittest discover -s research/benchmarks/es_phone_turns/tests)
"$PY" audit.py

# Ollama keeps a model resident for keep_alive (30 min) after its last request, in the same
# unified memory the fine-tune is about to use. Unload both before training.
for model in "$WRITER_TEST" "$TEACHER"; do
  curl -fsS "$OLLAMA/api/generate" -d "{\"model\": \"$model\", \"keep_alive\": 0}" >/dev/null || true
done

# 5. Fine-tune.
step "5/7 fine-tune from $START_FROM, $EPOCHS epochs"
if [ -f "$OUT/model.safetensors" ]; then
  echo "$OUT already holds a finished checkpoint; not training again"
else
  t=$(date +%s)
  # Without --model-dir the script downloads laya-multilingual (bash 3.2: no empty arrays).
  if [ "$START_FROM" = "multilingual" ]; then
    (cd "$REPO" && "$PY" research/scripts/finetune_single_device.py \
        --data "$BENCH/train/train_finance.jsonl" \
        --output-dir "$OUT" --device mps --epochs "$EPOCHS")
  else
    (cd "$REPO" && "$PY" research/scripts/finetune_single_device.py \
        --data "$BENCH/train/train_finance.jsonl" --model-dir "$START_FROM" \
        --output-dir "$OUT" --device mps --epochs "$EPOCHS")
  fi
  elapsed "$t"
fi
"$PY" - "$LOGS/provenance.json" "$START_FROM" "$EPOCHS" "$BENCH/train/train_finance.jsonl" <<'EOF'
import hashlib, json, sys, datetime
out, start, epochs, data = sys.argv[1:]
json.dump({"start_from": start, "epochs": int(epochs), "data": data,
           "data_sha256": hashlib.sha256(open(data, "rb").read()).hexdigest(),
           "written_at": datetime.datetime.now(datetime.timezone.utc).isoformat()},
          open(out, "w"), indent=1)
EOF

# 6. Measure. CPU, 4 threads, as every published number.
#
# The published results for laya-multilingual and v5 on the first five sets were measured in
# the repository's Docker image (linux/arm64, laya 0.3.22). Tonight runs on macOS with laya
# 0.5.10. They are not overwritten: both are measured again here under a `-rerun` tag, so the
# new checkpoint is compared with them in one environment, and any difference between a
# published file and its rerun is an environment effect worth reporting on its own.
step "6/7 measure"
export OMP_NUM_THREADS=4
FIRST=(cases clinic independent_cases independent_clinic frustration)
FINANCE=(finance_external_bank finance_external_coop finance_bank finance_coop finance_bank_en)
measure() {  # model tag dataset...
  local model="$1" tag="$2"; shift 2
  for dataset in "$@"; do
    "$PY" run.py --model "$model" --tag "$tag" --dataset "$dataset"
  done
}
t=$(date +%s)
measure convaiinnovations/laya-multilingual laya-multilingual "${FINANCE[@]}"
measure convaiinnovations/laya-multilingual laya-multilingual-rerun "${FIRST[@]}"
measure "$RUNS/es-phone-v5" laya-es-phone-v5 "${FINANCE[@]}"
measure "$RUNS/es-phone-v5" laya-es-phone-v5-rerun "${FIRST[@]}"
measure "$OUT" laya-es-phone-finance-v1 "${FIRST[@]}" "${FINANCE[@]}"
elapsed "$t"

# 7. Re-derive every number, then print the table the README needs.
step "7/7 audit and table"
"$PY" audit.py
(cd "$REPO" && "$PY" -m unittest discover -s research/benchmarks/es_phone_turns/tests)
"$PY" - <<'EOF'
import json
from pathlib import Path

results = Path("results")
models = ["laya-multilingual", "laya-es-phone-v5", "laya-es-phone-finance-v1"]
first = ["cases", "clinic", "independent_cases", "independent_clinic", "frustration"]
finance = ["finance_external_bank", "finance_external_coop", "finance_bank", "finance_coop",
           "finance_bank_en"]


def row(tag, datasets, rung_of):
    cells, right, total, wrong = [], 0, 0, 0
    for dataset in datasets:
        path = results / f"{tag}__{dataset}__{rung_of(dataset)}.json"
        if not path.exists():
            cells.append("-")
            continue
        s = json.loads(path.read_text(encoding="utf-8"))["summary"]
        cells.append(f"{s['accuracy']:.3f} / {s['wrong_actions']}")
        right += round(s["accuracy"] * s["n"])
        total += s["n"]
        wrong += s["wrong_actions"]
    pooled = f"{right / total:.3f} / {wrong} ({total})" if total else "-"
    return f"| `{tag}` | " + " | ".join(cells) + f" | {pooled} |"


for title, datasets, rung_of, tags in (
        ("first five sets", first, lambda d: "es_criteria",
         ["laya-multilingual", "laya-multilingual-rerun", "laya-es-phone-v5",
          "laya-es-phone-v5-rerun", "laya-es-phone-finance-v1"]),
        ("finance sets", finance, lambda d: "agent_menu", models)):
    print(f"\n{title}: accuracy / wrong actions")
    print("| Model | " + " | ".join(f"`{d}`" for d in datasets) + " | Pooled |")
    print("|---|" + "---:|" * (len(datasets) + 1))
    for tag in tags:
        print(row(tag, datasets, rung_of))
EOF
step "finished"
