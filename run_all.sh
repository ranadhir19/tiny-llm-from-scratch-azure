#!/usr/bin/env bash
# Full pipeline for a fresh Ubuntu VM. Resumable per stage: a stage is
# skipped when its done-marker and expected outputs already exist.
# Everything is written under runs/full/.
set -euo pipefail
cd "$(dirname "$0")"
RUN=runs/full
mkdir -p "$RUN"

stage_done() { [ -f "$RUN/$1.done" ]; }
mark_done() { touch "$RUN/$1.done"; }

# --- deps ---------------------------------------------------------------
if ! python3 -c "import torch" 2>/dev/null; then
  pip3 install --index-url https://download.pytorch.org/whl/cpu torch
fi
python3 -c "import torch; print('torch', torch.__version__)"

# --- corpus + tokenizer ---------------------------------------------------
if ! stage_done corpus; then
  python3 corpus/download_corpus.py
  python3 corpus/build_sft_data.py
  mark_done corpus
fi
if ! stage_done tokenizer; then
  python3 -m tokenizer.train_tokenizer --corpus corpus/data/pretrain.txt \
    --out tokenizer/tokenizer.json --vocab-size 4096
  mark_done tokenizer
fi

# --- timing probe: 300 pretrain steps, prints measured tokens/sec ---------
if ! stage_done probe; then
  python3 train_pretrain.py --config configs/probe.json
  python3 - <<'PY'
import json
rows = [json.loads(l) for l in open("runs/full/probe/train_log.jsonl")]
last = rows[-1]
print(f"TIMING PROBE: {last['tokens_per_sec']} tokens/sec over {last['tokens_seen']} tokens")
PY
  mark_done probe
fi

# --- helper: run battery for a stage checkpoint ---------------------------
battery() { # $1 = stage name, $2 = checkpoint
  if [ ! -f "$RUN/battery_$1.json" ]; then
    python3 battery/eval_battery.py --checkpoint "$2" \
      --tokenizer tokenizer/tokenizer.json --out "$RUN/battery_$1.json"
  fi
}

# --- main stages ------------------------------------------------------------
if ! stage_done pretrain; then
  python3 train_pretrain.py --config configs/pretrain.json
  mark_done pretrain
fi
battery pretrain "$RUN/pretrain/ckpt_final.pt"

if ! stage_done sft; then
  python3 train_sft.py --config configs/sft.json
  mark_done sft
fi
battery sft "$RUN/sft/ckpt_final.pt"

if ! stage_done dpo; then
  python3 train_dpo.py --config configs/dpo.json
  mark_done dpo
fi
battery dpo "$RUN/dpo/ckpt_final.pt"

if ! stage_done distill; then
  python3 distill_tool_experiment.py --config configs/distill.json
  mark_done distill
fi
battery distill "$RUN/distill/distill_sft/ckpt_final.pt"

# --- final summary ----------------------------------------------------------
python3 - <<'PY'
import json, os
RUN = "runs/full"
def log_stats(stage):
    p = os.path.join(RUN, stage, "train_log.jsonl")
    if stage == "distill":
        p = os.path.join(RUN, "distill", "distill_sft", "train_log.jsonl")
    if not os.path.exists(p):
        return {}
    rows = [json.loads(l) for l in open(p)]
    return {"loss_first": rows[0]["loss"], "loss_last": rows[-1]["loss"],
            "tokens_per_sec": rows[-1]["tokens_per_sec"]}
def stage_summary(stage):
    p = os.path.join(RUN, stage, "stage_summary.json")
    return json.load(open(p)) if os.path.exists(p) else {}
def battery(stage):
    p = os.path.join(RUN, f"battery_{stage}.json")
    if not os.path.exists(p):
        return {}
    b = json.load(open(p))
    return {"battery_total": f"{b['total_passed']}/{b['total_items']}",
            "battery_per_category": {k: f"{v['passed']}/{v['total']}" for k, v in b["per_category"].items()}}
summary = {}
for stage in ["pretrain", "sft", "dpo", "distill"]:
    entry = {}
    entry.update(stage_summary(stage))
    entry.update(log_stats(stage))
    entry.update(battery(stage))
    summary[stage] = entry
probe_rows = [json.loads(l) for l in open(os.path.join(RUN, "probe", "train_log.jsonl"))]
summary["probe"] = {"tokens_per_sec": probe_rows[-1]["tokens_per_sec"], "steps": len(probe_rows)}
tool = os.path.join(RUN, "distill", "tool_eval.json")
if os.path.exists(tool):
    t = json.load(open(tool))
    summary["distill"]["tool_format_rate"] = t["format_rate"]
    summary["distill"]["tool_accuracy"] = t["accuracy"]
with open(os.path.join(RUN, "results_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
PY
echo "DONE: $RUN/results_summary.json"
