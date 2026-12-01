"""Distillation + tool-use sub-experiment.

(a) Continued SFT on teacher-trace examples (corpus/data/distill.jsonl):
    short worked traces that end in a strict tool-call line. This stands in
    for distilling a teacher's reasoning traces into the tiny model.
(b) Deterministic tool-call evaluation: arithmetic questions are posed in
    chat format; the model's greedy reply must be exactly one
    `CALL calculator {"expression": "..."}` line. The emitted call is
    executed with the AST-whitelisted evaluator in common.safe_eval_expr
    and scored by exact numeric correctness. No LLM judge anywhere.

Config (JSON): tokenizer_path, data_path (distill traces), init_checkpoint,
out_dir, steps, lr, seed, eval_questions (optional override count).
Writes out_dir/tool_eval.json and out_dir/stage_summary.json.
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from chat_data import format_prompt
from common import load_json, safe_eval_expr, set_seed
from corpus.build_sft_data import TOOL_EXPRESSIONS, tool_call_line
from tokenizer.bpe import ByteBPE, EOS
from train_sft import run_sft

CALL_RE = re.compile(r'^CALL calculator \{"expression": "([^"]+)"\}$')


def score_tool_calls(model, tok, questions):
    model.eval()
    results = []
    for q, expr in questions:
        prompt = format_prompt(q) + " "
        ids = torch.tensor([tok.encode(prompt)])
        out = model.generate(ids, max_new=40, eos_id=EOS, greedy=True)
        reply = tok.decode(out[0, ids.shape[1]:].tolist()).strip()
        m = CALL_RE.match(reply)
        ok, got = False, None
        if m:
            try:
                got = safe_eval_expr(m.group(1))
                ok = abs(got - safe_eval_expr(expr)) < 1e-9
            except ValueError:
                ok = False
        results.append({"question": q, "reply": reply, "format_ok": bool(m),
                        "correct": ok, "value": got})
    n = len(results)
    return {"n": n,
            "format_rate": sum(r["format_ok"] for r in results) / max(n, 1),
            "accuracy": sum(r["correct"] for r in results) / max(n, 1),
            "items": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_json(args.config)
    set_seed(cfg.get("seed", 1234))
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    # (a) continued SFT on the trace file, starting from the given checkpoint.
    sft_cfg = dict(cfg)
    sft_cfg["out_dir"] = os.path.join(out_dir, "distill_sft")
    sft_cfg["stage_name"] = "distill"
    run_sft(sft_cfg)

    # (b) tool-call evaluation on the distilled checkpoint.
    from common import load_checkpoint
    tok = ByteBPE.load(cfg["tokenizer_path"])
    model, _ = load_checkpoint(os.path.join(out_dir, "distill_sft", "ckpt_final.pt"))
    report = score_tool_calls(model, tok, TOOL_EXPRESSIONS)
    with open(os.path.join(out_dir, "tool_eval.json"), "w") as f:
        json.dump(report, f, indent=2)
    summary = {"stage": "distill_tool", "wall_clock_s": round(time.time() - t0, 2),
               "tool_format_rate": report["format_rate"], "tool_accuracy": report["accuracy"]}
    with open(os.path.join(out_dir, "stage_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
