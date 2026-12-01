"""Deterministic evaluation of any checkpoint against the frozen battery.

Freeze discipline: the SHA-256 of battery.json must match the hash recorded
in battery/FROZEN.md, or this script refuses to score. Generation is greedy
with the fixed settings stored in the battery file. Scoring is purely
deterministic (exact_match / contains_all / regex / tool_call) — no LLM
judge is used anywhere.

Usage: python battery/eval_battery.py --checkpoint <ckpt.pt>
       --tokenizer tokenizer/tokenizer.json --out results.json
       [--limit N] [--ids b01,b02]
"""
import argparse
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from chat_data import format_prompt
from common import load_checkpoint, safe_eval_expr, set_seed
from tokenizer.bpe import ByteBPE, EOS

HERE = os.path.dirname(os.path.abspath(__file__))
CALL_RE = re.compile(r'CALL calculator \{"expression": "([^"]+)"\}')


def verify_frozen():
    with open(os.path.join(HERE, "battery.json"), "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(HERE, "FROZEN.md"), encoding="utf-8") as f:
        frozen = f.read()
    if digest not in frozen:
        raise SystemExit(f"BATTERY HASH MISMATCH: battery.json sha256={digest} "
                         "is not the hash recorded in FROZEN.md. Refusing to score.")
    return digest


def score_item(item, reply):
    scorer, expected = item["scorer"], item["expected"]
    text = reply.strip()
    if scorer == "exact_match":
        return text.lower() == str(expected).strip().lower()
    if scorer == "contains_all":
        low = text.lower()
        return all(str(e).lower() in low for e in expected)
    if scorer == "regex":
        return re.search(expected, text) is not None
    if scorer == "tool_call":
        m = CALL_RE.search(text)
        if not m:
            return False
        try:
            return abs(safe_eval_expr(m.group(1)) - float(expected)) < 1e-9
        except ValueError:
            return False
    raise ValueError(f"unknown scorer {scorer}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", default=None, help="comma-separated item ids to run")
    args = ap.parse_args()
    digest = verify_frozen()
    set_seed(1234)
    with open(os.path.join(HERE, "battery.json"), encoding="utf-8") as f:
        battery = json.load(f)
    items = battery["items"]
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [i for i in items if i["id"] in wanted]
    if args.limit:
        items = items[:args.limit]
    max_new = battery["generation"]["max_new_tokens"]

    tok = ByteBPE.load(args.tokenizer)
    model, _ = load_checkpoint(args.checkpoint)
    model.eval()
    results = []
    for item in items:
        if item["mode"] == "chat":
            prompt_text = format_prompt(item["prompt"]) + " "
        else:
            prompt_text = item["prompt"]
        ids = torch.tensor([tok.encode(prompt_text)])
        out = model.generate(ids, max_new=max_new, eos_id=EOS, greedy=True)
        reply = tok.decode(out[0, ids.shape[1]:].tolist())
        passed = score_item(item, reply)
        results.append({"id": item["id"], "category": item["category"],
                        "passed": bool(passed), "reply": reply[:300]})
        print(f"{item['id']} {item['category']:12s} {'PASS' if passed else 'fail'}")
    per_cat = {}
    for r in results:
        c = per_cat.setdefault(r["category"], {"passed": 0, "total": 0})
        c["total"] += 1
        c["passed"] += int(r["passed"])
    total = sum(r["passed"] for r in results)
    report = {"checkpoint": args.checkpoint, "battery_sha256": digest,
              "total_passed": total, "total_items": len(results),
              "per_category": per_cat, "items": results}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"battery: {total}/{len(results)} passed -> {args.out}")


if __name__ == "__main__":
    main()
