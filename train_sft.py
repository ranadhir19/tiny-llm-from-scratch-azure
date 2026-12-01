"""Supervised fine-tuning on chat-formatted examples.

Starts from a pretraining checkpoint. Prompt tokens are masked (-100);
loss is computed on completions only. Config (JSON): tokenizer_path,
data_path, init_checkpoint, out_dir, epochs or steps, batch_size, lr, seed.
Same JSONL logging discipline as pretraining.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from chat_data import encode_example, load_jsonl
from common import JsonlLogger, load_checkpoint, load_json, save_checkpoint, set_seed
from tokenizer.bpe import ByteBPE, PAD


def collate(batch, ctx_len):
    maxlen = max(len(ids) for ids, _ in batch)
    xs, ys = [], []
    for ids, labels in batch:
        pad = maxlen - len(ids)
        xs.append(ids + [PAD] * pad)
        ys.append(labels + [-100] * pad)
    return torch.tensor(xs), torch.tensor(ys)


def run_sft(cfg):
    set_seed(cfg.get("seed", 1234))
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    tok = ByteBPE.load(cfg["tokenizer_path"])
    model, _ = load_checkpoint(cfg["init_checkpoint"])
    ctx_len = model.cfg.ctx_len
    rows = load_jsonl(cfg["data_path"])
    examples = [encode_example(tok, r["prompt"], r["response"], ctx_len) for r in rows]
    examples = [e for e in examples if any(l != -100 for l in e[1])]
    print(f"sft examples: {len(examples)}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-4))
    bs = cfg.get("batch_size", 8)
    steps = cfg.get("steps", len(examples) * cfg.get("epochs", 3) // max(bs, 1) + 1)
    logger = JsonlLogger(os.path.join(out_dir, "train_log.jsonl"))
    rng = torch.Generator().manual_seed(cfg.get("seed", 1234))
    model.train()
    t0 = time.time()
    step = 0
    done = False
    while not done:
        order = torch.randperm(len(examples), generator=rng).tolist()
        for i in range(0, len(order) - bs + 1, bs):
            batch = [examples[j] for j in order[i:i + bs]]
            x, y = collate(batch, ctx_len)
            _, loss = model(x, targets=y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            ntok = int(sum(l != -100 for _, labs in batch for l in labs))
            logger.log(step, loss.item(), ntok)
            if step % 20 == 0:
                print(f"step {step}/{steps} loss {loss.item():.4f}")
            if step >= steps:
                done = True
                break
    save_checkpoint(os.path.join(out_dir, "ckpt_final.pt"), model, opt, step)
    logger.close()
    summary = {"stage": cfg.get("stage_name", "sft"), "steps": step,
               "examples": len(examples), "wall_clock_s": round(time.time() - t0, 2)}
    with open(os.path.join(out_dir, "stage_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    run_sft(load_json(args.config))


if __name__ == "__main__":
    main()
