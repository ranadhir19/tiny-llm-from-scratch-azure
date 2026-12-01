"""Pretraining: next-token prediction on the concatenated corpus.

Config (JSON): tokenizer_path, corpus_path, out_dir, model fields,
batch_size, steps, lr, seed, save_every, resume (optional checkpoint path).
Logs one JSONL line per step via common.JsonlLogger.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from common import JsonlLogger, load_json, save_checkpoint, set_seed
from model.transformer import ModelConfig, TinyDecoder, count_parameters
from tokenizer.bpe import ByteBPE


def get_batch(data, batch_size, ctx_len, rng):
    ix = torch.randint(len(data) - ctx_len - 1, (batch_size,), generator=rng)
    x = torch.stack([data[i:i + ctx_len] for i in ix.tolist()])
    y = torch.stack([data[i + 1:i + ctx_len + 1] for i in ix.tolist()])
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_json(args.config)
    set_seed(cfg.get("seed", 1234))
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    tok = ByteBPE.load(cfg["tokenizer_path"])
    with open(cfg["corpus_path"], encoding="utf-8", errors="replace") as f:
        text = f.read()
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    print(f"corpus tokens: {len(data)}")

    mcfg = ModelConfig(vocab_size=tok.vocab_size,
                       d_model=cfg.get("d_model", 384), n_layers=cfg.get("n_layers", 8),
                       n_heads=cfg.get("n_heads", 6), ctx_len=cfg.get("ctx_len", 256))
    model = TinyDecoder(mcfg)
    print(f"parameters: {count_parameters(model)}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 3e-4))

    start_step = 0
    resume = cfg.get("resume")
    if resume and os.path.exists(resume):
        ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"]); opt.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        print(f"resumed from {resume} at step {start_step}")

    steps = cfg.get("steps", 2000)
    bs = cfg.get("batch_size", 32)
    save_every = cfg.get("save_every", 500)
    rng = torch.Generator().manual_seed(cfg.get("seed", 1234))
    logger = JsonlLogger(os.path.join(out_dir, "train_log.jsonl"))
    model.train()
    t0 = time.time()
    for step in range(start_step, steps):
        x, y = get_batch(data, bs, mcfg.ctx_len, rng)
        _, loss = model(x, targets=y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        logger.log(step + 1, loss.item(), bs * mcfg.ctx_len)
        if (step + 1) % 50 == 0 or step == start_step:
            print(f"step {step + 1}/{steps} loss {loss.item():.4f}")
        if save_every and (step + 1) % save_every == 0:
            save_checkpoint(os.path.join(out_dir, f"ckpt_step{step + 1}.pt"), model, opt, step + 1)
    save_checkpoint(os.path.join(out_dir, "ckpt_final.pt"), model, opt, steps)
    logger.close()
    summary = {"stage": "pretrain", "steps": steps, "wall_clock_s": round(time.time() - t0, 2),
               "parameters": count_parameters(model), "corpus_tokens": int(len(data))}
    with open(os.path.join(out_dir, "stage_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
