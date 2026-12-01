"""Direct Preference Optimisation on chosen/rejected pairs.

Starts from the SFT checkpoint; a frozen copy of that checkpoint is the
reference model. Loss = -logsigmoid(beta * ((logp_c - logp_r) -
(ref_logp_c - ref_logp_r))), summed over completion tokens only.
Config (JSON): tokenizer_path, data_path, init_checkpoint, out_dir, beta,
steps, batch_size, lr, seed. Same JSONL logging discipline.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F

from chat_data import encode_example, load_jsonl
from common import JsonlLogger, load_checkpoint, load_json, save_checkpoint, set_seed
from tokenizer.bpe import ByteBPE, PAD


def seq_logp(model, ids, labels):
    """Sum of log-probs over non-masked (completion) positions."""
    x = torch.tensor([ids])
    y = torch.tensor([labels])
    logits, _ = model(x)
    logp = F.log_softmax(logits[0, :-1], dim=-1)
    tgt = y[0, 1:]
    mask = tgt != -100
    picked = logp.gather(1, tgt.clamp(min=0).unsqueeze(1)).squeeze(1)
    return (picked * mask).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_json(args.config)
    set_seed(cfg.get("seed", 1234))
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    tok = ByteBPE.load(cfg["tokenizer_path"])
    model, _ = load_checkpoint(cfg["init_checkpoint"])
    ref, _ = load_checkpoint(cfg["init_checkpoint"])
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    ctx_len = model.cfg.ctx_len
    rows = load_jsonl(cfg["data_path"])
    pairs = []
    for r in rows:
        c = encode_example(tok, r["prompt"], r["chosen"], ctx_len)
        j = encode_example(tok, r["prompt"], r["rejected"], ctx_len)
        pairs.append((c, j))
    print(f"dpo pairs: {len(pairs)}")
    beta = cfg.get("beta", 0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 5e-5))
    steps = cfg.get("steps", 100)
    logger = JsonlLogger(os.path.join(out_dir, "train_log.jsonl"))
    rng = torch.Generator().manual_seed(cfg.get("seed", 1234))
    model.train()
    t0 = time.time()
    for step in range(steps):
        idx = int(torch.randint(len(pairs), (1,), generator=rng))
        (c_ids, c_lab), (j_ids, j_lab) = pairs[idx]
        with torch.no_grad():
            ref_c = seq_logp(ref, c_ids, c_lab)
            ref_j = seq_logp(ref, j_ids, j_lab)
        pol_c = seq_logp(model, c_ids, c_lab)
        pol_j = seq_logp(model, j_ids, j_lab)
        logits = beta * ((pol_c - ref_c) - (pol_j - ref_j))
        loss = -F.logsigmoid(logits)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        logger.log(step + 1, loss.item(), len(c_ids) + len(j_ids),
                   reward_margin=round(float(logits.detach()) / beta, 4))
        if (step + 1) % 20 == 0:
            print(f"step {step + 1}/{steps} loss {loss.item():.4f}")
    save_checkpoint(os.path.join(out_dir, "ckpt_final.pt"), model, opt, steps)
    logger.close()
    summary = {"stage": "dpo", "steps": steps, "pairs": len(pairs), "beta": beta,
               "wall_clock_s": round(time.time() - t0, 2)}
    with open(os.path.join(out_dir, "stage_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
