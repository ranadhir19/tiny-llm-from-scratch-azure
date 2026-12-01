"""Shared helpers for the training scripts: config loading, JSONL logging,
checkpoint save/load, and deterministic seeding. Original code."""
import json
import os
import random
import time

import torch


def set_seed(seed=1234):
    random.seed(seed)
    torch.manual_seed(seed)
    # Cap intra-op threads: on shared/throttled CPU hosts, torch's default
    # thread count thrashes and can make tiny-model steps ~5x slower.
    torch.set_num_threads(2)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class JsonlLogger:
    """Append one JSON object per training step: step, loss, tokens_seen,
    elapsed_s, tokens_per_sec (plus any extras passed in)."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")
        self.t0 = time.time()
        self.tokens_seen = 0

    def log(self, step, loss, tokens_this_step, **extra):
        self.tokens_seen += tokens_this_step
        elapsed = time.time() - self.t0
        rec = {
            "step": step,
            "loss": round(float(loss), 5),
            "tokens_seen": self.tokens_seen,
            "elapsed_s": round(elapsed, 3),
            "tokens_per_sec": round(self.tokens_seen / max(elapsed, 1e-9), 1),
        }
        rec.update(extra)
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()
        return rec

    def close(self):
        self.f.close()


def save_checkpoint(path, model, optimizer, step, extra=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "step": step,
        "model_config": model.cfg.to_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    from model.transformer import ModelConfig, TinyDecoder
    model = TinyDecoder(ModelConfig.from_dict(ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def safe_eval_expr(expr: str):
    """Evaluate a small arithmetic expression with a strict AST whitelist.
    Returns a float, or raises ValueError for anything else."""
    import ast
    import operator

    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
           ast.USub: operator.neg, ast.UAdd: operator.pos}

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.operand))
        raise ValueError(f"disallowed expression element: {type(node).__name__}")

    return ev(ast.parse(expr, mode="eval"))
