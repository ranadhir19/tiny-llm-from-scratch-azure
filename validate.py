"""Deploy gate for tiny-llm-from-scratch-azure.

Checks, in order:
  1. structure      — every required file is present
  2. battery_hash   — battery/battery.json SHA-256 matches battery/FROZEN.md
  3. param_count    — the configured model (model/config.json) has
                      5M..25M unique parameters
  4. secrets_scan   — no secret-like patterns anywhere in the tree
  5. micro_smoke    — a full end-to-end micro run on CPU (tokenizer vocab
                      512, d_model 128, 2 layers; 60 pretrain steps, 10 SFT
                      steps, 10 DPO steps, battery eval on a subset):
                      losses finite, pretrain loss decreases, result files
                      are produced

Prints PASS/FAIL per check and exits non-zero on any failure.
Requires PyTorch (CPU wheel is enough).
"""
import hashlib
import json
import os
import re
import subprocess
import sys

sys.dont_write_bytecode = True  # keep the tree clean of __pycache__

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    return ok


REQUIRED = [
    "README.md", "LICENSE", "EXERCISE.md", "RUN_PACKAGE.md", "run_all.sh",
    "COMPLIANCE.md", "NAME_CHECK.md", "tests/test_smoke.py",
    "requirements.txt", "common.py", "chat_data.py",
    "tokenizer/bpe.py", "tokenizer/train_tokenizer.py", "tokenizer/__init__.py",
    "model/transformer.py", "model/__init__.py", "model/config.json",
    "corpus/download_corpus.py", "corpus/build_sft_data.py",
    "corpus/teacher_prompts.json",
    "train_pretrain.py", "train_sft.py", "train_dpo.py",
    "distill_tool_experiment.py",
    "battery/battery.json", "battery/FROZEN.md", "battery/eval_battery.py",
    "configs/pretrain.json", "configs/probe.json", "configs/sft.json",
    "configs/dpo.json", "configs/distill.json",
]


def check_structure():
    missing = [p for p in REQUIRED if not os.path.exists(os.path.join(ROOT, p))]
    return check("structure", not missing, f"missing={missing}" if missing else f"{len(REQUIRED)} files present")


def check_battery_hash():
    digest = hashlib.sha256(open(os.path.join(ROOT, "battery/battery.json"), "rb").read()).hexdigest()
    frozen = open(os.path.join(ROOT, "battery/FROZEN.md")).read()
    n = len(json.load(open(os.path.join(ROOT, "battery/battery.json")))["items"])
    return check("battery_hash", digest in frozen and n == 40, f"sha256={digest[:16]}... items={n}")


def check_param_count():
    sys.path.insert(0, ROOT)
    from model.transformer import ModelConfig, TinyDecoder, count_parameters
    cfg = ModelConfig(**json.load(open(os.path.join(ROOT, "model/config.json"))))
    n = count_parameters(TinyDecoder(cfg))
    return check("param_count", 5_000_000 <= n <= 25_000_000, f"parameters={n}")


SECRET_PATTERNS = [
    r"AKIA[0-9A-Z]{16}", r"sk-[A-Za-z0-9]{32,}", r"ghp_[A-Za-z0-9]{36}",
    r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----",
    r"(?i)(api[_-]?key|password|secret)\s*=\s*['\"][^'\"]{8,}['\"]",
]


def check_secrets():
    hits = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in ("runs", "__pycache__", ".git")]
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            try:
                text = open(p, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            for pat in SECRET_PATTERNS:
                if re.search(pat, text):
                    hits.append((os.path.relpath(p, ROOT), pat))
    return check("secrets_scan", not hits, f"hits={hits}" if hits else "0 hits")


MICRO_PARAGRAPH = (
    "Alice sat by the river bank and watched the water move slowly past the reeds. "
    "A white rabbit ran by with a waistcoat and a watch, and Alice followed it down "
    "a long hole into a hall of doors. In the garden the roses were painted red, and "
    "the Queen played croquet with flamingos for mallets. Scrooge sat counting his "
    "money in a cold room while the fog pressed against the window. Peter Rabbit "
    "squeezed under the gate into the garden and ate lettuces until he felt sick. "
    "The cat grinned from the branch of the tree and slowly vanished, beginning "
    "with the end of its tail and ending with the grin. "
)


def run(cmd):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise RuntimeError(f"command failed: {' '.join(cmd)}")
    return r.stdout


def check_micro_smoke():
    micro = os.path.join(ROOT, "runs", "micro")
    os.makedirs(micro, exist_ok=True)
    try:
        # Tiny corpus: the paragraph above repeated (authored for this gate).
        with open(os.path.join(micro, "corpus.txt"), "w") as f:
            f.write(MICRO_PARAGRAPH * 120)
        run([PY, "-m", "tokenizer.train_tokenizer", "--corpus", "runs/micro/corpus.txt",
             "--out", "runs/micro/tokenizer.json", "--vocab-size", "512"])
        run([PY, "corpus/build_sft_data.py", "--out-dir", "runs/micro"])
        run([PY, "train_pretrain.py", "--config", "configs/micro_pretrain.json"])
        run([PY, "train_sft.py", "--config", "configs/micro_sft.json"])
        run([PY, "train_dpo.py", "--config", "configs/micro_dpo.json"])
        run([PY, "battery/eval_battery.py", "--checkpoint", "runs/micro/dpo/ckpt_final.pt",
             "--tokenizer", "runs/micro/tokenizer.json", "--out", "runs/micro/battery_subset.json",
             "--limit", "8"])
    except Exception as e:  # noqa: BLE001 - gate must report, not crash
        return check("micro_smoke", False, f"error: {e}")
    def losses(stage):
        rows = [json.loads(l) for l in open(os.path.join(micro, stage, "train_log.jsonl"))]
        return rows[0]["loss"], rows[-1]["loss"]
    import math
    ok, details = True, []
    for stage in ("pretrain", "sft", "dpo"):
        first, last = losses(stage)
        finite = math.isfinite(first) and math.isfinite(last)
        ok &= finite
        details.append(f"{stage} {first:.3f}->{last:.3f}")
        if stage == "pretrain":
            ok &= last < first
            details[-1] += " (decreasing)" if last < first else " (NOT decreasing)"
    batt = json.load(open(os.path.join(micro, "battery_subset.json")))
    files_ok = batt["total_items"] == 8 and os.path.exists(os.path.join(micro, "dpo", "ckpt_final.pt"))
    ok &= files_ok
    details.append(f"battery subset {batt['total_passed']}/{batt['total_items']}")
    return check("micro_smoke", ok, "; ".join(details))


def main():
    check_structure()
    check_battery_hash()
    try:
        check_param_count()
    except Exception as e:  # noqa: BLE001
        check("param_count", False, f"error: {e}")
    check_secrets()
    try:
        check_micro_smoke()
    except Exception as e:  # noqa: BLE001
        check("micro_smoke", False, f"error: {e}")
    failed = [n for n, ok in RESULTS if not ok]
    print(f"\nOVERALL: {'PASS' if not failed else 'FAIL'} ({len(RESULTS) - len(failed)}/{len(RESULTS)} checks)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
