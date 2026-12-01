# Azure Run Package

Everything needed to run the full experiment on a fresh Ubuntu VM. No
GitHub, no cloud provisioning from inside the package: the repo tree is
transferred to the VM as-is and one script does the rest.

## Exact commands

```bash
# on the VM, from the transferred repo root:
bash run_all.sh
```

That single command:

1. Installs the CPU PyTorch wheel if `torch` is not importable.
2. Downloads the four named Project Gutenberg texts and builds
   `corpus/data/pretrain.txt` + `manifest.json`.
3. Builds SFT/DPO/distill data. If `corpus/teacher_output.jsonl` was
   transferred with the tree, it is used; otherwise the clearly-marked
   fallback template set is used (a real measurement run must include the
   teacher file — see README "Teacher disclosure").
4. Trains the byte-level BPE tokenizer (vocab 4096).
5. Runs a 300-step **timing probe** at the full model size and prints the
   measured tokens/sec.
6. Runs the scaled pipeline in order — pretrain (6,000 steps) → battery →
   SFT (300 steps) → battery → DPO (200 steps, beta 0.1) → battery →
   distillation/tool experiment → battery — and writes
   `runs/full/results_summary.json`.

Re-running `bash run_all.sh` is safe: each finished stage has a
`runs/full/<stage>.done` marker and is skipped; deleting a marker (and the
stage's outputs) re-runs just that stage.

## Expected runtime class

CPU-only, honest small scale. The probe measures the actual machine, but
the expected class on a typical 8–16 vCPU Azure VM is:

- Timing probe (300 steps): a few minutes.
- Pretrain (6,000 steps, ~14M-parameter model, batch 32 × ctx 256):
  roughly 2–6 hours depending on vCPU count.
- SFT + DPO + distill + four battery passes: under 1 hour combined.
- **Whole run: expect an overnight-class job of roughly 3–7 hours.** If the
  probe prints under ~1,500 tokens/sec, scale expectations accordingly
  (pretrain alone would exceed 9 hours) and consider a larger VM rather
  than fewer steps, so the stage comparison stays as designed.

## Done criteria

The run is done when **all** of the following exist:

- `runs/full/results_summary.json` with entries for `probe`, `pretrain`,
  `sft`, `dpo`, and `distill`, each stage carrying its wall-clock, loss
  first/last (where applicable), and battery total + per-category scores.
- `runs/full/battery_{pretrain,sft,dpo,distill}.json` (four files).
- `runs/full/distill/tool_eval.json` with the tool-call format rate and
  accuracy.
- Per-stage `train_log.jsonl` files and `ckpt_final.pt` checkpoints.

## Result files to return

Return the whole `runs/full/` directory's JSON files (logs and summaries —
checkpoints only if asked): `results_summary.json`, the four battery
JSONs, `distill/tool_eval.json`, every `stage_summary.json`, and every
`train_log.jsonl`. These fill the RESULTS placeholders in `README.md`.
