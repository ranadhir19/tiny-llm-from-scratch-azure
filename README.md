# tiny-llm-from-scratch-azure

**I trained a language model from scratch — and measured what each stage
actually buys.**

This repository is the companion artefact for the Deep Dive episode of the
same name on *The Architect's AI Workshop*. It trains one small
decoder-only Transformer end-to-end — tokenizer, pretraining, supervised
fine-tuning (SFT), preference optimisation (DPO), and a distillation /
tool-use sub-experiment — and evaluates **the same frozen 40-prompt
battery after every stage**, so the contribution of each stage is a
measured number rather than a vibe.

Everything is original code in plain PyTorch, deliberately small enough
to run on CPU. Nothing here is a clone of any existing teaching project:
the tokenizer, model, corpus handling, battery, and text were all written
for this project.

## What is measured

| Stage | Question it answers |
|---|---|
| Pretrain | What does next-token training on ~0.85 MB of public-domain text buy on its own? |
| SFT | What does a small set of chat-formatted examples add — instruction following, format? |
| DPO | What do chosen/rejected preference pairs change, measurably? |
| Distill + tool use | Do short teacher traces teach a strict `CALL calculator {...}` tool format, and does the emitted call produce the right number? |

The battery (`battery/battery.json`, frozen by SHA-256 in
`battery/FROZEN.md`) has 40 prompts across completion coherence, corpus
factual recall, instruction following, format compliance, arithmetic
tool-calls, and refusal-of-nonsense sanity. Scoring is deterministic —
exact match, substring, regex, or executing the emitted tool call. There
is no LLM judge.

## Layout

- `tokenizer/` — original byte-level BPE trainer (target vocab 4096), save/load.
- `model/` — original decoder-only Transformer: pre-norm blocks, RoPE,
  GELU MLP, weight tying. Default config: d_model 384, 8 layers, 6 heads,
  context 256 (15,741,696 parameters in the full-run configuration;
  `count_parameters()` prints the exact count at every training start).
- `corpus/` — scripts only, no dataset payloads committed.
  `download_corpus.py` fetches four named Project Gutenberg texts
  (Alice's Adventures in Wonderland; A Christmas Carol; The Tale of Peter
  Rabbit; Grimms' Fairy Tales) into `pretrain.txt` with a manifest.
  `teacher_prompts.json` holds the original seed prompts;
  `build_sft_data.py` assembles the SFT/DPO/distill files.
- `train_pretrain.py`, `train_sft.py`, `train_dpo.py` — one script per
  stage, JSON-configured, checkpointed, resumable, with per-step JSONL
  logs (loss, tokens seen, elapsed seconds, tokens/sec).
- `distill_tool_experiment.py` — continued SFT on teacher traces, then
  the deterministic tool-call evaluation.
- `battery/` — the frozen battery and its evaluator (hash-verified).
- `run_all.sh` + `RUN_PACKAGE.md` — the one-command Azure run package.
- `EXERCISE.md` — the predict-then-verify exercise sheet.
- `validate.py` — the deploy gate: structure, battery hash, parameter
  count, secret scan, and a full micro smoke run on CPU.

## Reproduce

Local smoke (minutes, tiny config, proves the whole chain runs):

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
python3 validate.py
```

Full run (Azure VM, CPU): transfer this tree, place the teacher output at
`corpus/teacher_output.jsonl` (see below), then:

```bash
bash run_all.sh
```

See `RUN_PACKAGE.md` for done-criteria and the files to return.

## Results

Filled in from the real Azure run recorded in
`runs/full/results_summary.json`. Placeholders below are intentional —
no number in this section exists until the run produces it.

- Timing probe: 1,783.6 tokens/sec
- Pretrain — wall clock 7 h 21 min (26,444 s), loss 8.14 → 0.09, battery 4/40
- SFT — wall clock 3 min 55 s, battery 1/40
- DPO — wall clock 3 min 59 s, battery 2/40
- Distill/tool — wall clock 61 s, battery 1/40, tool-call format rate 0%, tool accuracy 0%

### What the run actually showed

Read the numbers the way the battery forces you to. Pretraining worked:
the model learned its corpus (loss 8.14 → 0.09 over 6,000 steps, about
139 passes over 353,145 tokens) and produces fluent corpus-style text,
scoring 4/40 — it passes a couple of completions, one factual recall,
and one refusal, and nothing else. Every post-training stage then made
the measured score *worse or no better*. SFT drove its loss from 15.24
to 0.0002 on just 72 examples — pure memorisation — and the model's
generations collapsed into degenerate token loops, so the battery fell
to 1/40. DPO (2/40) and the distillation/tool stage (1/40, tool format
rate 0%) started from that collapsed checkpoint and never recovered it.
The honest headline is not "each stage adds capability"; it is that at
this scale, with these settings, the fine-tuning stages destroyed more
than they taught — and the only reason that is visible at all is that
the same frozen battery was scored after every stage. Full per-stage
artefacts are in `runs/full/` (`results_summary.json`, per-stage
`stage_summary.json`, `train_log.jsonl`, and the four battery reports
with every item's raw reply).

## Teacher disclosure

The seed prompts in `corpus/teacher_prompts.json` were written for this
project. The SFT answers and DPO chosen/rejected responses used in the
full run are **synthetic data generated with Azure AI Foundry
gpt-5-mini**, produced by a separate step and supplied as
`corpus/teacher_output.jsonl`. If that file is absent, the data builder
falls back to a tiny, clearly-marked template set so the pipeline can be
smoke-tested — fallback data is labelled `"source": "fallback"` in every
row and must never be reported as teacher data.

## Honest limits

This is a teaching artefact, not a capability claim. The model is 15.7M
parameters trained on under a megabyte of 19th-century children's and
classic literature, on CPU. It will complete text in the style of its
corpus and learn narrow, measured behaviours from a few dozen fine-tuning
examples. It will not answer general questions, reason, or chat usefully.
The point of the project is the measurement discipline — one frozen
battery, one stage at a time — not the model.

## Licence

MIT — see `LICENSE`. Copyright (c) 2026 Ranadhir Ghosh. The pretraining
texts are public-domain Project Gutenberg editions; PyTorch is BSD-licensed.
