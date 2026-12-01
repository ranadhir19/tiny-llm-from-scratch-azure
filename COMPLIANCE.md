# IP / Legal Compliance Record — tiny-llm-from-scratch-azure

Written 2026-11-30, before any publication. Full entry: brand goal's
IP_LEGAL_COMPLIANCE_LEDGER (2026-11-10), addendum for this deliverable.

1. **Name** — `tiny-llm-from-scratch-azure`, descriptive coined name for
   this project. Collision-checked 2026-11-30: GitHub `in:name` search
   returned 0 hits.
2. **Originality** — the idea (train a tiny language model end-to-end and
   measure what each training stage buys) was inspired by an external
   teaching project, taken as IDEA ONLY under the reference rule. No
   external project's name, code, structure, data, or wording is used.
   All code (tokenizer, model, training scripts, battery, corpus
   scripts), all seed prompts, all battery items, and all copy in this
   tree were authored for this deliverable.
3. **Copy/text** — README, RUN_PACKAGE, EXERCISE, and all docs authored
   for this deliverable. The README RESULTS section contains only
   placeholders until the real Azure run fills them; no results are
   invented.
4. **LICENSE** — MIT, Copyright (c) 2026 Ranadhir Ghosh, at repo root.
5. **Dependencies** — PyTorch (BSD-3-Clause) is the only runtime
   dependency, installed from the official CPU wheel index. No other
   third-party packages.
6. **Vendored assets & data** — none committed. Pretraining texts are
   public-domain Project Gutenberg editions, fetched at run time by
   `corpus/download_corpus.py` (source URLs + byte counts recorded in
   the generated manifest). SFT/DPO answers for the full run are
   synthetic teacher data (Azure AI Foundry gpt-5-mini), disclosed in
   README.md; the in-tree fallback set is authored here and labelled.
7. **Secrets/PII + employer-reference scan** — validate.py's secrets
   scan: 0 hits. The standing employer-reference scanner (kept in the
   workspace watch folder, outside this tree) on the exact tree:
   0 candidate hits, 0 real hits.
8. **Validation** — `validate.py` OVERALL PASS (5/5): structure, frozen
   battery hash, parameter count 15,741,696 (within 5–25M), secrets
   scan, and a full micro end-to-end smoke run on CPU.
9. **Read-back** — not applicable yet: nothing has been published or
   pushed. This record covers the local, push-ready tree only.
