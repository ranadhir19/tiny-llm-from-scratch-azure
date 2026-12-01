# Exercise Sheet — Predict, Then Verify

The rule for both exercises: **write your prediction down before you run
anything.** A prediction you can be wrong about is the whole point.

## Exercise A — Vocab size and context length

Pick ONE change:

- **A1 (vocab):** retrain the tokenizer at vocab 1024 instead of 4096
  (`python3 -m tokenizer.train_tokenizer --vocab-size 1024`), or
- **A2 (context):** change `ctx_len` in `configs/probe.json` from 256 to
  128 (or 512).

Before running, write down:

1. Your predicted effect on **loss after the 300-step probe** (up, down,
   or unchanged — and roughly by how much), with your reasoning.
2. Your predicted effect on **tokens/sec** in the probe, with reasoning.
   (Hints to reason from, not answers: a smaller vocab shrinks the
   embedding and the output head but makes sequences longer in tokens;
   a longer context makes every attention step more expensive.)

Then run the included short config:

```bash
python3 train_pretrain.py --config configs/probe.json
```

Compare the probe log's first/last loss and final `tokens_per_sec`
against your prediction. Write one paragraph on what surprised you and
what mechanism explains it.

## Exercise B — Fix one bad behaviour with 20 DPO pairs

1. Run the battery against the SFT checkpoint and pick **one named bad
   behaviour** you can point at in the replies (for example: "answers a
   'city name only' question with a full paragraph", or "lists five
   items when three were asked for").
2. Write exactly **20 preference pairs** targeting that behaviour, in
   `corpus/data/dpo.jsonl` format:
   `{"prompt": ..., "chosen": <response without the behaviour>, "rejected": <response with the behaviour>, "source": "exercise"}`.
   Vary the prompts; do not copy one prompt twenty times.
3. Before training, write down your predicted battery change: which
   category moves, and by how many items.
4. Run DPO from the SFT checkpoint with your pairs, then re-run the
   battery. Report the before/after per-category and total scores next
   to your prediction, and one sentence on whether the fix generalised
   to prompts you did not train on or only memorised the twenty.
