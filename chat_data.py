"""Chat formatting shared by SFT, DPO and distillation.

Format (plain text, no special tokens beyond <eos>):
    User: {prompt}
    Assistant: {response}<eos>
For SFT the prompt tokens are masked with -100 so loss is computed on the
completion only.
"""
import json

from tokenizer.bpe import EOS


def format_prompt(prompt):
    return f"User: {prompt}\nAssistant:"


def encode_example(tok, prompt, response, ctx_len):
    p_ids = tok.encode(format_prompt(prompt) + " ")
    r_ids = tok.encode(response) + [EOS]
    ids = (p_ids + r_ids)[:ctx_len]
    labels = ([-100] * len(p_ids) + r_ids)[:ctx_len]
    return ids, labels


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
