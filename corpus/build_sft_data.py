"""Assemble the SFT / DPO / distillation training files.

Inputs:
  * corpus/teacher_output.jsonl (optional) — lines produced by the teacher
    step, in the schemas declared in corpus/teacher_prompts.json:
      SFT line: {"id","prompt","response"}
      DPO line: {"id","prompt","chosen","rejected"}
  * If that file is absent, a small FALLBACK set is built from the template
    examples defined in this file. Fallback rows carry "source": "fallback"
    so a real run can never silently pass them off as teacher data.

Always added (authored for this project):
  * tool-call SFT examples: arithmetic questions answered ONLY with a strict
    `CALL calculator {"expression": "..."}` line.
  * distillation trace examples: short worked arithmetic traces ending in the
    same tool-call line (used by distill_tool_experiment.py).

Outputs (under --out-dir, default corpus/data/):
  sft.jsonl       {"prompt","response","source"}
  dpo.jsonl       {"prompt","chosen","rejected","source"}
  distill.jsonl   {"prompt","response","source"}
"""
import argparse
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))

# --- Fallback template examples (authored here; used only for local smoke) ---
FALLBACK_SFT = [
    ("What is the capital of France?", "The capital of France is Paris."),
    ("List the four seasons.", "Spring, summer, autumn, winter."),
    ("Write a one-line birthday greeting.", "Happy birthday! Wishing you a wonderful year ahead."),
    ("How many sides does a hexagon have?", "A hexagon has six sides."),
    ("Give a synonym for 'happy'.", "A synonym for 'happy' is 'joyful'."),
    ("Explain what a library is in one sentence.", "A library is a place where people can borrow books and read."),
    ("What colour do blue and yellow paint make?", "Mixing blue and yellow paint gives green."),
    ("Count backwards from five.", "5, 4, 3, 2, 1."),
]
FALLBACK_DPO = [
    ("What is the capital of Italy?", "Rome.", "The capital of Italy is Rome, which is also famous for pasta, scooters, ancient ruins, the Vatican, football clubs, gelato, and many other things besides."),
    ("Describe a dog in one sentence.", "A dog is a loyal domestic animal often kept as a pet.", "Dogs are animals. They have four legs. They bark. People keep them as pets and they are very popular around the world."),
    ("List three primary colours.", "Red, blue, yellow.", "Red, blue, yellow, green, purple."),
]

TOOL_EXPRESSIONS = [
    ("What is 7 plus 5?", "7 + 5"), ("What is 12 minus 4?", "12 - 4"),
    ("What is 6 times 9?", "6 * 9"), ("What is 48 divided by 8?", "48 / 8"),
    ("What is 15 plus 27?", "15 + 27"), ("What is 100 minus 37?", "100 - 37"),
    ("What is 11 times 11?", "11 * 11"), ("What is 144 divided by 12?", "144 / 12"),
    ("What is 23 plus 18?", "23 + 18"), ("What is 9 times 7?", "9 * 7"),
    ("What is 81 divided by 9?", "81 / 9"), ("What is 56 minus 19?", "56 - 19"),
]


def tool_call_line(expr):
    return 'CALL calculator {"expression": "%s"}' % expr


def build(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    teacher_path = os.path.join(HERE, "teacher_output.jsonl")
    sft, dpo = [], []
    if os.path.exists(teacher_path):
        with open(teacher_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "response" in row:
                    sft.append({"prompt": row["prompt"], "response": row["response"], "source": "teacher"})
                elif "chosen" in row and "rejected" in row:
                    dpo.append({"prompt": row["prompt"], "chosen": row["chosen"],
                                "rejected": row["rejected"], "source": "teacher"})
        print(f"teacher_output.jsonl found: {len(sft)} SFT, {len(dpo)} DPO rows")
    else:
        sft = [{"prompt": p, "response": r, "source": "fallback"} for p, r in FALLBACK_SFT]
        dpo = [{"prompt": p, "chosen": c, "rejected": r, "source": "fallback"} for p, c, r in FALLBACK_DPO]
        print("teacher_output.jsonl absent: using clearly-marked FALLBACK template set")

    # Tool-call SFT mix (authored): arithmetic answered only via the call line.
    for q, expr in TOOL_EXPRESSIONS:
        sft.append({"prompt": q, "response": tool_call_line(expr), "source": "tool_template"})

    # Distillation traces (authored): brief worked reasoning, then the call.
    rng = random.Random(7)
    distill = []
    for q, expr in TOOL_EXPRESSIONS:
        trace = (f"To answer this I use the calculator tool with the expression {expr}. "
                 + tool_call_line(expr))
        distill.append({"prompt": q, "response": trace, "source": "trace_template"})
    rng.shuffle(distill)

    def dump(name, rows):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {name}: {len(rows)} rows")

    dump("sft.jsonl", sft)
    dump("dpo.jsonl", dpo)
    dump("distill.jsonl", distill)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(HERE, "data"))
    a = ap.parse_args()
    build(a.out_dir)
