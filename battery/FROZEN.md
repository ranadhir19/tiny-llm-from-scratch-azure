# Frozen battery

The prompt battery in `battery.json` is FROZEN for the stage comparison in this project. Any change to the file invalidates every score produced with it.

- File: `battery/battery.json`
- SHA-256: `faccc1c93870326f9e21434300fe74f1aec3f0172c9fdb43a26340dbbf999cc4`
- Frozen on: 2026-11-30
- Items: 40 (completion 8, factual 8, instruction 8, format 6, tool_call 6, refusal 4)
- Generation: greedy, max_new_tokens 48, seed 1234

`eval_battery.py` verifies this hash before scoring and refuses to run on a mismatch.
