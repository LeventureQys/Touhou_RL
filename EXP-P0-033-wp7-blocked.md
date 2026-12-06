# EXP-P0-033 — WP7 random/still S1N blocked

- Date: 2026-11-08
- Provider/model: DeepSeek / DeepSeek v4.1 flash
- Requested target: correct WSL launcher + real shadow environment; WP7 random/still S1N one game
- Runner: `tools/rl/v400_bench_run.py`
- Attempt: `--agent random --suite S1N --seed 1000`
- Human reference: `.tmp_v400_wp7_final_human_reference_missing.json` (intentionally absent)
- Exit code: **3**
- Runner output: `{"status": "blocked", "reason": "human_reference.json is missing; supply a real human reference"}`

## Disposition

**BLOCKED.** The required `human_reference.json` is missing. Per fail-closed policy, no real episode was attempted and no scoreboard/score/episode result was written. The bounded runner correctly exited 3 in read-only missing-reference mode.

A real human reference must be supplied before any scoreboard write or WP7 episode attempt can be accepted.
