# v4.9.0 ENS-001 — execution record (evaluation-only ensemble of v4.5.0's three seeds)

Preregistration: [`PREREGISTRATION_ENS_001.md`](../PREREGISTRATION_ENS_001.md) (FROZEN 2026-11-21).
This file is the executor's record: **raw data, gates, counts, paths, hashes**.
**No statistics were run here** — no interval, no p-value, no significance claim (§8.5 says why,
and §9 lists what this file therefore does not claim).

Executor: `tools/rl/v490_ens_eval.py` (new, sha256
`3588de46dd48111fc33483fc32f6b3f28019809bbdd2bdbb3fee0a93bd18c8b2`, 55,345 bytes).
Everything else is imported, nothing re-implemented:

| imported from | what |
| --- | --- |
| `tools/rl/v450_cf_label.py` | `load_policy` (`v431_arm_a.Policy(106, 64)`), `arm_a().build_features` (the frozen 106-dim vector), `start_parent` (parked shadow parent + HELLO/prefix/PARK/DEBUG gates), `prepare_data_dir` (generated + inspected muted `th08.cfg`), `check_engine`, `prepare_env`, `policy_action`, `features_sha256`, `quantiles`, `DEV_WINDOWS`, `DECISIONS`, `N_CAND`, `SCHEMA_EVAL` |
| `tools/rl/v432_fork_arm.py::run_episode` | the evaluation episode (SPAWN → decisions × 2 frames → QUIT, R24's death rule, always `QUIT`), reached through `v450_cf_label.m432()` so it is the same object v4.5.0 used |
| `v432_fork_arm.py --mode fidelity --seeds 12` | the D3 gate, run as a separate command **before** any evaluation; this executor only verifies its report |
| `touhou_rl/v420/contracts.py` | `assert_seed_allowed(seed, "train")` on every window |

---

## 0. Bottom line (raw counts only)

| arm | successes / episodes | rate | prereg §2 criterion | raw verdict |
| --- | --- | --- | --- | --- |
| **ensemble greedy (P2)** | **0 / 1,200** | **0.0000 %** | success windows ≥ 3 / 4 | **0 / 4** |
| **ensemble stochastic (P1)** | **141 / 1,200** | **11.7500 %** | pooled rate > 13.4444 % (v4.5.0) | **11.7500 % ≤ 13.4444 %** |

Both P1 and P2 are false on the raw counts; prereg §2.2's **S-worse** branch is therefore the one
its decision table selects ("集成无效；下一轮回到单模型 + 数据/观测改进"). That mapping is the
frozen table's, not an inference of this file — no test was run.

Gates: **D3 fidelity 5/5 PASS**; **three ckpt sha256 3/3 match** `v4.5.0/evidence/CF/train_index.json`;
**audio 31/31 `th08.cfg` muted, 0 audible**; **harness control 4/4** reproduces v4.5.0 §5.1.

---

## 1. Steps, exit codes, wall clock

All engine work ran under WSL, repo at `/mnt/d/WorkShop/Touhou_RL` (= `D:\WorkShop\Touhou_RL`),
engine `/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern`
(sha256 `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`, re-checked on every
run by `v450_cf_label.check_engine`), venv `/root/v400-venv/bin/python` (Python 3.10.12,
torch 2.14.1, numpy 2.2.6). Work directory: `.tmp_v490_ens/`.

| # | step | command | rc | wall |
| --- | --- | --- | --- | --- |
| 1 | **D3 fidelity gate** | `v432_fork_arm.py --mode fidelity --seeds 12 --work-dir .tmp_v490_ens/d3 --out .tmp_v490_ens/d3/fidelity.json` | **0** | 6.256 s (gate body 5.375 s) |
| 2 | ckpt sha256 assertion (inside every later step) | `v490_ens_eval.py --mode control` first | **0** | — |
| 2b | **harness control** (extra, not in the prereg; §2.3) | `v490_ens_eval.py --mode control --tag control-final` | **0** | 14.607 s |
| — | smoke (1 episode/window, pipeline check) | `v490_ens_eval.py --mode eval --mode-kind greedy --episodes 1 --tag smoke-greedy --out …/smoke_greedy_dev.jsonl` | 0 | 12.554 s |
| 3a | **greedy evaluation, attempt 1** | `v490_ens_eval.py --mode eval --mode-kind greedy --episodes 300 --tag prod-greedy-ens` | 0 | 187.515 s |
| 4a | **stochastic evaluation, attempt 1** | `v490_ens_eval.py --mode eval --mode-kind stochastic --episodes 300 --tag prod-stochastic-ens` | 0 | 289.738 s |
| 3b | **greedy evaluation, final script** | `… --mode-kind greedy --episodes 300 --tag prod2-greedy-ens` | **0** | 231.787 s |
| 4b | **stochastic evaluation, final script** | `… --mode-kind stochastic --episodes 300 --tag prod2-stochastic-ens` | **0** | 375.493 s |
| 5 | disagreement assembly + recount | `v490_ens_eval.py --mode assemble` | **0** | 0.135 s |
| 6 | audio audit (own dirs) | `v490_ens_eval.py --mode audit` | **0** | < 1 s |
| 7 | publish | `v490_ens_eval.py --mode publish` | **0** | < 1 s |

**Every production step rc = 0.** Steps 3a/4a and 3b/4b are two complete evaluation passes; see
§8.4 — attempt 1 was produced by script revision `2b2ade63138636eb…`, which differs from the final
revision only in the *disagreement writer* and the *assembler* (never in the decision path), and
**both passes give the same counts in every cell**. The published rows are attempt 2's (final
script). Attempt 1's files are kept under `.tmp_v490_ens/first_attempt/`.

Wall clock: **20:11:38 → 20:31** (Asia/Shanghai). The D3 gate ran 20:13:27 → 20:13:56 (three
consecutive invocations, §8.1); the two evaluation passes started at 20:16:51 and 20:23:59 (run
summaries' `created_at`); assembly / control / audit / publish ran 20:30 → 20:31. Engine time of the
published pass ≈ 10.7 min.

---

## 2. Gates

### 2.1 D3 fidelity (`v432_fork_arm.py --mode fidelity --seeds 12`, rc = 0)

Report: `.tmp_v490_ens/d3/fidelity.json` (26,618 bytes, sha256
`cbf104d64afdc787bb18d50fb8409207128b7ef0b30d7c3c8b8517139bde7bed`, created
2026-11-21T20:13:56+0800; copy of record: [`fidelity_d3.json`](fidelity_d3.json)).

| assertion | passed |
| --- | --- |
| 1 `HELLO` role = shadow | true |
| 2 `DEBUG` threads = 1 before and after PARK | true |
| 3 prefix walk: 2,165 recorded checkpoints, 0 mismatches, final frame 8,663 | true |
| 4 R24's 18 constant candidates, `first_death_offset` 18/18 | true |
| 5 `PARK` → `OK park=1 template=1 pid=79033 frame=8663` | true |

`all_pass = true`, `verdict = "PASS: §2.1-§2.5 hold on this binary and data dir"`.
Prefix walk 2,165 hashes in 2.434 s, 0 mismatches, `reset_hash 83d953750afaea5a` =
`reset_hash_expected`; after PARK the untouched parent re-stepped one frame and reproduced the
recorded frame-8,664 hash `3ee412312d87c336` (`post_park_parent.match = true`). The duplicate-spawn
traces (18 candidates re-run in a second child) are bitwise identical for all 18
(`bitwise_identical = true`, 0 hash mismatches).

### 2.2 The three checkpoints (asserted before every engine start)

| seed | file | bytes | sha256 | `train_index.json` key | match |
| --- | --- | --- | --- | --- | --- |
| 0 | `.tmp_v450_cf/ckpt/seed0/round2.pt` | 34,387 | `4abee069d087872e0a2d726cc975850d760e90a705ddcbee60ea91268e5e61dc` | `runs.seed0_round2.ckpt.sha256` | ✔ |
| 1 | `.tmp_v450_cf/ckpt/seed1/round2.pt` | 34,387 | `a93746bb5d123165e77e0271edfc1efcdb21931e9e2d706e5a22d613c5476ca4` | `runs.seed1_round2.ckpt.sha256` | ✔ |
| 2 | `.tmp_v450_cf/ckpt/seed2/round2.pt` | 34,387 | `c69960fcbbd888e9b252d3fa685c22a6730f8dd637dcfc9edab45491d218fa01` | `runs.seed2_round2.ckpt.sha256` | ✔ |

Registered in `Document/Update/Alpha/v4.5.0/evidence/CF/train_index.json`
(sha256 of that index is recorded in [`ensemble_weights.json`](ensemble_weights.json) as
`ckpt_assertion.registered_in_sha256`). The checkpoints are **read only** here: never copied into
`.tmp_v490_ens`, never moved, never rewritten; a mismatch raises and the run exits 2 before any
engine starts.

### 2.3 Harness control (extra; not a prereg criterion)

Four episodes, one per dev window, with **seed0 alone** and `v450_cf_label.policy_action(...,
"greedy")` — i.e. v4.5.0's own code path — compared with the frozen v4.5.0 §5.1 greedy numbers
(RUN.md §5.1: 0/300 mean 102.0, 300/300, 300/300, 0/300 mean 32.0):

| window | return_decisions | survived | v4.5.0 §5.1 | match |
| --- | --- | --- | --- | --- |
| 11 | 102.0 | false | 0/300, mean 102.0 | ✔ |
| 12 | 300.0 | true | 300/300 | ✔ |
| 17 | 300.0 | true | 300/300 | ✔ |
| 18 | 32.0 | false | 0/300, mean 32.0 | ✔ |

`all_match = true`, 14.607 s, report [`control.json`](control.json). This is what makes the
ensemble numbers comparable at all: features, 2-frame decisions, PARK and the death rule reproduce
v4.5.0 **exactly** on the same four windows before the ensemble is measured.

---

## 3. The ensemble rule actually executed (prereg §1)

For **every decision** the executor computes the frozen 106-dim vector once
(`v431_arm_a.build_features`) and feeds that **same** array to all three members:

```
z_ens(c) = (z_0(c) + z_1(c) + z_2(c)) / 3        c = 0..17, float32, seed order 0,1,2
greedy     : argmax_c z_ens(c), ties → the smallest c (exact float equality, explicit)
stochastic : torch.multinomial(softmax(z_ens / 1.0, -1), 1, generator=G)
```

* `argmax_smallest` is implemented explicitly (max, then `list.index`) because `torch.argmax`
  makes no promise about which of several equal maxima it returns; prereg §1 fixes "ties → smallest".
* `G` is one `torch.Generator` per run, `manual_seed(-993)`, i.e. v4.5.0's rule `seed * 1000 + 7`
  evaluated at the **ensemble sentinel seed −1** (`-1 * 1000 + 7 = -993`). It is consumed
  sequentially over windows and episodes, exactly like v4.5.0's single-model runs.
* No parameter was trained, loaded with different weights, or changed: the members are the three
  round-2 `state_dict`s verbatim (`policy.eval()`, no dropout in `Policy`, so the logits are
  deterministic given the feature vector).
* Per-window parents: 4 parked shadow parents per pass (`start_parent`), each passing
  `HELLO role=shadow`, 2,165/2,165 prefix checkpoints 0 mismatches, `PARK frame=8663`,
  `DEBUG threads=1` (`gate.all_pass = true` in all 8 parents of the two published passes); the
  per-window gate block is in each run summary and `cfg_muted = true` in all 8.

---

## 4. Evaluation (prereg §1), dev windows 11/12/17/18

One parked parent per window, `run_episode` verbatim (2 frames/decision, 300-decision cap, always
`QUIT`), **300 episodes per window** for both kinds — 1,200 rows each, 2,400 episodes total.
Row files use v4.5.0's schema `v450-cf-eval/1` and its field names/meanings, with
`seed = -1`, `policy_seed = -1`, `ckpt_sha256 = null` marking the ensemble (§8.3).
All 2,400 rows have `invalid = false`, and step 5 recounts every count from the raw `.jsonl`
before the summaries are trusted.

### 4.1 P2 — greedy (deterministic)

| window | successes / 300 | mean return | `first_death_offset` | distinct outcomes |
| --- | --- | --- | --- | --- |
| 11 | **0 / 300** | 56.0 | 112 | 1 |
| 12 | **0 / 300** | 116.0 | 233 | 1 |
| 17 | **0 / 300** | 36.0 | 73 | 1 |
| 18 | **0 / 300** | 31.0 | 63 | 1 |
| **pooled** | **0 / 1,200 = 0.0000 %** | — | — | 4 distinct (1 per window) |

`distinct_outcomes = 1` in all four cells: within a window all 300 rows are the same episode, so the
greedy evidence is **4 distinct outcomes**, not 1,200 independent samples (prereg §4).

**Success windows: 0 / 4** (prereg §2.1 needs ≥ 3/4; v4.5.0 single-model had 2/4).
Note that on w12 and w17 — the two windows where seed0's greedy alone walks all 300 decisions — the
ensemble's greedy dies after **116** and **36** decisions: the mean-logit argmax does not inherit
either member's safe path there.

### 4.2 P1 — stochastic (`softmax(z_ens / 1.0)`)

| window | successes / 300 | rate | mean return | median return | `first_death_offset` median | distinct outcomes |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | **6 / 300** | 2.00 % | 57.7033 | 43.5 | 87 | 79 |
| 12 | **54 / 300** | 18.00 % | 170.6567 | 143.0 | 262 | 137 |
| 17 | **75 / 300** | 25.00 % | 147.3767 | 71.0 | 127 | 113 |
| 18 | **6 / 300** | 2.00 % | 45.8500 | 33.0 | 67 | 63 |
| **pooled** | **141 / 1,200** | **11.7500 %** | — | — | — | — |

Prereg P1's threshold is **> 13.4444 %** (v4.5.0's best single-model value, 484/3,600); the raw
pooled count is **141/1,200 = 11.7500 %**, so P1 is **not** met on the counts. Sampler and generator
seed are recorded in the run summary and in [`ensemble_weights.json`](ensemble_weights.json).

---

## 5. Raw side-by-side with v4.5.0 (no test, no interval)

| policy | greedy successes | greedy rate | greedy success windows | stochastic successes | stochastic rate |
| --- | --- | --- | --- | --- | --- |
| **v4.5.0 single model** (3 seeds, 12 (seed,window) cells) | 900 / 3,600 | 25.0000 % | **2 / 4** (w12, w17) | 484 / 3,600 | **13.4444 %** |
| **v4.9.0 ensemble** (one policy, 4 windows) | 0 / 1,200 | 0.0000 % | **0 / 4** | 141 / 1,200 | **11.7500 %** |
| `C-fair` uniform random (v4.3.2, frozen reference quoted from the prereg §1) | — | — | — | 14 / 1,200 | 1.1667 % |

The two arms do **not** share a denominator: v4.5.0's 3,600 rows are 3 policies × 4 windows (the 900
greedy "successes" are 3 distinct deterministic cells repeated 300×), while the ensemble is one
policy over 4 windows. The v4.5.0 row is quoted from
[`../v4.5.0/evidence/CF/RUN.md`](../../../v4.5.0/evidence/CF/RUN.md) §5.1/§5.2, not re-measured here.

Per-window stochastic counts, side by side (v4.5.0: 900 episodes per window over 3 seeds; ensemble:
300 per window):

| window | v4.5.0 (3 seeds) | v4.9.0 ensemble |
| --- | --- | --- |
| 11 | 23 / 900 (2.56 %) | 6 / 300 (2.00 %) |
| 12 | 159 / 900 (17.67 %) | 54 / 300 (18.00 %) |
| 17 | 271 / 900 (30.11 %) | 75 / 300 (25.00 %) |
| 18 | 31 / 900 (3.44 %) | 6 / 300 (2.00 %) |

---

## 6. Model-disagreement diagnostic (explanatory, **not** a criterion)

For every decision of every episode, each member's own argmax is computed on the identical 106-dim
vector (ties → smallest index); `all_three_agree` counts decisions where all three argmax values are
identical. Prereg §2 defines no threshold, gate or verdict on this file.

| window | kind | decisions | all three agree | rate | pairwise 0-1 / 0-2 / 1-2 | distinct-argmax 1/2/3 |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | greedy | 17,100 | 1,200 | 7.0175 % | 15.79 / 14.04 / 8.77 % | 1,200 / 3,000 / 12,900 |
| 12 | greedy | 35,100 | 7,500 | 21.3675 % | 41.88 / 26.50 / 39.32 % | 7,500 / 15,300 / 12,300 |
| 17 | greedy | 11,100 | 0 | 0.0000 % | 2.70 / 8.11 / 2.70 % | 0 / 1,500 / 9,600 |
| 18 | greedy | 9,600 | 0 | 0.0000 % | 50.00 / 0.00 / 0.00 % | 0 / 4,800 / 4,800 |
| 11 | stochastic | 17,605 | 2,282 | 12.9622 % | 41.89 / 24.56 / 15.29 % | 2,282 / 7,544 / 7,779 |
| 12 | stochastic | 51,443 | 6,054 | 11.7684 % | 29.62 / 19.81 / 31.12 % | 6,054 / 23,273 / 22,116 |
| 17 | stochastic | 44,438 | 896 | 2.0163 % | 17.32 / 7.86 / 12.30 % | 896 / 13,967 / 29,575 |
| 18 | stochastic | 14,049 | 1,171 | 8.3351 % | 27.87 / 23.74 / 11.14 % | 1,171 / 5,303 / 7,575 |
| **all** | **both** | **200,435** | **19,103** | **9.5308 %** | — | — |
| — | greedy pooled | 72,900 | 8,700 | 11.9342 % | — | — |
| — | stochastic pooled | 127,535 | 10,403 | 8.1570 % | — | — |

Reading aid only, no verdict: the three members agree on **9.53 %** of all 200,435 decisions, and on
w17/w18 — the two windows where the ensemble greedy dies inside 40 decisions — they **never** all
agree in the greedy trajectory (0 / 11,100 and 0 / 9,600). Caveat: the greedy rows are one
deterministic trajectory repeated 300×, so their decision counts are not independent samples.

The full per-window and per-episode tallies (counts, pairwise agreement, per-member argmax
histograms, 300 per-episode rows per window and kind) are in
[`disagreement.json`](disagreement.json).

---

## 7. Artifacts

Copy of record: `Document/Update/Alpha/v4.9.0/evidence/ENS/`. Every file's sha256, its byte size,
the path **and** sha256 of its source under `.tmp_v490_ens/` are in [`manifest.json`](manifest.json).

| file | bytes | sha256 |
| --- | --- | --- |
| `eval_greedy.jsonl` | 787,443 | `7c82e743ba6826f8d6ee1867fb0f076eb67eabae6eec44413a2e5e89190db0f3` |
| `eval_stochastic.jsonl` | 791,315 | `616e29567c9ad99c366db8105b1633d3d251a238f6fbfb7154ec4eca91b55f63` |
| `ensemble_weights.json` | 5,817 | `6ce241fc768d9c303a32b603e6d974d015cdad67b7ac3619cef066d4ab80eb5b` |
| `disagreement.json` | 13,569 | `2cb3984f19767ea5e859c01ef375f63557173685840af3e6f2ea22f6f966d518` |
| `fidelity_d3.json` (copy of the D3 gate report) | 26,618 | `cbf104d64afdc787bb18d50fb8409207128b7ef0b30d7c3c8b8517139bde7bed` |
| `audio_audit.json` | 3,775 | `6978745c2ab98dfffbeb8dae9b1da421a7207c8f8c03a618e6489209eb351ac1` |
| `control.json` (harness control, §2.3) | 4,027 | `6f5370faf55d4fc4a492c7bf90de25b681b154ef74a5bdcf42b152b51f5d87eb` |
| `RUN.md` | this file | see `manifest.json` |

Sources kept under `.tmp_v490_ens/` (not published, listed for reproducibility):
`eval/ens/eval_{greedy,stochastic}_dev.jsonl` (+ `.summary.json` 227,564 / 228,700 bytes, sha256
`4cf9555fc3e42842…` / `907304ed7b8219c1…`), `disagreement/disagreement_{greedy,stochastic}.json`
(208,067 / 208,961 bytes — the incremental tallies, now complete for all four windows),
`disagreement/disagreement_*_complete.json` (208,802 / 209,704 bytes — the same tallies plus
provenance, which is what `disagreement.json` was built from), `d3/fidelity.json`,
`control/control.json`, `runs/<tag>/run.log` (one per step), `data/<tag>/w{11,12,17,18}/`
(private engine data dirs), `first_attempt/` (§8.4).

Row schema (one JSON object per line, `schema = v450-cf-eval/1`, v4.5.0's verbatim):
`baseline{captured frame/deaths/lives/stage} ckpt_sha256(null) decision_frames decisions_cap
decisions_executed episode error first_death_frame first_death_offset frames handle invalid mode
mode_kind parent_alive policy_seed(-1) quit_reply return_decisions schema seed(-1) spawn_ms
spawn_reply split survived template terminal wall_s window`.
`ckpt_sha256` is `null` because one string cannot describe a three-checkpoint policy — the three
hashes are in `ensemble_weights.json` and in every run summary (§8.3).

---

## 8. Deviations and notes (all of them)

1. **D3 was invoked three times.** All three returned the same 5/5 PASS (retained reports:
   `d3/fidelity_run1.json`, `d3/fidelity_run2.json`, and `d3/fidelity.json` = the one published).
   The first two invocations' **shell** exit codes were not captured: the outer wrapper expanded
   `$?` itself (`echo RC=True`), so the gate was invoked once more with the exit code captured
   properly (`RC=0`) before any evaluation started. No evaluation ran before a PASS.
2. **`--mode control` is new and is not a prereg endpoint.** Four episodes (seed0, greedy) against
   v4.5.0 §5.1's frozen numbers, §2.3. It produces no evaluation row and is published only as
   `control.json`. It exists because a negative ensemble result is only interesting if the harness
   is demonstrably able to reproduce the baseline.
3. **`policy_seed = -1` / `seed = -1` / `ckpt_sha256 = null`** in the eval rows. The brief allowed
   either `policy_seed = -1` or a new `ensemble: true` field; this executor used `policy_seed = -1`
   (the first option) and added **no** new row field. `seed` follows `policy_seed` (there is no
   single training seed), and `ckpt_sha256` is `null` because a single hash cannot name a 3-ckpt
   policy; the three hashes live in `ensemble_weights.json`, in `manifest.json` and in each run
   summary. A reader who needs per-row provenance should join on the run summary's
   `ckpt_assertion` block.
4. **A writer bug in the incremental disagreement file, and two evaluation passes.** In evaluation
   pass 1 (`script_sha256 2b2ade63138636eb…`) the per-kind incremental file
   `disagreement/disagreement_<kind>.json` was rewritten with a fresh dict at the end of **each**
   window, so it ended up holding only window 18. **No tally was lost**: the same `Disagreement`
   object's `summary()` was also stored per window in that run's eval summary
   (`per_window.<w>.disagreement`), which had all four windows. The writer was fixed
   (`windows_block` accumulates) and `--mode assemble` now sources the per-window tallies from the
   eval summary, cross-checks them against the incremental file, and writes
   `disagreement_*_complete.json` with the provenance. **Both evaluations were then re-run end to
   end with the final script revision** (`3588de46dd4811fc…`), so every published row comes from
   the final code, and the two passes are a determinism check:
   greedy 0/1,200 both times with identical per-window returns 56/116/36/31 and identical
   disagreement counts; stochastic 141/1,200 both times with identical per-window 6/54/75/6 and
   identical disagreement counts. Pass 1's files are preserved under `.tmp_v490_ens/first_attempt/`
   (including the single-window incremental files), not published.
5. **No statistics (and therefore no Clopper-Pearson interval).** Prereg §2.1 asks for a
   Clopper-Pearson 95 % interval around P1's pooled rate; the executing brief for this round says
   *raw data and evidence only, no statistical inference*. This file reports **141 / 1,200** and the
   frozen threshold and leaves the interval, and any test, to the independent analysis pass — the
   same division of labour v4.5.0 used (its `analysis.json` / `ANALYSIS.md` are deliberately absent
   from its evidence dir). `analysis.json` / `ANALYSIS.md` are therefore absent here too.
6. **Two evaluations ran concurrently.** Greedy and stochastic each started their own four parked
   parents; the two passes overlapped (as v4.5.0's three seed pipelines did). Only timing is
   affected: every episode is a `fork()` of a parked template, and the stochastic stream is
   generator-seeded, which is why the two full passes agree exactly (§8.4).
7. **Other agents' engine processes were running throughout** (93–99 `th08-modern` processes from
   `.tmp_v480_hz`, `.tmp_v470_bcrl`, … in `pgrep -af th08-modern` before and during this run). They
   were never touched; no process outside `.tmp_v490_ens` was signalled, and `pkill` was never used.
   This is the reason the wall clock per step varies (e.g. greedy 187.5 s vs 231.8 s for the same
   1,200 episodes).
8. **Audio (AGENTS.md §9.3).** Every engine start went through v4.5.0's `build_private_data_dir`:
   a freshly generated `th08.cfg` (`v400_make_cfg.py --out`), inspected (`--inspect --json`) and
   **refused** unless `musicMode = playSounds = musicVolume = sfxVolume = 0`; `SDL_AUDIODRIVER=dummy`
   and no `DISPLAY`/`WAYLAND_DISPLAY` (recorded as `launch_env` in every summary and in the D3
   report). The final audit of **this run's own** data dirs (`audio_audit.json`, run after the last
   engine start): **31 `th08.cfg` found, 31 decoded, 31 muted, 0 audible**, rc 0. The shared audit
   script was not used because it writes a fixed path
   (`Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json`); `--mode audit` decodes the
   same four fields into this run's own file.
9. **Writes.** New: `tools/rl/v490_ens_eval.py`, `Document/Update/Alpha/v4.9.0/evidence/ENS/**`,
   `.tmp_v490_ens/**`. Nothing under `touhou_rl/**`, `tools/rl/v43*.py`, `tools/rl/v45*.py`, other
   `Document/Update/Alpha/**` directories, `.tmp_v450_cf/**` or
   `/root/Touhou_RL/third_party/**` was written, moved, deleted or overwritten; the three
   checkpoints and `.tmp_v450_cf` are read only. No `git add` / `git commit`.
10. **Three published files are extra relative to the brief's list**: `fidelity_d3.json`,
    `audio_audit.json`, `control.json`. They are raw gate/audit/control output (no analysis), and
    are included because §2.1/§2.3/§8.8 cite them; v4.5.0 published the D3 and audio reports too.

---

## 9. What this file does not claim (prereg §4)

* **Not** "the ensemble is a better learning method" — nothing was trained; it is an execution-side
  rule over three frozen checkpoints.
* **Not** any cross-tape generalisation — only the four dev windows 11/12/17/18, at one starting
  frame (8,663) and one segment length (600 frames / 300 decisions).
* **Not** 1,200 independent samples for greedy — those rows are 4 deterministic outcomes repeated
  300× each.
* **Not** any pixel-arm conclusion.
* **Not** any statistical statement: no interval, no p-value, no significance, no "trend". The
  only comparison offered is the raw side-by-side of §5, plus the frozen thresholds' arithmetic in
  §0.
