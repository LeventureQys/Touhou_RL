# v6.0.0 OBS-PIPE-001 — execution record (K = 12 vs K = 48 on the v4.5.0 pipeline)

Preregistration: [`PREREGISTRATION_OBS_PIPE_001.md`](../PREREGISTRATION_OBS_PIPE_001.md)
(FROZEN 2026-11-22). This file is the executor's record: **raw data, gates, counts,
paths, hashes**. **No statistics were run here** — P1/P2/P3's tests belong to an
independent analysis pass, which is deliberately absent from this directory.

Executor: `tools/rl/v600_obs_pipe.py` (new). Everything else is imported or copied
verbatim from a pinned file; §2 lists exactly what and §8.1 explains the one copy.

---

## 0. Bottom line (raw counts only)

| arm | episodes | successes (`return_decisions == 300`) | rate | mean | median | distinct values |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **K = 12, stochastic** (same pipeline) | 3,600 | **484** | **13.4444 %** | 108.2825 | 53.0 | 241 |
| **K = 48, stochastic** | 3,600 | **426** | **11.8333 %** | 114.3894 | 69.0 | 259 |
| **K = 12, greedy** (12 deterministic cells) | 3,600 | **900** | **25.0000 %** | 163.25 | 162.0 | 10 |
| **K = 48, greedy** (12 deterministic cells) | 3,600 | **900** | **25.0000 %** | 135.25 | 92.0 | 8 |
| v4.5.0 `S` stochastic (frozen reference, §6) | 3,600 | 484 | 13.4444 % | 108.2825 | 53.0 | 241 |
| v4.5.0 `S` greedy (frozen reference, §6) | 3,600 | 900 | 25.0000 % | 163.25 | 162.0 | 10 |

Greedy success cells: **K = 12 → 3 / 12** `(s0,w12) (s0,w17) (s1,w17)`;
**K = 48 → 3 / 12** `(s0,w12) (s1,w17) (s2,w18)`. Same count, different cells.

Data: **5,166 states** (R0 1,202 / R1 2,077 / R2 1,887), all 18 candidates labelled
at H = 120, **92,988 labels**, every row storing **up to 64 raw live bullets**
(5,148 rows store all 64; the 18 others have 63 live bullets on screen).

Gates: D3 fidelity **5/5 PASS**; labeller selfcheck **18/18** (R24 bit for bit);
K = 12 feature equality **240/240** live + **240/240** through the stored row;
audio **85/85 `th08.cfg` muted**; own engine processes **0**.

**Pipeline fidelity (a raw datum, not a test).** The K = 12 arm is not merely
"close" to v4.5.0: its nine checkpoints are **bit-identical** to
`.tmp_v450_cf/ckpt/seed{0,1,2}/round{0,1,2}.pt` (9/9, §4.3), every per-window
state count and every per-cell evaluation statistic equals v4.5.0's
(`13.4444 %` / `25.0000 %` / `3 of 12` cells, §5, §6). So the prereg §2.1
`S-pipe` condition ("K = 12 < 5 %") was **not** met, and the K = 48 contrast is
read against a control that reproduces v4.5.0 exactly.

Prereg §2's endpoints as raw comparisons (§5, §6): **P1 does not hold**
(K = 48 11.8333 % is not > K = 12 13.4444 %); **P2 does not hold** (3 cells is not
> 3 cells); **P3 holds** (K = 12 = 13.4444 %). Per §2.1's table that combination
is the **S-fail** row; no test, interval or p-value is claimed or needed for that
reading.

---

## 1. Steps, exit codes, wall clock

All engine work ran under WSL (Ubuntu 2), repo at `/mnt/d/WorkShop/Touhou_RL`,
engine `/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern`
(sha256 `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`,
verified before every mode), venv `/root/v400-venv/bin/python`
(Python 3.10.12, torch 2.14.1+cu130, numpy 2.2.6).

| # | step | command | rc | wall |
| --- | --- | --- | --- | --- |
| 1 | D3 fidelity gate | `v432_fork_arm.py --mode fidelity --seeds 12 --work-dir .tmp_v600_obsp/d3 --out .tmp_v600_obsp/d3/fidelity.json` | 0 | 7.904 s (gate 6.798 s) |
| 2 | preflight (pins/dims) | `v600_obs_pipe.py --mode preflight` | 0 | 2.07 s |
| 3 | labeller selfcheck + K=12 equality | `v600_obs_pipe.py --mode selfcheck --equiv-rows 240` | 0 | 18.184 s |
| 4 | collect seed0 R0 | `v600_obs_pipe.py --mode collect --seed 0 --round 0` | 0 | 175.75 s |
| 5 | collect seed0 R1 | `… --seed 0 --round 1` | 0 | 416.69 s |
| 6 | collect seed0 R2 | `… --seed 0 --round 2` | 0 | 369.32 s |
| 7 | collect seed1 R0 | `… --seed 1 --round 0` | 0 | 395.22 s |
| 8 | collect seed1 R1 | `… --seed 1 --round 1` | 0 | 734.47 s |
| 9 | collect seed1 R2 | `… --seed 1 --round 2` | 0 | 470.01 s |
| 10 | collect seed2 R0 | `… --seed 2 --round 0` | 0 | 274.77 s |
| 11 | collect seed2 R1 | `… --seed 2 --round 1` | 0 | 476.52 s |
| 12 | collect seed2 R2 | `… --seed 2 --round 2` | 0 | 572.17 s |
| 13 | train K=12 | `… --mode train --k 12 --seed {0,1,2} --round {0,1,2}` (9 runs) | 0 ×9 | 0.37–1.10 s each |
| 14 | train K=48 | `… --mode train --k 48 --seed {0,1,2} --round {0,1,2}` (9 runs) | 0 ×9 | 0.41–1.31 s each |
| 15 | merge + label stats | `… --mode merge` | 0 | ~2 s |
| 16 | train summary | `… --mode train-summary` | 0 | < 1 s |
| 17 | eval K=12 stochastic | `… --mode eval --k 12 --mode-kind stochastic --seed {0,1,2}` | 0 ×3 | 321.74 / 379.43 / 288.37 s |
| 18 | eval K=48 stochastic | `… --mode eval --k 48 --mode-kind stochastic --seed {0,1,2}` | 0 ×3 | 462.41 / 316.69 / 472.75 s |
| 19 | eval K=48 greedy | `… --mode eval --k 48 --mode-kind greedy --seed {0,1,2}` | 0 ×3 | 527.16 / 518.86 / 496.95 s |
| 20 | eval K=12 greedy | `… --mode eval --k 12 --mode-kind greedy --seed {0,1,2}` | 0 ×3 | 632.67 / 599.89 / 501.29 s |
| 21 | eval merge | `… --mode eval-merge` | 0 | < 1 s |
| 22 | diagnostics | `… --mode diagnostics` | 0 | ~3 s |
| 23 | audio + process audit | `… --mode audit` | 0 | < 1 s |
| 24 | publish | `… --mode publish` | 0 | ~1 s |

**One non-zero exit occurred and is reported in full (§8.2)**: the first
`train_k12_s0_r0` returned **rc = 2** at 00:26:24 because a *pinned* import
(`tools/rl/v580_obs48.py`) was edited by a concurrent v5.8.0 process while this
round ran. It produced no artifact; the fix and the re-proof are in §8.1/§8.2.
Every other production step is rc = 0.

Wall clock: first command 00:16:50, first artifact (D3 report) 00:17:27, last
datum (`diagnostics.json`) 01:03:11, final audit 01:05:22, publish 01:05:5x
(Asia/Shanghai) → **≈ 46 min to the last datum, ≈ 49 min including the audit and
the publish**. `--mode audit` and `--mode publish` were re-run once at the end
(after the concurrent edits of §8.6) so that the published `audio_audit.json` and
`manifest.json` describe the final state; the numbers they contain are the same.
The 3-hour budget was never approached, so **no episode count was reduced**
(300 decisions × 300 episodes per cell was kept, prereg §3's fallback not used).

---

## 2. Gates

### 2.1 D3 fidelity — `v432_fork_arm.py --mode fidelity --seeds 12` (rc = 0)

`.tmp_v600_obsp/d3/fidelity.json` → published as [`fidelity_d3.json`](fidelity_d3.json)
(26,490 bytes, sha256 `efd73b483d89fc7df6850881f34f79ccefa4ea232cdf94f51b53692cfc8fe437`):

| assertion | passed |
| --- | --- |
| 1 `HELLO` role = shadow | true |
| 2 `DEBUG` threads = 1 before and after PARK | true |
| 3 prefix walk: 2,165 recorded checkpoints, 0 mismatches, final frame 8,663 | true |
| 4 R24's 18 constant candidates, `first_death_offset` **18/18** | true |
| 5 `PARK` → `OK park=1 … frame=8663` | true |

`all_pass = true`, gate wall 6.798 s. The parent also re-stepped one frame after
PARK and reproduced the recorded hash at frame 8,664.

### 2.2 Labeller selfcheck (prereg §2.1, S-label)

[`labeller_selfcheck.json`](labeller_selfcheck.json) — window 12, PARK at frame
8,663, the labeller's own `label_child` path at **H = 600**, 9,162 child reply
lines, digest `a0b4ab01442d941670aa2de27619a40759fb61eeb3da99c8b07b270eed65c7c4`,
label wall 2.9519 s:

| cand | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
| --- | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R24 | 195 | 124 | 58 | 306 | 286 | 201 | 315 | 310 | 176 | 256 | 118 | 60 | 361 | 286 | 269 | 520 | 391 | 304 |
| this labeller | 195 | 124 | 58 | 306 | 286 | 201 | 315 | 310 | 176 | 256 | 118 | 60 | 361 | 286 | 269 | 520 | 391 | 304 |
| match | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |

**18/18, `all_pass = true`, rc = 0.** All 18 children started at frame 8,663 and
their decoded `STATE` equalled the parked parent's state byte for byte
(`baseline_state_equal_parent` 18/18).

### 2.3 K = 12 feature equality (prereg §1 / §2)

On **240 live states** (window 12, from the parked parent, continuing after the
selfcheck) the K-parameterised `build_features_k(k=12)` was compared with the
frozen `tools/rl/v431_arm_a.py::build_features`:

| check | result |
| --- | --- |
| `np.array_equal` on live hazards | **240 / 240** |
| `features_sha256` on live hazards | **240 / 240** |
| shape = (106,) both sides | **240 / 240** |
| K = 12 feature recomputed **from the stored row** == stored `features_sha256_k12_ref` | **240 / 240** |
| K = 48 feature recomputed from the stored row == stored `features_sha256_k48` | **240 / 240** |
| K = 48 shape = (322,) | **240 / 240** |
| first mismatch | `null` |

Raw per-row evidence: [`selfcheck_equiv_rows.jsonl`](selfcheck_equiv_rows.jsonl)
(1,569,419 bytes, sha256 `a4fec4be3a91cb4a0a41c54a1af271d872a3273a952317ce467c979fa7f54ce2`,
240 rows, each with `frame`, `decision`, the three hashes, `array_equal`,
`shape_ok`, `bullets_stored` and the full stored `obs`). `all_pass = true`.

The same equality is enforced at **every** collect decision (the run aborts if the
two sha256 values differ) and at **every** train step (all 5,166 rows × both K
reproduced their recorded hashes before a gradient step: `feature_sha256_reproduced`
= 5,166/5,166 in all 18 reports; the K = 12 reports additionally record
`reference_sha256_reproduced` = 5,166/5,166 against `build_features`).

### 2.4 Preflight (pins + dimensions)

[`preflight.json`](preflight.json): every pinned import matched
(`all_match = true`), `feature_dim(12) = 106 = v431.feature_dim()`,
`feature_dim(48) = 322`.

---

## 3. Collection (prereg §1, v4.5.0 §2.2 protocol)

### 3.1 Protocol as executed

Three seeds × three DAgger rounds, each round **one trajectory per training
window** (13, 14, 15, 16) from a brand-new parked parent at frame 8,663 (2,165
prefix hashes verified, 0 mismatches in all 36 parents), `PARK` → 18 children one
at a time (spawn / hold one constant mask for H = 120 / quit) → the parent takes
the behaviour action for 2 frames → next decision, until death or 300 decisions.

Behaviour:
* **R0** — uniform random, one `random.Random(seed)` consumed decision by decision
  across windows 13→16 (v4.5.0 §2.2 verbatim);
* **R1** — round 0's **K = 12** greedy checkpoint; **R2** — round 1's **K = 12**
  greedy checkpoint (v4.5.0's DAgger chain; the K = 48 arm trains on the *same*
  rows, so the data is identical for both arms by construction);
* every label: `safe = alive_frames == H` at **H = 120** (checked for all 92,988
  labels; the run raises if `safe` and `alive_frames` ever disagree).

Per-state engine cost (18 × 120 child frames): mean **0.7271 s**, median 0.8238 s,
max 1.1707 s → H = 60 was **not** needed.

### 3.2 States and labels

| round | behaviour | states | labels | safe rate | all-unsafe states | all-safe states | alive frames mean/median |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| R0 | uniform random | 1,202 | 21,636 | 0.470142 | 325 | 4 | 84.338 / 106 |
| R1 | R0 policy greedy (K=12) | 2,077 | 37,386 | 0.559113 | 332 | 29 | 96.0313 / 120 |
| R2 | R1 policy greedy (K=12) | 1,887 | 33,966 | 0.579344 | 307 | 24 | 97.0402 / 120 |
| **total** | | **5,166** | **92,988** | 0.545802 | 964 | 57 | 93.6791 / 120 |

`alive_frames` histogram over all 92,988 labels (`edges` = exclusive upper bound):
`<1: 162, <12: 3,744, <24: 7,524, <48: 15,084, <60: 19,106, <120: 42,235,
>=120: 50,753`.

These are the same counts as v4.5.0 [CF/RUN.md §3.2](../CF/RUN.md): 1,202 / 2,077 /
1,887 states, safe 0.4701 / 0.5591 / 0.5793, all-unsafe 325 / 332 / 307,
all-safe 4 / 29 / 24, alive mean 84.34 / 96.03 / 97.04.

### 3.3 One trajectory per (seed, round, window)

| run | states | survived /4 | decisions per window (13/14/15/16) | mean cost/state | wall |
| --- | ---: | ---: | --- | ---: | ---: |
| s0 R0 | 262 | 0/4 | 76 / 61 / 56 / 69 | 0.6196 s | 175.75 s |
| s0 R1 | 545 | 0/4 | 138 / 145 / 141 / 121 | 0.7381 s | 416.69 s |
| s0 R2 | 495 | 0/4 | 62 / 196 / 114 / 123 | 0.7186 s | 369.32 s |
| s1 R0 | 545 | **1/4** | 117 / 39 / 89 / **300 ✔** | 0.6980 s | 395.22 s |
| s1 R1 | 918 | 0/4 | 201 / 177 / 247 / 293 | 0.7825 s | 734.47 s |
| s1 R2 | 629 | **1/4** | 46 / 154 / 129 / **300 ✔** | 0.7260 s | 470.01 s |
| s2 R0 | 395 | 0/4 | 102 / 101 / 92 / 100 | 0.6605 s | 274.77 s |
| s2 R1 | 614 | 0/4 | 163 / 147 / 127 / 177 | 0.7525 s | 476.52 s |
| s2 R2 | 763 | 0/4 | 201 / 243 / 150 / 169 | 0.7306 s | 572.17 s |

`survived` = "walked all 300 decisions". **All nine rows reproduce v4.5.0's
[CF/RUN.md §3.3](../CF/RUN.md) table line for line** (262/545/495 · 545/918/629 ·
395/614/763 states; the same per-window counts; s1 R0 and s1 R2 the only random/greedy
survivals at w16).

Per-window safe rates (states order 13/14/15/16) are in
[`labels_stats.json`](labels_stats.json) → `per_seed_round`; the pooled per-window
state counts are 13: 1,106 · 14: 1,263 · 15: 1,145 · 16: 1,652.

### 3.4 Raw bullets stored (prereg §1's single change)

Every labelled row stores **up to 64 live (lethal) bullets sorted by distance**,
plus `state`, the 4 nearest enemies, the nearest in-use laser and the engine's own
`bullet_count`/`laser_count`/`enemy_count`:

| quantity | mean | median | min | max |
| --- | ---: | ---: | ---: | ---: |
| `bullets_stored` (live bullets kept in the row) | 63.9965 | 64 | 63 | 64 |
| `live_bullets_available` (live bullets on screen) | 162.4671 | 164 | 63 | 232 |
| engine `bullet_count` (`HAZARDS nb`, the frozen globals term) | 169.9733 | 171.5 | 86 | 240 |

`bullets_stored` histogram: `<1: 0, <12: 0, <24: 0, <48: 0, <64: 18, >=64: 5,148`;
**5,148 / 5,166 rows store all 64** and the other 18 rows store 63 (their frame
carried only 63 live bullets). **All 5,166 states carry ≥ 48 live bullets**, so
K = 48 never pads; `rows_received_lt_engine_count = 0` (the parsed bullet rows
always cover the engine's own count). K = 12 reads the same rows' first 12 entries.

---

## 4. Training (prereg §1, v4.5.0 §2.3)

Per-candidate `BCEWithLogitsLoss` over 18 independent sigmoids; Adam lr = 1e-3,
batch = 256, **200 epochs, no early stopping, dev never read**; one seeded
permutation per epoch (`numpy.default_rng(seed)`); `torch.manual_seed(seed)` before
`Policy(dim, 64)`. Round *R* trains on rounds 0..*R* of that seed.

### 4.1 K = 12 (106 dims)

| seed | round | states | positive rate | loss epoch 1 → 200 | final BCE | train acc | ckpt sha256 |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| 0 | 0 | 262 | 0.395886 | 0.689696 → 0.326511 | 0.325956 | 0.862807 | `784a5f7ba2964f53…` |
| 0 | 1 | 807 | 0.484442 | 0.692936 → 0.320508 | 0.319997 | 0.851163 | `c0bd324acec21050…` |
| 0 | 2 | 1,302 | 0.501536 | 0.690503 → 0.356509 | 0.355300 | 0.834699 | `4abee069d087872e…` |
| 1 | 0 | 545 | 0.515698 | 0.697513 → 0.394349 | 0.393943 | 0.808665 | `aef780ca89c98d17…` |
| 1 | 1 | 1,463 | 0.568960 | 0.693003 → 0.404676 | 0.404250 | 0.808764 | `9f7a7bc820445229…` |
| 1 | 2 | 2,092 | 0.584528 | 0.688771 → 0.399123 | 0.398531 | 0.808928 | `a93746bb5d123165…` |
| 2 | 0 | 395 | 0.456540 | 0.694575 → 0.352869 | 0.352373 | 0.824894 | `4f380beb43806045…` |
| 2 | 1 | 1,009 | 0.498568 | 0.691936 → 0.340400 | 0.340157 | 0.829479 | `2f37152251b27c75…` |
| 2 | 2 | 1,772 | 0.532606 | 0.687518 → 0.351918 | 0.351421 | 0.832487 | `c69960fcbbd888e9…` |

Every row is v4.5.0 [CF/RUN.md §4](../CF/RUN.md) again (loss, BCE, accuracy and
ckpt prefix identical in all nine).

### 4.2 K = 48 (322 dims, same rows)

| seed | round | states | positive rate | loss epoch 1 → 200 | final BCE | train acc | ckpt sha256 |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| 0 | 0 | 262 | 0.395886 | 0.694502 → 0.230146 | 0.228905 | 0.897583 | `1440b2b9000e5f5d…` |
| 0 | 1 | 807 | 0.484442 | 0.692347 → 0.213694 | 0.213091 | 0.910505 | `6a3b9270f6fb260d…` |
| 0 | 2 | 1,302 | 0.501536 | 0.688110 → 0.247352 | 0.247079 | 0.886713 | `0115160bc259ea06…` |
| 1 | 0 | 545 | 0.515698 | 0.690567 → 0.274384 | 0.274021 | 0.883486 | `b8f9b47993e27d93…` |
| 1 | 1 | 1,463 | 0.568960 | 0.682644 → 0.269416 | 0.268746 | 0.882168 | `197d2f909fc3c731…` |
| 1 | 2 | 2,092 | 0.584528 | 0.677729 → 0.291304 | 0.290617 | 0.868600 | `96725704797c43b9…` |
| 2 | 0 | 395 | 0.456540 | 0.697020 → 0.242953 | 0.242353 | 0.895921 | `74130bbec74bce67…` |
| 2 | 1 | 1,009 | 0.498568 | 0.688069 → 0.244018 | 0.243034 | 0.890761 | `b018d8e332a48468…` |
| 2 | 2 | 1,772 | 0.532606 | 0.679786 → 0.245923 | 0.245350 | 0.893435 | `f7cf927cfa8af831…` |

K = 48 fits the training labels better than K = 12 in every cell (final BCE
0.2131–0.2906 vs 0.3200–0.4042; train accuracy 0.8686–0.9105 vs 0.8087–0.8628)
— a training-set datum only; no dev data was read.

### 4.3 Checkpoint identity against v4.5.0 (pipeline-fidelity datum)

`.tmp_v600_obsp/ckpt/k12/seed{0,1,2}/round{0,1,2}.pt` vs
`.tmp_v450_cf/ckpt/seed{0,1,2}/round{0,1,2}.pt`: **9 / 9 bit-identical**
(`784a5f7b…`, `c0bd324a…`, `4abee069…`, `aef780ca…`, `9f7a7bc8…`, `a93746bb…`,
`4f380beb…`, `2f371522…`, `c69960fc…`). The nine K = 48 checkpoints are all
different (0/9), as they must be (different input width). Recorded in
[`diagnostics.json`](diagnostics.json) → `ckpt_vs_v450`.

---

## 5. Evaluation (prereg §1, v4.5.0 §3.1): dev windows 11/12/17/18

Round-2 checkpoint of each seed; one parked parent per dev window (prefix walk,
PARK at 8,663); `v432_fork_arm.run_episode` verbatim (SPAWN → 300 decisions × 2
frames → QUIT, R24 death rule); **300 episodes per (seed, window)**, 300-decision
cap; `stochastic` = `torch.multinomial(softmax(z / 1.0))` with a `torch.Generator`
seeded `seed * 1000 + 7` (sequential over windows/episodes), `greedy` = argmax.
No episode was invalid (`invalid = 0` in all 14,400 rows).

### 5.1 K = 12, stochastic (3,600 episodes)

| seed | w11 | w12 | w17 | w18 | successes |
| --- | --- | --- | --- | --- | --- |
| 0 | 8 (mean 63.5) | 101 (196.9) | 106 (169.3) | 5 (45.5) | 220/1,200 |
| 1 | 4 (61.9) | 33 (116.4) | 96 (160.4) | 10 (49.0) | 143/1,200 |
| 2 | 11 (59.8) | 25 (167.5) | 69 (142.5) | 16 (66.6) | 121/1,200 |
| **by window** | **23/900** | **159/900** | **271/900** | **31/900** | **484/3,600 = 13.4444 %** |

### 5.2 K = 48, stochastic (3,600 episodes)

| seed | w11 | w12 | w17 | w18 | successes |
| --- | --- | --- | --- | --- | --- |
| 0 | 6 (mean 63.6) | 67 (204.3) | 26 (117.6) | 13 (84.1) | 112/1,200 |
| 1 | 8 (103.4) | 17 (108.7) | 89 (158.1) | 8 (49.3) | 122/1,200 |
| 2 | 4 (47.4) | 68 (189.1) | 77 (144.3) | 43 (102.7) | 192/1,200 |
| **by window** | **18/900** | **152/900** | **192/900** | **64/900** | **426/3,600 = 11.8333 %** |

### 5.3 Greedy, 12 deterministic cells

| seed | w11 | w12 | w17 | w18 | successes |
| --- | --- | --- | --- | --- | --- |
| **K=12** 0 | 0 (102) | **300 (300)** | **300 (300)** | 0 (32) | 600/1,200 |
| **K=12** 1 | 0 (60) | 0 (279) | **300 (300)** | 0 (38) | 300/1,200 |
| **K=12** 2 | 0 (31) | 0 (236) | 0 (59) | 0 (222) | 0/1,200 |
| **K=48** 0 | 0 (57) | **300 (300)** | 0 (148) | 0 (57) | 300/1,200 |
| **K=48** 1 | 0 (32) | 0 (182) | **300 (300)** | 0 (31) | 300/1,200 |
| **K=48** 2 | 0 (32) | 0 (119) | 0 (65) | **300 (300)** | 300/1,200 |

(numbers in brackets are the mean `return_decisions` of the 300 identical episodes;
`distinct_outcomes = 1` in every cell, so the 3,600 greedy rows are 12 distinct
outcomes repeated 300× — evidence of determinism, not 3,600 independent samples).

| arm | success cells | which cells |
| --- | ---: | --- |
| K = 12 greedy | **3 / 12** | (s0,w12) (s0,w17) (s1,w17) |
| K = 48 greedy | **3 / 12** | (s0,w12) (s1,w17) (s2,w18) |

K = 12's 12 cells and means are v4.5.0 [CF/RUN.md §5.1](../CF/RUN.md) exactly
(`0/102, 300/300, 300/300, 0/32`; `0/60, 0/279, 300/300, 0/38`;
`0/31, 0/236, 0/59, 0/222`).

---

## 6. Raw comparison (no test, no inference)

### 6.1 Pooled, side by side

| arm | n | successes | rate | mean | median | distinct | cells won |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v4.5.0 `S` stochastic (frozen) | 3,600 | 484 | 13.4444 % | 108.2825 | 53.0 | 241 | — |
| **K = 12 stochastic (this round)** | 3,600 | 484 | **13.4444 %** | 108.2825 | 53.0 | 241 | — |
| **K = 48 stochastic (this round)** | 3,600 | 426 | **11.8333 %** | 114.3894 | 69.0 | 259 | — |
| v4.5.0 `S` greedy (frozen) | 3,600 | 900 | 25.0000 % | 163.25 | 162.0 | 10 | 3/12 |
| **K = 12 greedy (this round)** | 3,600 | 900 | **25.0000 %** | 163.25 | 162.0 | 10 | 3/12 |
| **K = 48 greedy (this round)** | 3,600 | 900 | **25.0000 %** | 135.25 | 92.0 | 8 | 3/12 |
| `C-fair` uniform random (v4.3.2, frozen reference) | 1,200 | 14 | 1.1667 % | — | — | — | — |

Raw differences (arithmetic only): K=48 − K=12 stochastic success rate
**−0.016111**; mean **+6.1069**; median **+16.0**; greedy success cells **0**;
greedy pooled mean **−28.0**.

### 6.2 Per window / per seed (stochastic)

| window | K=12 | K=48 | difference |
| --- | ---: | ---: | ---: |
| w11 | 23/900 (2.5556 %) | 18/900 (2.0000 %) | −0.005556 |
| w12 | 159/900 (17.6667 %) | 152/900 (16.8889 %) | −0.007778 |
| w17 | 271/900 (30.1111 %) | 192/900 (21.3333 %) | −0.087778 |
| w18 | 31/900 (3.4444 %) | 64/900 (7.1111 %) | +0.036667 |

| seed | K=12 | K=48 | difference |
| --- | ---: | ---: | ---: |
| 0 | 220/1,200 (18.3333 %) | 112/1,200 (9.3333 %) | −0.090000 |
| 1 | 143/1,200 (11.9167 %) | 122/1,200 (10.1667 %) | −0.017500 |
| 2 | 121/1,200 (10.0833 %) | 192/1,200 (16.0000 %) | +0.059167 |

### 6.3 The v4.5.0 evidence rows, recomputed from the frozen files here

To show the K = 12 arm is compared against the same arithmetic, this executor
re-read `Document/Update/Alpha/v4.5.0/evidence/CF/eval_{stochastic,greedy}.jsonl`
(sha256 `daf41e4f…`, `db5aa756…`) and recomputed the pooled statistics with its own
formula: stochastic **484/3,600 = 13.4444 %, mean 108.2825, median 53.0,
distinct 241**; greedy **900/3,600 = 25.0000 %, mean 163.25, median 162.0,
distinct 10** — identical to the K = 12 arm above, as they must be, since the
arm's checkpoints are bit-identical (§4.3).

No p-value, interval, or robustness verdict is claimed in this file.

---

## 7. Artifacts

Copy of record: `Document/Update/Alpha/v6.0.0/evidence/OBSP/`. Every file's
sha256 **and** the sha256 of its source under `.tmp_v600_obsp/` is in
[`manifest.json`](manifest.json); the checkpoints stay in `.tmp_v600_obsp` and are
registered there too.

| file | bytes | sha256 |
| --- | ---: | --- |
| `labels_pipe.jsonl` (5,166 rows, 9 seed/round files concatenated) | 41,374,900 | `eeb2f9d6429dbc14…` |
| `labels_stats.json` | 16,382 | `6ca5caa1090e86a6…` |
| `merge.json` | 6,488 | `6481c990fee094c6…` |
| `labeller_selfcheck.json` | 17,676 | `540a5f1f7891d7b9…` |
| `selfcheck_equiv_rows.jsonl` (240 rows) | 1,569,419 | `a4fec4be3a91cb4a…` |
| `fidelity_d3.json` | 26,490 | `efd73b483d89fc7d…` |
| `preflight.json` | 4,103 | `ba2127cba7f379ad…` |
| `audio_audit.json` | 2,906 | `8072445ead0c8887…` |
| `train_summary.json` | 12,884 | `5922c5eaa090d931…` |
| `train_k12.json` / `train_k48.json` | 6,289 / 6,285 | `741412f1f187df3d…` / `25d8c0294113e939…` |
| `train_k{12,48}_seed{0,1,2}_round{0,1,2}.json` (18 per-seed reports) | ~4–5 KB each | see `manifest.json` |
| `collect_seed{0,1,2}_round{0,1,2}.json` (9 collect summaries) | 4–7 KB each | see `manifest.json` |
| `eval_k12_stochastic.jsonl` | 2,701,160 | `8a35fa1fb4e4052e…` |
| `eval_k48_stochastic.jsonl` | 2,702,567 | `48ff0f490cce68d5…` |
| `eval_k12_greedy.jsonl` | 2,685,981 | `727ca7aad667b93b…` |
| `eval_k48_greedy.jsonl` | 2,685,345 | `a371e1db4766aab1…` |
| `eval_k{12,48}_{stochastic,greedy}_seed{0,1,2}.summary.json` (12) | ~3 KB each | see `manifest.json` |
| `eval_merge.json` | 4,557 | `09fb8e57f3045d25…` |
| `diagnostics.json` | 40,341 | `7215fc5c0719985d…` |
| `RUN.md` | this file | see `manifest.json` |

Row schema of `labels_pipe.jsonl` (one JSON object per line,
`schema = v600-obsp-label/1`): `round seed window traj_index state_index decision
frame H features_sha256_k12_ref features_sha256_k12 features_sha256_k48 safe[18]
alive_frames[18] behavior behavior_action behavior_mask park_reply
child_replies_digest child_reply_lines children{handles,masks,frames_executed,
terminals,baseline_frames,wall_s,spawn_ok,quit_ok,baseline_frame_ok,
baseline_state_equal_parent,spawn_reply_example,quit_reply_example}
child_slots_used max_concurrent_children obs{state,hazards{frame,bullet_count,
laser_count,enemy_count,bullets[≤64],enemies[≤4],laser},
selection{max_bullets_stored,bullets_rows_received,live_bullets_available,
bullets_stored,enemies_stored,laser_stored}} state_reply(first decision of each
trajectory) label_wall_s`.

Checkpoints stay in `.tmp_v600_obsp/ckpt/k{12,48}/seed{0,1,2}/round{0,1,2}.pt`
(K = 12 files 34,387 bytes, K = 48 files 89,683 bytes):

```
k12/seed0/round0.pt  784a5f7ba2964f53515a22a34a907c74440da06b37be2935b192d4bd2f012347
k12/seed0/round1.pt  c0bd324acec210502ce39d8eb8c5b355745c2b99a7ffbe9c4626ffca87214da9
k12/seed0/round2.pt  4abee069d087872e0a2d726cc975850d760e90a705ddcbee60ea91268e5e61dc
k12/seed1/round0.pt  aef780ca89c98d170bd7adbac1dacd2ba77ae9554d7c4efe9f499ae97370c814
k12/seed1/round1.pt  9f7a7bc820445229848a190f7e7c173018d4a868395b39df79cad623119e4e4d
k12/seed1/round2.pt  a93746bb5d123165e77e0271edfc1efcdb21931e9e2d706e5a22d613c5476ca4
k12/seed2/round0.pt  4f380beb43806045568023b251344e0faf27cab6b7771c06650ef7515296cb70
k12/seed2/round1.pt  2f37152251b27c7582cdc29d74a2919062fd34f5fd7314eea41d4757df3d80c5
k12/seed2/round2.pt  c69960fcbbd888e9b252d3fa685c22a6730f8dd637dcfc9edab45491d218fa01
k48/seed0/round0.pt  1440b2b9000e5f5d19e74843d28636e473c5960c05e837e737ab292f57973ce2
k48/seed0/round1.pt  6a3b9270f6fb260db68a0006628cf044bed19425aeca5a7c5fcda9c855a466ab
k48/seed0/round2.pt  0115160bc259ea063481e7171cf665f4cf294f65ee2e022ad2507c417cce9066
k48/seed1/round0.pt  b8f9b47993e27d93e3971cee9aad22dd2ebdae99b7e7ef942c9f3a229343c3e2
k48/seed1/round1.pt  197d2f909fc3c731db89928f12677a5e1fdfc826b7b44671d8ba6db848055ccc
k48/seed1/round2.pt  96725704797c43b901167847c52bd2da22d357f664ed68986616427bdc280f5c
k48/seed2/round0.pt  74130bbec74bce67bbf016a1756cecb7a4689e4711962346e4a6354d750629c5
k48/seed2/round1.pt  b018d8e332a484682e97ba46a0898b1d3d62bc00737bdf220bbb5ec452c81f2c
k48/seed2/round2.pt  f7cf927cfa8af83162ca6314513f9721f051b848d2253d6b7d8cf94f63b9e85c
```

---

## 8. Deviations and notes (all of them)

### 8.1 `tools/rl/v580_obs48.py` changed under the run → its observation code was copied

The plan was to import the K-parameterised builder from `tools/rl/v580_obs48.py`
(sha256 `56a1c696…` at 00:16). At 00:26:24 the first `train_k12_s0_r0` exited
**rc = 2** with `a pinned import changed`: the file was now
`ab45f82162d84d8cede75c860134792e1f8f092779dbe70fc9d7db841fa50507`. A concurrent
**v5.8.0** agent was editing it (its own eval jobs were running; the diff is
+9 lines after `mode_publish`, i.e. **not** in the observation code — the
`build_features_k` / `compact_observation` / `rebuild_hazards` / `features_of`
bodies are byte-identical in both versions).

Handling (fail closed, nothing guessed):
1. `v580_obs48.py` was **removed from `PINNED`** — a file another agent is editing
   cannot be a pin — and its observation code was **copied verbatim** into
   `tools/rl/v600_obs_pipe.py` under a `V580_SOURCE` block that records both
   sha256 values and the reason. `v450_cf_label.py`, `v432_fork_arm.py`,
   `v431_arm_a.py`, `v431_dense_driver.py` stay pinned and matched all run.
2. The copy is **re-proved twice, not trusted**: (a) the selfcheck repeats the
   K = 12 == `build_features` equality 240/240 with the copy (§2.3);
   (b) every train step reproduces the `features_sha256_k12`/`_k48` that the
   *original* code stored during collection — 5,166 rows × 2 K × 18 reports, zero
   mismatches (§2.3, §4). A behaviour difference would have made every train
   step refuse.
3. The 262 seed0-R0 rows collected **before** the edit reproduce their hashes and
   train to the **bit-identical** v4.5.0 checkpoint `784a5f7ba2964f53…` (§4.3), so
   rows from either side of the edit are interchangeable.

Nothing was deleted, moved or overwritten in `tools/`: `v600_obs_pipe.py` is a new
file; `v580_obs48.py` was only read.

### 8.2 The one non-zero exit, and the restart

`train_k12_s0_r0 rc=2` (00:26:24, 1 s) is the pin refusal above; it wrote no
artifact. `run_seed.sh 0` then exited (fail-closed by design). After the fix the
seed-0 pipeline was **restarted with resume logic**: its finished R0 collection
(262 rows, `status: complete`) was skipped and reused, and the remaining steps ran
once. `.tmp_v600_obsp/logs/seed0_exit_codes.txt` therefore still contains both
lines (`train_k12_s0_r0 rc=2` and the successful `rc=0` re-run). Every other step
in all three seeds ran exactly once; `.tmp_v600_obsp/timeline.tsv` is the
append-only log of all of them.

### 8.3 Concurrent engine users (timing only)

* 00:12–~00:35 another agent's **v5.8.0** evaluation held up to 28 `th08-modern`
  processes; 01:00→ a **v7.0.0** run (`.tmp_v700_cf`) started.
* It cannot change a result: every label is 18 `fork()`s of a parked template and
  every episode is a `fork()` of a parked template, so load moves wall clock only.
  It explains why the same quantity costs 0.62–0.78 s/state across runs.
* No process of another run was ever killed. This executor's own engine-process
  count is audited to **0** (§8.5).

### 8.4 DAgger behaviour policy is the K = 12 checkpoint (by design, documented)

Rounds 1/2 roll out the previous round's **K = 12** greedy policy — exactly
v4.5.0's chain — because the K = 12 arm is prereg §2's pipeline-fidelity control
(P3). The K = 48 arm trains on the identical rows; nothing in the collection
depends on K = 48. Consequence for reading the numbers: the K = 48 arm is an
**out-of-distribution** consumer of rows generated by a K = 12 policy. That is
inherent to prereg §1's "one collection, two features" design and is stated here
so the analysis pass cannot miss it.

### 8.5 Audio (AGENTS.md §9.3)

Every engine start went through `v432_fork_arm.build_private_data_dir`, which
regenerates `th08.cfg` with `tools/rl/v400_make_cfg.py --out` and **refuses to
start** unless `--inspect` reports `musicMode = playSounds = musicVolume =
sfxVolume = 0`; `SDL_AUDIODRIVER=dummy` and no `DISPLAY`/`WAYLAND_DISPLAY` in
every mode (recorded as `launch_env` in every summary). Final audit of **this
run's own** private data dirs — [`audio_audit.json`](audio_audit.json):
**85 `th08.cfg` found, 85 decoded, 85 muted, 0 audible**, own engine processes
**0**. The shared audit script was **not** run because it writes a fixed path
(`Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json`); `--mode audit`
decodes the same four fields into this run's own JSON instead.

### 8.6 Two more pinned imports were edited after this round's production steps

The concurrent **v7.0.0** agent (its engine processes carry
`.tmp_v700_cf/work/data/v700-ab-v450-before/…`) rewrote two of this round's
pinned imports **after** the last production step:

| file | pinned here | at 01:04–01:05 |
| --- | --- | --- |
| `tools/rl/v450_cf_label.py` | `978c7cca…` | `b7ab0ebe…` (mtime 01:04:42, 67,077 bytes) |
| `tools/rl/v432_fork_arm.py` | `c018758b…` | `33235506…` (mtime 01:04:34, 123,448 bytes) |
| `tools/rl/v431_arm_a.py` | `96923930…` | unchanged (mtime 2026-11-15) |
| `tools/rl/v431_dense_driver.py` | `1079d93a…` | unchanged (mtime 2026-11-15) |
| `tools/rl/v580_obs48.py` | not imported (§8.1) | `56a1c696…` → `ab45f821…` (00:24) → `3003f4dc…` (00:24:08) |

Timeline: last `check_pins()` inside a production step passed at the **start** of
the last evaluation (~00:47); the last production artifact is
`diagnostics.json` at **01:03:11**; the edits are at **01:04:34–01:04:42**, i.e.
**after** every number in this file existed. Every computing mode called
`check_pins()` at its own start and stored the verified hashes in its own report
(`preflight.json`, `collect_seed*_round*.json`, `train/k*/seed*/round*.json`,
`eval_k*_seed*.summary.json`), so the provenance of each datum is recorded
inside the artifact itself.

Handling: `--mode publish` and `--mode audit` **record** the pin state instead of
refusing (they copy bytes / decode a cfg and compute no datum); the manifest
carries `pins_at_publish` with `all_match: false` and the file-level detail, and
this section says why. No computing mode was re-run after the edits, and none
needed to be: every artifact was already produced and hash-verified.

### 8.7 Other notes

1. **H = 120 kept**, no H = 60 fallback: mean cost/state 0.7271 s, max 1.1707 s.
2. **300 episodes/cell kept**; the 3-hour budget was not approached (§1), so
   prereg §3's "reduce to 200" fallback was **not** used (P1's n stays 3,600).
4. **Four arms were evaluated**, not three: `K = 12 greedy` was added to have a
   same-pipeline P2 control instead of comparing K = 48's cells with v4.5.0's
   quoted 3/12 only. It reproduces v4.5.0 exactly (§5.3), so it is both.
5. **Eval rows** are the frozen `run_episode` records with `k`, `seed`,
   `mode_kind`, `split`, `ckpt_sha256`, `feature_dim` added; `terminal_reply` was
   dropped to keep the files readable.
6. **Greedy is deterministic**: `distinct_outcomes = 1` in all 24 greedy cells, so
   the 7,200 greedy rows are 24 distinct outcomes repeated 300× (the analysis
   pass must not treat them as independent samples).
7. **`state_reply`** is stored for the first decision of every trajectory (36 in
   total), as v4.5.0 did.
8. **No statistics**: this file contains counts, means, medians, rates, min/max,
   distinct-value counts and arithmetic differences only. No Fisher test, no
   Clopper-Pearson interval, no p-value, no verdict.
9. **No `git add`/`git commit`**, no deletion, move or overwrite of any listed
   asset. Written paths: `tools/rl/v600_obs_pipe.py` (new),
   `Document/Update/Alpha/v6.0.0/evidence/OBSP/**` (new), `.tmp_v600_obsp/**`
   (new). Nothing under `touhou_rl/**`, `tools/rl/v4*.py`, any other version
   directory or `/root/Touhou_RL/third_party/**` was written by this executor.
   Two side effects are disclosed for completeness: (a) importing the pinned
   scripts made Python write `tools/rl/__pycache__/{v432_fork_arm,v450_cf_label,
   v580_obs48,v600_obs_pipe}.cpython-310.pyc` (interpreter bytecode caches, no
   source touched); (b) `git status` is dirty **before** this run (many ` M`
   entries from earlier rounds, e.g. `v431_arm_a.py`, `touhou_rl/**`) — those
   files' hashes/mtimes are unchanged by this run (§8.6 table; `v431_arm_a.py`
   mtime is 2026-11-15).
10. **The preregistration file moved under the run**: it now has mtime
    `2026-11-22 00:51:10`, 5,484 bytes, sha256
    `47360e7da87d702318bdc7c18779d4f75f3dc89e5c162c5c557ee644893d0c60` (it was
    written at ~00:16 when first read). Every threshold this round implements is
    unchanged between both copies — target ≈5,000 states, H = 120, 18 candidates,
    300-decision cap, 4 dev windows × 300, `13.4444 %`, `3/12` greedy cells,
    P1/P2/P3 and the S-label/S-fork/S-pipe/S-ok/S-partial/S-fail rows — so no
    decision was taken against a stale criterion. Recorded here so the analysis
    pass can diff the file itself.
11. `analysis.json` / `ANALYSIS.md` are **absent by design**: they belong to the
    independent analysis pass.

---

## 9. Anomalies worth knowing before the analysis

1. **The K = 12 control is exact, not approximate** — 9/9 bit-identical
   checkpoints and identical per-cell outcomes (§4.3, §6.3). So P3 holds in the
   strongest possible form and the prereg §2.1 `S-pipe` row ("K = 12 < 5 %") does
   not apply.
2. **K = 48 buys training fit but not 300-decision completions**: final BCE
   0.2131–0.2906 vs 0.3200–0.4042 and accuracy 0.8686–0.9105 vs 0.8087–0.8628
   (§4.2), yet pooled stochastic success is 426 vs 484 (§6.1).
3. **K = 48 survives longer but finishes less often**: pooled stochastic mean
   114.3894 / median 69.0 vs 108.2825 / 53.0, while successes fall by 58. Any
   reading that looks only at the mean would miss the direction of the endpoint.
4. **The window-level flips are large and opposite**: w17 −8.78 points,
   w18 +3.67 points for K = 48 stochastic (§6.2); per seed s0 −9.00, s2 +5.92.
5. **Greedy cell count is equal but the cells differ**: K = 12 wins
   (s0,w17); K = 48 wins (s2,w18); both share (s0,w12) and (s1,w17). Greedy pooled
   rate is 25.0000 % for both, with K = 48's mean 28.0 decisions lower.
6. **Raw-bullet storage is not a limiting factor at K = 48**: every one of the
   5,166 states carried ≥ 48 live bullets (median 164, max 232), and 5,148 rows
   stored the full 64-bullet cap (§3.4). A future K = 96 round would need a
   deeper cap: the current storage would truncate 5,148 rows at 64.
7. **`w16` is not uniformly hard**: s1's random R0 trajectory and s1's R2 greedy
   trajectory both walked all 300 decisions there (§3.3) — the only two survivals
   in 36 collection trajectories.
