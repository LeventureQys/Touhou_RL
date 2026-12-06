# v4.6.0 MA-001 — execution record (multi-anchor counterfactual supervision)

Preregistration: [`PREREGISTRATION_MA_001.md`](../PREREGISTRATION_MA_001.md) (FROZEN 2026-11-21).
This file is the executor's record: **raw data, gates, counts, paths, hashes**.
**No statistics were run here** — no p-value, no interval, no robustness verdict. The §3.1
endpoint tests (Fisher for P2, the (a)/(b)/(c) verdict for P1) belong to the separate
independent analysis pass; `analysis.json` / `ANALYSIS.md` are deliberately absent.

Executor: `tools/rl/v460_ma_label.py` (**new**, sha256
`aea8000cc71f2cbfb4535e2ccd30347dc46e4b5259afb5bc69a3a9089b6148a3`).
Nothing else was written. Everything the labels depend on is **imported**:

| what | from | how |
| --- | --- | --- |
| the labeller (`label_child`, `label_state`: H, 18 children, `safe`/`alive_frames`, QUIT discipline, slot audit) | `tools/rl/v450_cf_label.py` (sha256 `b18ce904…`, **unmodified**) | imported by path, sha256 pinned — a mismatch refuses to collect |
| compact observation + exact feature rebuild (`compact_observation`, `rebuild_hazards`, `features_of`, `features_sha256`) | same module | imported |
| parked shadow parent, SPAWN/CHILD/QUIT, muted private data dir, prefix hashes, per-frame `CHILD`/`STEP` helpers | `tools/rl/v432_fork_arm.py` (sha256 `ae43ec9c…`, **unmodified**) | imported |
| observation + model (`build_features`, `Policy(106,64,18)`) | `tools/rl/v431_arm_a.py` | imported |
| per-frame recorded masks/hashes (`build_masks`) | `tools/rl/v431_dense_driver.py` | imported |
| death rule (`_terminal_of`) | `touhou_rl/v420/counterfactual.py` | imported |
| **the whole evaluation** (`start_parent` → prefix walk → PARK 8663 → `run_episode` → `policy_action`) | `tools/rl/v450_cf_label.py --mode eval`, **unchanged CLI** | run as a subprocess with `--ckpt` pointing at this run's checkpoints |
| the labeller gate (`--mode selfcheck`, H = 600) and the D3 fidelity gate (`--mode fidelity`) | v450 / v432 CLIs, **unchanged** | run as subprocesses into this run's own directories |

Consequence: the evaluation protocol is **v4.5.0's own code**, so it cannot drift from
v4.5.0; and the labels are produced by **v4.5.0's own `label_child`/`label_state`**, so the
`safe`/`alive_frames` definition cannot drift either.

---

## 0. Bottom line (raw counts only)

| arm | successes / episodes | rate |
| --- | --- | --- |
| **MA greedy (P1, deterministic)** | **300 / 6,000** | **5.0000 %** |
| **MA stochastic (P2, T = 1.0)** | **309 / 6,000** | **5.1500 %** |
| `C-fair` (v4.3.2, uniform random, frozen reference) | 14 / 1,200 | 1.1667 % |

Gates: D3 fidelity **5/5 PASS**; labeller selfcheck **18/18** (R24 bit for bit at H = 600);
audio **86/86 `th08.cfg` muted**.

P1's three robustness conditions, evaluated on the raw counts above (nothing else):

| condition | prereg §3.1 | this run | holds? |
| --- | --- | --- | --- |
| (a) windows with ≥ 1 success | ≥ 3/4 | **1/4** (w12 only) | **no** |
| (b) seeds with ≥ 1 success | ≥ 2/5 | **1/5** (seed 3 only) | **no** |
| (c) pooled rate > 1.167 % | yes | 5.0000 % | yes |

So the raw data lands on prereg §3.3's **S-no-cover** branch, not S-ok. The *verdict* is the
analysis pass's; this file only records that (a) and (b) are not satisfied by the counts.

---

## 1. Steps, exit codes, wall clock

All engine work ran under WSL, repo at `/mnt/d/WorkShop/Touhou_RL`, engine
`/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern` (sha256
`691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`), venv
`/root/v400-venv/bin/python`. Launch environment for every engine start:
`SDL_AUDIODRIVER=dummy`, no `DISPLAY`, no `WAYLAND_DISPLAY` (recorded in every summary and
in `.tmp_v460_ma/audio_audit.json`).

| # | step | command (abbreviated) | rc | wall |
| --- | --- | --- | --- | --- |
| 1 | **D3 fidelity gate** | `v432_fork_arm.py --mode fidelity --seeds 12 --work-dir .tmp_v460_ma/d3 --out .tmp_v460_ma/d3/fidelity.json` | **0** | 5.091 s (report 4.348 s) |
| 2 | **labeller selfcheck** | `v450_cf_label.py --mode selfcheck --work-dir .tmp_v460_ma --out .tmp_v460_ma/labeller_selfcheck.json --tag selfcheck-h600` | **0** | 4.257 s |
| 3 | **R0 collect** (3 anchors × 4 windows, uniform random) | `.tmp_v460_ma/scripts/collect_round.sh 0 random - 0` (4 processes, one per training window) | **0** (4/4) | 94 s (19:34:45 → 19:36:19) |
| 4 | R0 merge | `v460_ma_label.py --mode merge --round 0` | 0 | 0.19 s |
| 5 | **R0 train ×5** | `--mode train --round 0 --seed {0..4}` | **0** (5/5) | 0.327–0.400 s each |
| 6 | **R1 collect** (behaviour = seed0 R0 greedy) | `.tmp_v460_ma/scripts/collect_round.sh 1 policy .tmp_v460_ma/ckpt/seed0/round0.pt 0` | **0** (4/4) | 109 s (19:36:45 → 19:38:34) |
| 7 | R1 merge | `--mode merge --round 1` | 0 | 0.23 s |
| 8 | **R1 train ×5** | `--mode train --round 1 --seed {0..4}` | **0** (5/5) | 0.442–0.491 s each |
| 9 | eval smoke (2 eps/cell) | `.tmp_v460_ma/scripts/eval_batch.sh greedy 2` | **0** (5/5) | 17 s (see §9.5) |
| 10 | **dev greedy** 5 × 4 × 300 | `.tmp_v460_ma/scripts/eval_batch.sh greedy 300` | **0** (5/5) | 399 s (19:40:03 → 19:46:42) |
| 11 | **dev stochastic** 5 × 4 × 300 | `.tmp_v460_ma/scripts/eval_batch.sh stochastic 300` | **0** (5/5) | 317 s (19:46:44 → 19:52:01) |
| 12 | **train-window greedy** 5 × 4 × 300 (diagnostic) | `.tmp_v460_ma/scripts/eval_train.sh 300` | **0** (5/5) | 663 s (19:56:13 → 20:07:16) |
| 13 | label stats | `--mode stats` | 0 | < 1 s |
| 14 | audio audit | `--mode audit --roots .tmp_v460_ma/data,.tmp_v460_ma/d3/data,.tmp_v460_ma/eval_work/data` | **0** | < 1 s |
| 15 | publish | `.tmp_v460_ma/scripts/publish.py` | 0 | < 1 s |

**15/15 steps rc = 0** (per-process exit codes in
`.tmp_v460_ma/logs/{collect_r0,collect_r1,eval_greedy,eval_stochastic,eval_greedy_train}_exit_codes.txt`).
Total wall clock 19:34:11 → 20:07:16 = **33 min 5 s** for the whole run.

Cost against the brief's targets: **labelling ≈ 9.9 min of engine time** (574 states ×
1.035 s mean; 203 s wall with 4 windows in parallel) ≤ 70 min; **evaluation 1,379 s wall**
(399 + 317 + 663 s; the third block is the training-window diagnostic, not part of P1/P2)
≤ 25 min. The 300 → 200 episodes fallback was **not** used, so P2 keeps **n = 6,000**
exactly as prereg §3.1 fixes.

---

## 2. Gates (both had to PASS before any label was collected)

### 2.1 D3 fidelity — `fidelity_d3.json`, rc = 0

| assertion | passed |
| --- | --- |
| 1 `HELLO` role = shadow | true |
| 2 `DEBUG` threads = 1 before and after PARK | true |
| 3 prefix walk: 2,165 recorded checkpoints, 0 mismatches, final frame 8,663 | true |
| 4 R24's 18 constant candidates reproduce `first_death_offset` 18/18 | true |
| 5 `PARK` → `OK park=1 … frame=8663` | true |

`all_pass = true`, wall 4.348 s, prefix walk 2.005 s. The parent also re-stepped one frame
after PARK and reproduced the recorded frame-8,664 hash (`post_park_parent.match = true`).
Private data dir `.tmp_v460_ma/d3/data/fidelity-20261121-193411/w0` with a freshly generated
muted `th08.cfg` (`musicMode/playSounds/musicVolume/sfxVolume` = 0, 60 bytes).

### 2.2 Labeller selfcheck — `labeller_selfcheck.json`, rc = 0

Window 12, PARK at frame 8,663, v4.5.0's own `label_child` path at **H = 600**:

| cand | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
| --- | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R24 | 195 | 124 | 58 | 306 | 286 | 201 | 315 | 310 | 176 | 256 | 118 | 60 | 361 | 286 | 269 | 520 | 391 | 304 |
| this labeller | 195 | 124 | 58 | 306 | 286 | 201 | 315 | 310 | 176 | 256 | 118 | 60 | 361 | 286 | 269 | 520 | 391 | 304 |
| match | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |

**18/18, `all_pass = true`, rc = 0.** 4,554 child frames in 1.927 s (0.423 ms/frame), 9,162
child reply lines, `spawn_ok = quit_ok = 18`, all 18 children started at frame 8,663 and
their decoded `STATE` equalled the parked parent's state
(`baseline_state_equal_parent = 18/18`). At most **1** child live at a time
(`max_concurrent_children = 1`), far below the 32-slot cap.

---

## 3. Labelling (prereg §2)

### 3.1 Anchors, trajectory end, and the 80-state cap

Collection starts are **frames 7000 / 8000 / 8663** of the same recorded training tapes
(windows 13–16). Each cell is `RESET(window) → walk the tape's own per-frame masks to the
anchor (every recorded hash checked) → PARK(anchor)`, then per decision
`HAZARDS → action → (if sampled) PARK → 18 labelled children → QUIT each → parent takes the
behaviour action for 2 frames`, until **death** or the frame limit **8663 + 600 = 9263**.

| anchor | decisions cap `floor((9263−anchor)/2)` | stride `ceil(cap/80)` | max labelled states | walk hash checks |
| --- | --- | --- | --- | --- |
| 7000 | 1,131 | **15** | 76 | 1,750 / 1,750, 0 mismatches |
| 8000 | 631 | **8** | 79 | 2,000 / 2,000, 0 mismatches |
| 8663 | 300 | **4** | 75 | 2,165 / 2,165, 0 mismatches |

The stride is fixed **before** any label exists (`stride = ceil(cap/80)`), the state is
labelled iff `decision % stride == 0`, and **no cell was re-drawn after seeing its labels**
(prereg §2 forbids that). The cap was **never binding**: the largest cell has 61 states, so
the cap only shaped the sampling grid, not the data.

Every walk asserted `0` hash mismatches against the recording, `final_frame == anchor`,
`PARK frame == anchor`, `DEBUG threads == 1`, and a muted `th08.cfg` (per cell, recorded in
`collect_outcomes.json`).

### 3.2 Per (window, anchor) cells — R0 (uniform random)

`stride` / `states` / label rate / mean cost / wall, with the death frame:

| window | anchor | stride | states | decisions run | death frame | safe rate | all-unsafe states | mean cost/state | wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13 | 7000 | 15 | 6 | 80 | 7,159 | 0.3611 | 1 | 0.906 s | 9.4 s |
| 13 | 8000 | 8 | 45 | 356 | 8,711 | 0.7728 | 4 | 1.128 s | 54.3 s |
| 13 | 8663 | 4 | 14 | 54 | 8,770 | 0.2460 | 7 | 0.660 s | 12.3 s |
| 14 | 7000 | 15 | 6 | 86 | 7,171 | 0.5000 | 1 | 1.009 s | 9.9 s |
| 14 | 8000 | 8 | 9 | 66 | 8,131 | 0.5247 | 2 | 0.990 s | 12.0 s |
| 14 | 8663 | 4 | 26 | 104 | 8,871 | 0.4808 | 6 | 0.957 s | 28.2 s |
| 15 | 7000 | 15 | 6 | 87 | 7,174 | 0.5278 | 1 | 1.097 s | 10.3 s |
| 15 | 8000 | 8 | 46 | 368 | 8,735 | 0.7572 | 3 | 1.146 s | 56.3 s |
| 15 | 8663 | 4 | 23 | 92 | 8,846 | 0.3720 | 7 | 0.790 s | 21.4 s |
| 16 | 7000 | 15 | 8 | 115 | 7,229 | 0.4931 | 1 | 1.041 s | 12.1 s |
| 16 | 8000 | 8 | 14 | 109 | 8,217 | 0.5040 | 2 | 1.069 s | 18.0 s |
| 16 | 8663 | 4 | 61 | 244 | 9,151 | 0.5719 | 6 | 0.982 s | 63.6 s |

**R0 totals: 264 states, 4,752 candidate labels, safe rate 0.5798, 41 all-unsafe states
(15.53 %), 31 all-safe, mean cost 1.007 s/state.**

### 3.3 Per (window, anchor) cells — R1 (behaviour = seed0's R0 greedy policy)

| window | anchor | stride | states | decisions run | death frame | safe rate | all-unsafe states | mean cost/state | wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13 | 7000 | 15 | 5 | 72 | 7,144 | 0.3889 | 1 | 0.946 s | 7.5 s |
| 13 | 8000 | 8 | 34 | 272 | 8,543 | 0.7565 | 3 | 1.120 s | 41.4 s |
| 13 | 8663 | 4 | 18 | 70 | 8,803 | 0.2438 | 7 | 0.757 s | 16.9 s |
| 14 | 7000 | 15 | 16 | 237 | 7,474 | 0.5521 | 1 | 1.164 s | 21.7 s |
| 14 | 8000 | 8 | 19 | 147 | 8,294 | 0.6374 | 2 | 1.161 s | 25.3 s |
| 14 | 8663 | 4 | 45 | 177 | 9,017 | 0.5691 | 7 | 1.018 s | 49.4 s |
| 15 | 7000 | 15 | 6 | 82 | 7,163 | 0.5463 | 1 | 1.060 s | 9.2 s |
| 15 | 8000 | 8 | 45 | 359 | 8,718 | 0.7420 | 3 | 1.189 s | 57.1 s |
| 15 | 8663 | 4 | 32 | 127 | 8,917 | 0.4497 | 7 | 0.902 s | 32.2 s |
| 16 | 7000 | 15 | 16 | 227 | 7,453 | 0.6181 | 1 | 1.143 s | 21.3 s |
| 16 | 8000 | 8 | 17 | 135 | 8,269 | 0.5294 | 2 | 1.159 s | 22.9 s |
| 16 | 8663 | 4 | 57 | 225 | 9,112 | 0.6725 | 7 | 1.031 s | 62.4 s |

**R1 totals: 310 states, 5,580 candidate labels, safe rate 0.6029, 42 all-unsafe states
(13.55 %), 32 all-safe, mean cost 1.059 s/state.**

### 3.4 Totals, label distribution, cost

| round | behaviour | states | candidate labels | safe rate | all-unsafe | all-safe | mean cost/state |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R0 | uniform random | 264 | 4,752 | 0.5798 | 41 (15.53 %) | 31 | 1.007 s |
| R1 | seed0 R0 policy, argmax | 310 | 5,580 | 0.6029 | 42 (13.55 %) | 32 | 1.059 s |
| **total** | | **574** | **10,332** | **0.5922** | **83 (14.46 %)** | **63** | **1.035 s** |

`safe`-count histogram over the 18 candidates (index = number of safe candidates):

```
R0  [41, 0, 1, 0, 0, 1, 5, 7, 17, 15, 23, 27, 29, 24, 20, 3, 12, 8, 31]
R1  [42, 1, 1, 6, 4, 7, 22, 6, 11, 8, 8, 14, 16, 23, 41, 24, 25, 19, 32]
```

`alive_frames` (H = 120 ceiling): R0 mean 93.70 / median 120; R1 mean 96.61 / median 120.
Labelled frames span 7,000 – 9,143 (R0) and 7,000 – 9,111 (R1). Cost per state over all 574
states: **mean 1.0353 s, median 1.1528 s, min 0.0626 s, max 1.4548 s** — i.e. **1.035 s per
labelled state** end to end (18 children × 120 frames + 18 spawn/quit round trips).

### 3.5 The dataset is much smaller than prereg §4 estimated

Prereg §4 expected **1,500–3,000 states/round**. This run produced **264 (R0) and 310 (R1)**.
Two facts, both mechanical:

1. **The 80-state cap bounds a round at ≤ 920 states** (12 cells × 76/79/75), so the §4
   estimate is above the maximum the §2 cap can produce at all;
2. **Even that bound was not reached**, because trajectories die well before the frame
   limit: with uniform random play at anchor 7000 the parent dies after 72–237 decisions,
   which is only 5–8 sampled states at stride 15. Every cell in §3.2/§3.3 has
   `died = true, terminal = first_death`; **no cell survived to frame 9263**.

This is a property of the arm (short-lived trajectories + a fixed sampling grid), not a
change of protocol: the stride rule, the cap, H = 120 and the death rule are exactly as
frozen. It does, however, mean this round's dataset is **574 states / 10,332 labels**, and
that number belongs in any comparison with v4.5.0 (5,166 states / 92,988 labels — §7).

---

## 4. Training (prereg §2.1: one shared dataset, 5 seeds, only the init differs)

Per-candidate `BCEWithLogitsLoss`, Adam lr = 1e-3, batch 256, **200 epochs, no early
stopping, dev never read**; one seeded permutation per epoch
(`numpy.default_rng(seed)`), `torch.manual_seed(seed)` before each `Policy(106, 64)`.
The hyper-parameters are **read from the frozen module** (`v450.LR/BATCH/EPOCHS/HIDDEN`) and
asserted equal to 1e-3 / 256 / 200 / 64 before training starts. The observations are re-fed
through `build_features` and every row's vector is hashed: **all 574 rows reproduced their
recorded `features_sha256`** in every one of the 10 training runs (a mismatch aborts).

Both rounds train on **exactly the same rows**: round 0 on `labels_round0.jsonl`, round 1 on
`labels_round0.jsonl + labels_round1.jsonl` — the five seeds differ only in
`torch.manual_seed` / permutation.

| seed | round | rounds used | states | labels | positive rate | loss epoch 1 → 200 | final BCE | train acc | ckpt sha256 | bytes | wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | [0] | 264 | 4,752 | 0.579756 | 0.692473 → 0.460634 | 0.460274 | 0.778830 | `5916978f51c4c3d3…` | 34,387 | 0.400 s |
| 0 | 1 | [0,1] | 574 | 10,332 | 0.592238 | 0.692979 → 0.440692 | 0.440461 | 0.790263 | `460fdd0c4848239d…` | 34,387 | 0.481 s |
| 1 | 0 | [0] | 264 | 4,752 | 0.579756 | 0.700063 → 0.462912 | 0.462751 | 0.775463 | `ea52a85933dcfa21…` | 34,387 | 0.338 s |
| 1 | 1 | [0,1] | 574 | 10,332 | 0.592238 | 0.696632 → 0.442195 | 0.441905 | 0.790941 | `e2558816f4ee4e78…` | 34,387 | 0.453 s |
| 2 | 0 | [0] | 264 | 4,752 | 0.579756 | 0.694894 → 0.458794 | 0.458494 | 0.773148 | `6cde406d6b86bb89…` | 34,387 | 0.327 s |
| 2 | 1 | [0,1] | 574 | 10,332 | 0.592238 | 0.693427 → 0.441232 | 0.440949 | 0.792489 | `7bd6f834b22068e7…` | 34,387 | 0.450 s |
| 3 | 0 | [0] | 264 | 4,752 | 0.579756 | 0.696100 → 0.463705 | 0.461693 | 0.772517 | `41f11bc243b4f48c…` | 34,387 | 0.330 s |
| 3 | 1 | [0,1] | 574 | 10,332 | 0.592238 | 0.693416 → 0.441923 | 0.442069 | 0.787456 | `d34e6d92b71fefcb…` | 34,387 | 0.491 s |
| 4 | 0 | [0] | 264 | 4,752 | 0.579756 | 0.692579 → 0.456623 | 0.456519 | 0.779461 | `e6035c240453f586…` | 34,387 | 0.336 s |
| 4 | 1 | [0,1] | 574 | 10,332 | 0.592238 | 0.692151 → 0.443145 | 0.443033 | 0.788715 | `3970c00979cacc8a…` | 34,387 | 0.442 s |

Full 200-epoch curves and per-candidate accuracies: `train/seed{S}_round{R}.json`,
index in [`train_index.json`](train_index.json). Checkpoints stay in
`.tmp_v460_ma/ckpt/seed{S}/round{R}.pt` (full hashes in §8).

### 4.1 Greedy behaviour on the training windows (diagnostic, not part of P1/P2)

Two measurements, both with `--split train` / the collection behaviour — training windows
13/14/15/16, start frame 8,663, 300 episodes per (seed, window):

**(i) The R1 behaviour policy** (seed 0's round-0 ckpt, argmax) died in **12/12** collection
cells, i.e. during R1 collection no cell reached frame 9,263 (*that* policy is the one that
generated R1's labels; `collect_outcomes.json` §R1 `decisions_executed`).

**(ii) The five round-1 policies** (`ckpt/seed{S}/round1.pt`), greedy:

| seed | w13 | w14 | w15 | w16 | successes |
| --- | --- | --- | --- | --- | --- |
| 0 | **300/300** (300.0) | 0/300 (178.0) | **300/300** (300.0) | 0/300 (192.0) | **600/1,200** |
| 1 | 0/300 (60.0) | 0/300 (102.0) | 0/300 (84.0) | 0/300 (200.0) | 0/1,200 |
| 2 | 0/300 (58.0) | 0/300 (102.0) | 0/300 (82.0) | 0/300 (205.0) | 0/1,200 |
| 3 | 0/300 (58.0) | 0/300 (109.0) | 0/300 (84.0) | 0/300 (243.0) | 0/1,200 |
| 4 | 0/300 (57.0) | 0/300 (102.0) | 0/300 (100.0) | 0/300 (205.0) | 0/1,200 |
| **by window** | **300/1,500** | **0/1,500** | **300/1,500** | **0/1,500** | **600/6,000 = 10.0000 %** |

So the only policy that survives anything on its own training windows is **seed 0**
(2 of its 4 windows, and it survives 0 of 4 dev windows) — the training-window advantage of
seed 0 does **not** transfer to dev. Raw rows: [`eval_greedy_train.jsonl`](eval_greedy_train.jsonl).

---

## 5. Evaluation (prereg §3.1) — dev windows 11/12/17/18, start frame 8,663, 600 frames

`round1.pt` of each seed; v4.5.0's own `--mode eval` (one parked parent per dev window,
`run_episode` verbatim: 2 frames/decision, 300-decision cap, always `QUIT`); **300 episodes
per (seed, window)** for both kinds. Every eval summary recorded `gate.all_pass = true` and
`cfg_muted = true` for all 4 windows, and the ckpt sha256 it loaded matches the training
record (checked independently for all 10 runs).

### 5.1 P1 — greedy (20 deterministic results)

`survived / 300` per cell, with the mean `return_decisions` in parentheses:

| seed | w11 | w12 | w17 | w18 | successes |
| --- | --- | --- | --- | --- | --- |
| 0 | 0/300 (57.0) | 0/300 (100.0) | 0/300 (149.0) | 0/300 (71.0) | 0/1,200 |
| 1 | 0/300 (57.0) | 0/300 (100.0) | 0/300 (55.0) | 0/300 (71.0) | 0/1,200 |
| 2 | 0/300 (57.0) | 0/300 (270.0) | 0/300 (55.0) | 0/300 (71.0) | 0/1,200 |
| 3 | 0/300 (57.0) | **300/300** (300.0) | 0/300 (55.0) | 0/300 (71.0) | **300/1,200** |
| 4 | 0/300 (57.0) | 0/300 (134.0) | 0/300 (235.0) | 0/300 (71.0) | 0/1,200 |
| **by window** | **0/1,500** | **300/1,500** | **0/1,500** | **0/1,500** | **300/6,000 = 5.0000 %** |

Because greedy is deterministic, the 20 (seed, window) outcomes are 20 distinct results, each
repeated 300× (`distinct_outcomes = 1` in all 20 cells). By seed: seed0 0, seed1 0, seed2 0,
seed3 300, seed4 0. **Exactly one of the 20 cells succeeds: (seed 3, window 12).**

### 5.2 P2 — stochastic (softmax(logits / 1.0)), 6,000 episodes

| seed | w11 | w12 | w17 | w18 | successes |
| --- | --- | --- | --- | --- | --- |
| 0 | 9 (72.3) | 19 (94.6) | 32 (126.0) | 1 (49.0) | 61/1,200 |
| 1 | 5 (67.7) | 27 (100.9) | 30 (122.3) | 4 (52.1) | 66/1,200 |
| 2 | 6 (69.5) | 19 (95.5) | 32 (136.9) | 5 (53.7) | 62/1,200 |
| 3 | 10 (74.7) | 17 (93.2) | 27 (131.8) | 10 (58.6) | 64/1,200 |
| 4 | 8 (69.8) | 13 (88.0) | 30 (128.3) | 5 (52.8) | 56/1,200 |
| **by window** | **38/1,500** | **95/1,500** | **151/1,500** | **25/1,500** | **309/6,000 = 5.1500 %** |

Sampler: `torch.multinomial(torch.softmax(logits / 1.0, -1), 1)` with a `torch.Generator`
seeded `seed * 1000 + 7`, sequential over windows/episodes (recorded in every eval summary).
Unlike greedy, the stochastic arm succeeds on **all 4 windows and all 5 seeds**; per-cell
`distinct_outcomes` is 77–158, so the 6,000 rows are genuinely distinct episodes. Per-episode
rows: [`eval_greedy.jsonl`](eval_greedy.jsonl), [`eval_stochastic.jsonl`](eval_stochastic.jsonl);
combined summaries: [`eval_greedy_summary.json`](eval_greedy_summary.json),
[`eval_stochastic_summary.json`](eval_stochastic_summary.json).

---

## 6. Raw comparison against the frozen baselines (no test, no inference)

| baseline | raw | pooled rate |
| --- | --- | --- |
| MA greedy (this arm, dev, P1) | 300 / 6,000 | 5.0000 % |
| MA stochastic (this arm, dev, P2) | 309 / 6,000 | 5.1500 % |
| `C-fair` uniform random, v4.3.2 (frozen reference, prereg §1) | 14 / 1,200 | 1.1667 % |
| deployable constant actions, v4.3.2 (frozen reference, prereg §1) | 0 / 144 | 0 % |

The two reference rows are quoted from the preregistration, not re-measured here.

---

## 7. Same-seed comparison with v4.5.0 (seeds 0/1/2) — descriptive counts only

v4.5.0's numbers are read from its own summaries
(`.tmp_v450_cf/eval/seed{0,1,2}/eval_{greedy,stochastic}_dev.summary.json`, read-only).
**Not a clean mechanism comparison**: v4.5.0's evaluated checkpoint was trained on
**5,166 states / 92,988 labels** (3 DAgger rounds, single anchor 8663) whereas this run's was
trained on **574 states / 10,332 labels** (2 rounds, 3 anchors). Any difference mixes the
anchor change with a 9× smaller dataset.

### 7.1 greedy

| seed | v4.5.0 w11 / w12 / w17 / w18 | v4.5.0 total | v4.6.0 w11 / w12 / w17 / w18 | v4.6.0 total |
| --- | --- | --- | --- | --- |
| 0 | 0 / 300 / 300 / 0 | 600/1,200 (50.00 %) | 0 / 0 / 0 / 0 | 0/1,200 |
| 1 | 0 / 0 / 300 / 0 | 300/1,200 (25.00 %) | 0 / 0 / 0 / 0 | 0/1,200 |
| 2 | 0 / 0 / 0 / 0 | 0/1,200 | 0 / 0 / 0 / 0 | 0/1,200 |
| **3 seeds** | | **900/3,600 (25.00 %)** | | **0/3,600** |

v4.5.0's 2 successful windows (w12, w17) are exactly the 2 windows this arm fails while
still dying late (w12 mean 270 for seed2, w17 mean 235 for seed4).

### 7.2 stochastic

| seed | v4.5.0 w11 / w12 / w17 / w18 | v4.5.0 total | v4.6.0 w11 / w12 / w17 / w18 | v4.6.0 total |
| --- | --- | --- | --- | --- |
| 0 | 8 / 101 / 106 / 5 | 220/1,200 (18.33 %) | 9 / 19 / 32 / 1 | 61/1,200 (5.08 %) |
| 1 | 4 / 33 / 96 / 10 | 143/1,200 (11.92 %) | 5 / 27 / 30 / 4 | 66/1,200 (5.50 %) |
| 2 | 11 / 25 / 69 / 16 | 121/1,200 (10.08 %) | 6 / 19 / 32 / 5 | 62/1,200 (5.17 %) |
| **3 seeds** | | **484/3,600 (13.44 %)** | | **189/3,600 (5.25 %)** |

Both seeds 0 and 1 lose the w17 success they had under v4.5.0; seeds 3 and 4 (new in this
round) contribute 1 greedy success and 120 stochastic successes between them. Raw counts for
all 4 windows and all 5 seeds are in [`compare_v450.json`](compare_v450.json).

---

## 8. Artifacts

Copy of record: `Document/Update/Alpha/v4.6.0/evidence/MA/`. Every file's sha256, its size
and the path it was copied from are in [`manifest.json`](manifest.json).

| file | bytes | sha256 |
| --- | --- | --- |
| `labels_round0.jsonl` | 831,199 | `0eaebda36ec055ff2cea5a259cd71735b7b495462696589f15d7fbe148b97591` |
| `labels_round1.jsonl` | 975,413 | `cfa45a1645798302a88a219092242c2ec12b352ce23d6d0f602cc062629d1aae` |
| `labels_stats.json` | 18,331 | `8fe22061b8e9792015ceae6dc1a3c8cdcae0a02f38cf83a8dfd703c98bfd68cc` |
| `labeller_selfcheck.json` | 14,323 | `5f14e83923e0aacf7f99be892677891c83a29ffcd1c8b684231515ad51070edc` |
| `fidelity_d3.json` (copy of the D3 gate report) | 26,475 | `aed2860256da69c8acc1dc3a6964efa855ddc8c89ce5efaaf62fbee9c02b01d9` |
| `eval_greedy.jsonl` (6,000 rows) | 4,295,633 | `db219d74e427e1ad8d72f624c9df275d193bdcbc65f77abe6fe87df316b5f5c8` |
| `eval_stochastic.jsonl` (6,000 rows) | 4,314,355 | `c14bf718a7d5f83bd757cbf5d63ee1b02d21466303518b191977bf01afd14993` |
| `eval_greedy_summary.json` | 10,742 | `bf367a509131d25889fada1b6dde5d3e1f736196119e8413735682dbe740a589` |
| `eval_stochastic_summary.json` | 10,968 | `eb6fdf7185d669f98715c301c8056a209d3ceddec332f04307c1b93805d8e3d5` |
| `eval_greedy_train.jsonl` (6,000 rows, training-window diagnostic) | 4,308,541 | `4cf2570400c4fca2f97bd791b99aa629031c09592fb1d7091011e765a6c43864` |
| `eval_greedy_train_summary.json` | 7,693 | `f963cf723ba2fa8ac722c5c26c69ce4cc8d10b633704a71a810d76dfb76c97ae` |
| `collect_outcomes.json` (all 24 cells + walks + gates) | 32,414 | `8d304bcf9d1150d0666a4986e91b9f6f9b3e4425a7030b5b6ce39b7dec77d66e` |
| `train_index.json` | 6,621 | `393aee0f7b6104681002b7ee24b99d19b07ed1e16c9c9928c5a36e47e6c9e80a` |
| `compare_v450.json` | 4,564 | `cd83da1e1ad73274abc8250b57a9c8151634132c58270729918645829a9a201a` |
| `audio_audit.json` | 6,873 | `fb2e440069e61722c0bf5a68a3ae98eedd887662489f49e32690738a75fcc842` |
| `env.json` (engine + module hashes) | 927 | `9f51baeffba44733231a9097aaeef1a2c68acc419bb7d934ece892a95020c111` |
| `train/seed{S}_round{R}.json` (10 files) | ~4.2–4.3 KB each | see `manifest.json` |
| `run_md_verification.txt` (numeric re-derivation of every count in this file, 90 checks, 0 failures) | 3,066 | `bc23b81199616319e085075c9c58242f23bec87b5a4d6a075268c96019065dcd` |
| `RUN.md` | this file | see `manifest.json` |

`labels_round{R}.jsonl` **is** the shared dataset (the `--mode merge` concatenation of the 12
per-cell files in window-major, anchor order: `w13_a7000 … w16_a8663`); every row carries
`round window anchor decision frame`, so the per-cell files can be reconstructed exactly.

Row schema (one JSON object per line, `schema = v460-ma-label/1`):
`round window anchor decision frame state_index feature_decision features_sha256 safe[18]
alive_frames[18] behavior behavior_action behavior_mask park_reply child_replies_digest
child_reply_lines children{handles,masks,frames_executed,terminals,baseline_frames,wall_s,
spawn_ok,quit_ok,baseline_frame_ok,baseline_state_equal_parent,spawn_reply_example,
quit_reply_example} child_slots_used max_concurrent_children H obs
state_reply(first state of each cell) label_wall_s`.
`obs` is v4.5.0's `compact_observation` (state fields + the 12 nearest live bullets, 4
enemies, the nearest in-use laser and the three engine counts), i.e. exactly the subset
`build_features` reads; `feature_decision == decision` is the `decision_index` fed to
`build_features`.

Checkpoints stay in `.tmp_v460_ma/ckpt/seed{S}/round{R}.pt` (34,387 bytes each):

```
seed0/round0.pt  5916978f51c4c3d3231404486e338e6ed4acc05acf5c22b9d226418230a86ab7
seed0/round1.pt  460fdd0c4848239d28e0236ed37135276264f52be8d4f1bcf5a47137f1ae1191
seed1/round0.pt  ea52a85933dcfa212d88ae3f62a2567a32f541f2b976017f2c332073807583b3
seed1/round1.pt  e2558816f4ee4e782d010737857591322ff4d634fa20a711a1906ab7057455a2
seed2/round0.pt  6cde406d6b86bb89fa37b61fb1ad80024028317058c3c4ade8e7958a02592454
seed2/round1.pt  7bd6f834b22068e7e6b3feffa458706a66640aec3f3f1dc27fb44664761225e8
seed3/round0.pt  41f11bc243b4f48c9ee06566b8f531d1cd80d64e9b6b184a357530245c7c48ff
seed3/round1.pt  d34e6d92b71fefcbd00ff601a62b63ee82cf89e763593b7807a7530c144ec841
seed4/round0.pt  e6035c240453f586131093f6819e63a06fe9c6f23edf494004b358011738216e
seed4/round1.pt  3970c00979cacc8a1f794a8380fa87a22f59a0087dd2f2acc08867b9a3cf0953
```

`.tmp_v460_ma/ckpt/seed0/round0.pt` is also the **R1 behaviour policy** (§9.2).

---

## 9. Deviations and choices (all of them)

1. **Label volume, not protocol, differs from prereg §4's estimate.** 264 (R0) / 310 (R1)
   states instead of 1,500–3,000/round. The §2 cap alone bounds a round at ≤ 920 states, and
   no cell reached it because every trajectory died before the frame limit (§3.5). The
   stride/cap/H/death rules were applied exactly as frozen and **no cell was re-drawn**.
2. **R1's behaviour policy is seed 0's round-0 checkpoint** (`.tmp_v460_ma/ckpt/seed0/round0.pt`,
   sha256 `5916978f51c4c3d3…`). Prereg §2.1 makes the label dataset *shared* by the five
   training seeds, so it can only have been generated by **one** behaviour policy; taking
   seed 0 (the first training seed) is the deterministic choice. The path and sha256 are
   recorded in every R1 cell summary.
3. **`decision_index` for `build_features` is the trajectory's own decision counter**
   `(frame − anchor) / 2` (0 … cap), i.e. exactly what v4.5.0 fed its model from its single
   anchor. The alternative (a global clock `(frame − 8663)/2`) would make the same game frame
   carry different features depending on which anchor produced it; the frozen definition is
   "decisions since the start of this trajectory", so it was kept. `frame` is stored in every
   row, so either convention can be re-derived.
4. **One `random.Random(0)` stream per window process** (consumed anchor by anchor in the
   `--anchors` order), because the four windows ran as four concurrent processes. v4.5.0 used
   one stream for the whole run consumed window by window. The draw sequence is fully
   determined by the seed and the anchor order; recorded in every R0 cell summary.
5. **The eval smoke test (2 episodes/cell, 19:39:36–19:39:53, rc 0)** used the same tags as
   the production eval, so its `eval_*.jsonl` / `.summary.json` were **overwritten** by the
   300-episode runs (and its log lines are appended in the same `run.log`). No smoke row is
   in the published data; all 6,000+6,000 published rows come from the production runs of
   steps 10–11.
6. **Evaluation is v4.5.0's own `--mode eval`**, run as a subprocess with
   `--ckpt .tmp_v460_ma/ckpt/seed{S}/round1.pt` and `--out .tmp_v460_ma/eval/eval_{kind}_seed{S}.jsonl`.
   No evaluation code was written in v4.6.0, so the protocol (start frame 8,663, 300
   decisions × 2 frames, `run_episode`'s death rule, `QUIT` always) is bit-identical in
   structure to v4.5.0.
7. **Both gates ran through the frozen CLIs** (`v432_fork_arm.py --mode fidelity`,
   `v450_cf_label.py --mode selfcheck`), not through re-implemented code in the new file. The
   new file's own anchor walk is a separate, additional assertion (per-frame hash comparison
   with anchor-appropriate expected counts) and is recorded per cell in
   `collect_outcomes.json`.
8. **A concurrent external experiment (`.tmp_v470_bcrl`, up to ~27 `th08-modern` processes)
   was running during this run.** It affects **timing only**: every label and every episode
   is a `fork()` of a parked template, so load cannot change a trajectory (cost 1.035 s/state
   here vs 0.727–1.012 s in v4.5.0). I killed no process; my own engine count is 0 (§10.6).
9. **Audio (AGENTS.md §9.3).** Every engine start used a freshly generated muted `th08.cfg`
   (`tools/rl/v400_make_cfg.py --out` then `--inspect`, refused if not muted — the refusal
   path is in `build_private_data_dir`, imported), `SDL_AUDIODRIVER=dummy`, and no
   `DISPLAY`/`WAYLAND_DISPLAY` (recorded as `launch_env` in every summary). The final audit of
   **this run's own** private data dirs (`audio_audit.json`): 86 `th08.cfg` found, 86 decoded,
   **86 muted, 0 audible, 0 errors** (`all_muted = true`). The audit was run once after the
   dev evaluation (66 dirs) and re-run after the training-window diagnostic so that it covers
   **every** private data dir of the run (66 → 86); only the published 86-dir result is in
   `audio_audit.json`, and an earlier 66-dir copy of it is not kept. The shared audit script
   was **not**
   run because it writes a fixed path
   (`Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json`); `--mode audit` decodes
   the same four fields into my own JSON over explicit roots (`.tmp_v460_ma/data`,
   `.tmp_v460_ma/d3/data`, `.tmp_v460_ma/eval_work/data`).
10. **No `git add`/`git commit`**, no deletion, move or overwrite of any listed asset, no
    `pkill`. Written paths: `tools/rl/v460_ma_label.py` (new),
    `Document/Update/Alpha/v4.6.0/evidence/MA/**` (new), `.tmp_v460_ma/**` (new). Nothing
    under `touhou_rl/**`, `tools/rl/v43*.py`, `tools/rl/v45*.py`,
    `Document/Update/Alpha/v4.3.1|v4.3.2|v4.3.3|v4.4.0|v4.5.0/**`, or any preregistration was
    touched (v432's sha256 `ae43ec9c…` and v450's `b18ce904…` are unchanged from the values
    recorded before the run).
11. `analysis.json`, `ANALYSIS.md`, `README_INDEX.md`, `SUMMARY_FOR_DECISION.md` are **not**
    in this directory: they belong to the independent analysis pass.

---

## 10. Anomalies worth knowing before the analysis

1. **Only one of the 20 deterministic cells succeeds** — (seed 3, w12), 300/300 — while 19
   die at 55–270 decisions. w11 and w18 are identical for all five seeds (mean return 57.0
   and 71.0): the five policies emit the same action sequence on those windows. Their argmax
   over the 574 shared training states is concentrated on the same few candidates (15–16
   distinct actions, top candidate 15.8–21.9 % of states), so "five seeds" is much less
   behavioural diversity than five independent policies would suggest. This is a fact about
   this checkpoint family, and it matters for how (b) is read.
2. **Stochastic is much better than greedy here** (309 vs 300 successes, but spread over all
   4 windows and all 5 seeds instead of a single cell): greedy commits to an action sequence
   that dies on 19 of 20 windows, while sampling escapes it. The w17 column carries the most
   stochastic successes (151/1,500) and w18 the fewest (25/1,500).
3. **Anchor 7000 contributes very few labels** (5–16 states/cell in both rounds) because the
   parent dies there after 72–237 decisions; anchor 8663 contributes the most (14–61). So
   "multi-anchor" is dominated by the 8000/8663 anchors in this dataset, and the pre-8663
   coverage the round was designed for is thin.
4. **Round 1 did not lengthen the trajectories** (310 vs 264 states; R1 died in 12/12 cells),
   so the second DAgger round added little of the diversity it was meant to add — the policy
   behaviour is *not* better than uniform random at surviving the anchors under this amount
   of data (mean cost and label counts are nearly the same).
5. **`alive_frames` reaches 0.0 in R1** (a candidate that died on its first frame) and the
   H = 120 ceiling everywhere else; `alive_frames` mean 93.70 (R0) / 96.61 (R1) with median
   120 in both rounds.
6. **Process hygiene at the end of the run**: `pgrep -af th08-modern | grep -c .tmp_v460_ma`
   = **0** (the remaining `th08-modern` processes belong to another agent's
   `.tmp_v470_bcrl` run and were not touched).
7. **Seed 0 survives 2 of its own training windows but 0 of 4 dev windows** (§4.1), while
   seeds 1–4 survive neither — so the only "success" in the whole run that is reproducible
   on a window is (seed 3, w12) in greedy and the spread-out stochastic successes. Nothing
   here shows an arm that has learned the dev windows; the analysis pass should treat the
   20 greedy cells as 20 deterministic outcomes, not as 6,000 samples (prereg §5).
