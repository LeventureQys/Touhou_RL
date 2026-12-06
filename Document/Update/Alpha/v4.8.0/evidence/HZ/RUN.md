# v4.8.0 HZ-001 — execution record (label horizon 120 → 240 frames, parallel labeller, DAgger ×3)

Preregistration: [`PREREGISTRATION_HZ_001.md`](../../PREREGISTRATION_HZ_001.md) (FROZEN 2026-11-21,
before any v4.8.0 label or training run).

This file is the executor's record: **raw data, gates, counts, paths, hashes**.
**No statistics were run here** — no p-value, no interval, no Clopper-Pearson bound, no
robustness verdict. Prereg §3.1/§3.2's endpoint analysis belongs to a separate, independent
pass; `analysis.json` / `ANALYSIS.md` are deliberately absent from this directory.

Executor: `tools/rl/v480_hz_label.py` (**new**, sha256
`2da3052f6133833cc532b8710bcf06ed77589b96f59b2f41e503d0a5701bbe43`).
Nothing else was written: the only new paths are that file, `.tmp_v480_hz/**` and this
directory (verified with `git status --porcelain`: both appear as untracked `??`, no tracked
file is modified by this run). Everything the labels depend on is **imported, never
re-implemented**:

| what | from | how |
| --- | --- | --- |
| compact observation + exact 106-dim rebuild (`compact_observation`, `rebuild_hazards`, `features_of`, `features_sha256`) | `tools/rl/v450_cf_label.py` (sha256 `b18ce904…`, **unmodified**) | imported by path, sha256 pinned — a mismatch refuses to start |
| parked shadow parent, muted private data dir, prefix walk with 2,165 recorded hashes, five-assertion gate (`start_parent`), `load_policy`, `policy_action`, `Digest`, `m432` | same module | imported |
| **the whole training loop** (BCE, Adam 1e-3, batch 256, 200 epochs, seeded permutation) and **the whole evaluation** (`run_episode`, greedy/stochastic, 300 eps/cell) | `tools/rl/v450_cf_label.py --mode train` / `--mode eval`, **unchanged CLI** | run as subprocesses against this run's own labels/checkpoints |
| `ForkParent`, `SPAWN`/`CHILD`/`QUIT` transport, `_step_fields`, `run_episode`, the D3 fidelity gate | `tools/rl/v432_fork_arm.py` (sha256 `ae43ec9c…`, **unmodified**) | imported / run through its own frozen CLI |
| death rule (`_terminal_of`) and candidate→mask (`cand_to_mask`) | `touhou_rl/v420/counterfactual.py`, `touhou_rl/v420/contracts.py` | imported |
| 106-dim observation + `Policy(106, 64, 18)` | `tools/rl/v431_arm_a.py` | imported |
| per-frame recorded masks/hashes | `tools/rl/v431_dense_driver.py::build_masks` | imported |

The frozen design was **asserted**, not assumed: at start-up the executor compares its own
constants with v4.5.0's module (`N_CAND 18`, `DECISION_FRAMES 2`, `DECISIONS 300`,
`HIDDEN 64`, `LR 1e-3`, `BATCH 256`, `EPOCHS 200`, `TEMPERATURE 1.0`, `PREFIX_FRAMES 8663`,
`R24_SEED 12`, `TRAIN_WINDOWS 13-16`, `DEV_WINDOWS 11/12/17/18`, `R24_OFFSETS`) and refuses to
run on any drift. The only two things that differ from v4.5.0 are the ones prereg §2 names:
**H = 240** and **≤ 18 children alive at once**.

---

## 0. Bottom line (raw counts only)

| arm | successes / episodes | rate |
| --- | --- | --- |
| **HZ greedy (P1, deterministic)** | **900 / 3,600** | **25.0000 %** |
| **HZ stochastic (P2, T = 1.0)** | **284 / 3,600** | **7.8889 %** |
| `C-fair` (v4.3.2, uniform random, frozen reference, prereg §1) | 14 / 1,200 | 1.1667 % |
| deployable constant actions (v4.3.2 `constants.json`, frozen reference) | 0 / 144 | 0 % |

Gates: D3 fidelity **5/5 PASS**; labeller selfcheck **18/18** twice (this run's parallel
labeller at H = 600 **and** v4.5.0's own frozen CLI at H = 600); serial/parallel **22/22 states
bit-identical** (396/396 candidate labels), and also bit-identical to v4.5.0's own
`label_state`; audio **68/68 `th08.cfg` muted**.

Prereg §3's numeric conditions, read off the raw counts above (the *verdict* is the analysis
pass's; this table only states which numbers are above/below which line):

| condition | prereg line | this run's counts | line met by the counts? |
| --- | --- | --- | --- |
| P1 stochastic pooled rate | **> 13.4444 %** (v4.5.0) | **284/3,600 = 7.8889 %** | **no** |
| P2 (a) dev windows with ≥ 1 greedy success | ≥ 3/4 | **2/4** (w17, w18) | **no** |
| P2 (b) seeds with ≥ 1 greedy success | ≥ 2/3 | **2/3** (seed 1, seed 2) | yes |
| P2 (c) greedy 12-cell successes | > 3 | **3** | **no** (3 is not > 3) |

---

## 1. Steps, exit codes, wall clock

All engine work ran under WSL, repo at `/mnt/d/WorkShop/Touhou_RL`, engine
`/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern` (sha256
`691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`), venv
`/root/v400-venv/bin/python` (Python 3.10.12, torch 2.14.1, numpy 2.2.6, 20 cores, 23 GB).
Launch environment of every engine start: `SDL_AUDIODRIVER=dummy`, no `DISPLAY`, no
`WAYLAND_DISPLAY`, freshly generated muted `th08.cfg` (recorded per run in every summary).

| # | step | command (abbreviated) | rc | wall |
| --- | --- | --- | --- | --- |
| 1 | **labeller selfcheck (this run's parallel labeller, H = 600)** | `v480_hz_label.py --mode selfcheck --horizon 600 --parallel 18` | **0** | 6.161 s |
| 2 | **serial vs parallel tags** (≥ 20 states) | `--mode parallel-check --horizon 240 --parallel 18 --states 22 --windows 12,17,18,11` | **0** | 137.3 s |
| 3 | **D3 fidelity gate** | `--mode fidelity` → `v432_fork_arm.py --mode fidelity --seeds 12` | **0** | 6.345 s (report 6.209 s) |
| 4 | **labeller selfcheck (v4.5.0's own frozen CLI, H = 600)** | `--mode selfcheck-v450` → `v450_cf_label.py --mode selfcheck` | **0** | 5.560 s |
| 5 | R0 collect, seed 0 / 1 / 2 | `--mode collect --round 0 --behavior random --seed {0,1,2} --horizon 240 --parallel 18` | **0** (3/3) | 289 s / 781 s / 510 s |
| 6 | R0 train, seed 0 / 1 / 2 | `--mode train --round 0 --seed S` (v4.5.0 CLI) | **0** (3/3) | 3 s / 4 s / 4 s |
| 7 | R1 collect, seed 0 / 1 / 2 | `--mode collect --round 1 --behavior policy --seed S --horizon 240 --parallel 18` | **0** (3/3) | 1,458 s / 876 s / 649 s |
| 8 | R1 train, seed 0 / 1 / 2 | `--mode train --round 1 --seed S` | **0** (3/3) | 4 s / 3 s / 4 s |
| 9 | R2 collect, seed 0 / 1 / 2 | `--mode collect --round 2 --behavior policy --seed S --horizon 240 --parallel 18` | **0** (3/3) | 1,382 s / 1,212 s / 1,259 s |
| 10 | R2 train, seed 0 / 1 / 2 | `--mode train --round 2 --seed S` | **0** (3/3) | 4 s / 4 s / 4 s |
| 11 | dev greedy, seed 0 / 1 / 2 | `--mode eval --mode-kind greedy --episodes 300 --round 2 --split dev` | **0** (3/3) | 175 s / 286 s / 409 s |
| 12 | dev stochastic, seed 0 / 1 / 2 | `--mode eval --mode-kind stochastic --episodes 300 --round 2 --split dev` | **0** (3/3) | 217 s / 201 s / 239 s |
| 13 | label stats | `--mode stats` | 0 | < 2 s |
| 14 | audio audit (this run's own tree) | `--mode audit` | 0 | < 2 s |
| 15 | publish | `--mode publish` | 0 | < 2 s |

**28/28 production steps rc = 0** (24 pipeline steps + 4 gate steps, per-process exit codes in
`.tmp_v480_hz/logs/seed{0,1,2}_exit_codes.txt`). The three seeds ran as three **independent
pipelines**, one background job each (`.tmp_v480_hz/scripts/run_seed.sh <seed>`): each has its
own round-0 `random.Random(seed)`, its own `torch.manual_seed(seed)` initialisation, its own
labels and its own checkpoints; nothing is shared between seeds.

Timeline: gates 19:58:57 → 20:02:31; **production 20:03:19 → 21:02:11 = 3,532 s = 58 min 52 s**
(the longest pipeline was seed 0, 3,532 s of steps, so the wall clock equals seed 0's own sum);
stats/audit/publish 21:04:35 → 21:05.

---

## 2. Gates

### 2.1 D3 fidelity — `fidelity_d3.json`, rc = 0

| assertion | passed |
| --- | --- |
| 1 `HELLO` role = shadow | **true** |
| 2 `DEBUG` threads = 1 before and after PARK | **true** |
| 3 prefix walk: 2,165 recorded checkpoints, 0 mismatches, final frame 8,663 | **true** |
| 4 R24's 18 constant candidates reproduce `first_death_offset` 18/18 | **true** |
| 5 `PARK` → `OK park=1 … frame=8663` | **true** |

`all_pass = true`, wall 5.338 s (prefix walk 2.392 s), `post_park_parent.match = true` (the
parent re-stepped one frame after PARK and reproduced the recorded frame-8,664 hash).
Private data dir `.tmp_v480_hz/d3/data/fidelity-d3/w12` with a freshly generated muted
`th08.cfg` (60 bytes, `musicMode/playSounds/musicVolume/sfxVolume` = 0). sha256
`9a8915994c28dcef…`.

### 2.2 Labeller selfcheck, H = 600 — two independent paths, both 18/18

The gate is a **600-frame** comparison against R24's recorded offsets and was **not** run at
H = 240 (prereg §1). Window 12, PARK at frame 8,663.

| cand | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
| --- | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R24 | 195 | 124 | 58 | 306 | 286 | 201 | 315 | 310 | 176 | 256 | 118 | 60 | 361 | 286 | 269 | 520 | 391 | 304 |
| this run's parallel labeller (`--parallel 18`) | 195 | 124 | 58 | 306 | 286 | 201 | 315 | 310 | 176 | 256 | 118 | 60 | 361 | 286 | 269 | 520 | 391 | 304 |
| v4.5.0's own `--mode selfcheck` (serial) | 195 | 124 | 58 | 306 | 286 | 201 | 315 | 310 | 176 | 256 | 118 | 60 | 361 | 286 | 269 | 520 | 391 | 304 |
| match | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |

* **this run's labeller**: 18/18, `all_pass = true`, rc = 0; labelling 3.1172 s for 4,554 child
  frames with **18 children alive** (9,144 `CHILD` commands, 9,162 reply lines, max
  concurrent children 18, `spawn_ok = quit_ok = 18`), 6.161 s total. All 18 children started
  at frame 8,663 with a state byte-identical to the parked parent
  (`baseline_state_equal_parent = 18/18`). sha256 `ff43d3e3099d1ba8…`.
* **v4.5.0's frozen CLI** on this run's own private data dir: 18/18, `all_pass = true`, rc = 0,
  4.757 s (serial, `max_concurrent_children = 1`, 2.1502 s labelling). sha256
  `e405ad851f7aeec5…`; wrapper `labeller_selfcheck_v450_wrapper.json`
  sha256 `2a19968e4b69f0b2…`.

Both paths agree with R24 **and with each other**, so the new file's parallel labeller cannot be
passing the gate by a lucky selfcheck harness.

### 2.3 Serial vs parallel tags (prereg §2: ≥ 20 states) — `parallel_vs_serial_tags.json`, rc = 0

The same implementation was run at **H = 240** on the same 22 states (window 12, frames
8,663 – 8,705, one state per decision, uniform-random behaviour drawn from
`random.Random(480)`), three times per state:

| comparison | states | candidate labels | bit-identical |
| --- | --- | --- | --- |
| `--parallel 1` vs `--parallel 18` (this run's implementation) | 22/22 | **396/396** | **all 22 states** |
| v4.5.0's own `label_state` vs `--parallel 18` | 22/22 | **396/396** | **all 22 states** |

"Bit-identical" means all four of `safe[18]`, `alive_frames[18]`, `frames_executed[18]` and
`terminals[18]` are equal — not just `safe`. Per-state cost (same parent, back-to-back):

| mode | mean | median | min | max |
| --- | --- | --- | --- | --- |
| `--parallel 1` (this implementation) | 1.9704 s | 1.9737 s | 1.6875 s | 2.3433 s |
| `--parallel 18` (this implementation) | 2.1264 s | 2.1318 s | 1.8134 s | 2.4914 s |
| v4.5.0 `label_state` (serial) | 1.9553 s | 1.9602 s | 1.6796 s | 2.2922 s |

Ratio serial/parallel = **0.927** (i.e. the parallel path is ~7 % **slower** per state in this
side-by-side; see §3.3). Each row also records `max_concurrent_children` (1 vs 18) and the
child-command count (identical in both modes).

---

## 3. Labelling (prereg §2)

### 3.1 H = 240 for every label; 18 children alive; anchors/windows as v4.5.0

H = 240 (40 decisions) in **every one of the 5,798 rows** (checked, see §3.4), `parallel = 18`
in every row. Anchors, windows, decision cap, behaviour policies, DAgger rounds and the
`build_features` decision index are v4.5.0's: one parked parent per training window (13–16)
starting at frame 8,663, one trajectory per (seed, round, window) walked until **death** or
**300 decisions**, every decision labelled (no stride, no state cap).

### 3.2 States and labels

| seed | round | behaviour | states | labels | safe rate | all-unsafe | mean cost/state | wall | decisions per window (13/14/15/16) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | uniform random | 262 | 4,716 | 0.2629 | 108 (41.22 %) | 1.0513 s | 289 s | 76/61/56/69 |
| 0 | 1 | R0 policy, argmax | 923 | 16,614 | 0.3034 | 116 (12.57 %) | 1.5586 s | 1,456 s | 202/220/276/225 |
| 0 | 2 | R1 policy, argmax | 918 | 16,524 | 0.4085 | 64 (6.97 %) | 1.4864 s | 1,380 s | 171/147/**300**/**300** |
| 1 | 0 | uniform random | 545 | 9,810 | 0.3525 | 110 (20.18 %) | 1.4051 s | 781 s | 117/39/89/**300** |
| 1 | 1 | R0 policy, argmax | 600 | 10,800 | 0.2556 | 122 (20.33 %) | 1.4330 s | 874 s | 71/177/127/225 |
| 1 | 2 | R1 policy, argmax | 865 | 15,570 | 0.3767 | 114 (13.18 %) | 1.3812 s | 1,210 s | 171/145/297/252 |
| 2 | 0 | uniform random | 395 | 7,110 | 0.2748 | 111 (28.10 %) | 1.2548 s | 510 s | 102/101/92/100 |
| 2 | 1 | R0 policy, argmax | 507 | 9,126 | 0.2102 | 120 (23.67 %) | 1.2487 s | 648 s | 56/147/127/177 |
| 2 | 2 | R1 policy, argmax | 783 | 14,094 | 0.3962 | 57 (7.28 %) | 1.5859 s | 1,258 s | 40/143/**300**/**300** |
| **total** | | | **5,798** | **104,364** | | **922 (15.90 %)** | **1.4262 s** | | |

Per round (all three seeds): R0 **1,202** states / 21,636 labels / safe 0.3075 / all-unsafe
329 (27.37 %); R1 **2,030** / 36,540 / 0.2660 / 358 (17.64 %); R2 **2,566** / 46,188 / 0.3940 /
235 (9.16 %). States with **all 18 candidates safe: 0** (v4.5.0 had 4 / 29 / 24 at H = 120).
`alive_frames` over all 104,364 labels: mean **151.85**, median **157**, min 0, max 240
(H = 240 is the ceiling). Labelled frames span **8,663 – 9,261** (300 distinct frames, one full
300-decision segment, same span as v4.5.0).

`safe`-count histogram over the 18 candidates per state (index = number of safe candidates):

```
R0  [329, 7, 37, 57, 60, 86, 80, 89, 89, 99, 103, 65, 57, 28, 11, 3, 2, 0, 0]
R1  [358, 80, 175, 280, 243, 159, 130, 121, 81, 81, 96, 79, 84, 44, 15, 4, 0, 0, 0]
R2  [235, 33, 85, 130, 122, 185, 228, 290, 253, 234, 270, 216, 168, 73, 36, 7, 1, 0, 0]
```

### 3.3 Cost: 1.4262 s per labelled state (prereg §4 expected ≤ 0.25 s)

Measured over all 5,798 states: **mean 1.4262 s, median 1.5528 s, min 0.0575 s, max
3.1128 s**; total engine time **8,269.4 s** for labelling. Prereg §4 estimated
"5,000–6,000 states × (18 parallel × 240 frames) ≈ 25–40 min" with a **≤ 0.25 s/state** target;
the labelling wall clock was **≈ 52 min** (three seed pipelines concurrently) and the per-state
cost is **5.7× the target**.

**The parallel labeller does not reduce the wall clock, and this is mechanical, not an
implementation accident.** The engine's template loop
(`third_party/th08-rl/src/rlharness/fork.cpp`) forwards `CHILD <handle> …` to one child and
then blocks in `poll()` for that child's reply: there is one request/reply channel per parked
parent, and a child advances only when its own command is delivered. So both modes issue the
**identical number of wire commands per state**:

```
18 spawns + 18 baseline STATE + 18 x 240 STEP + 18 x 240 STATE + 18 QUIT = 8,694 commands
```

and the only difference is their **order**. The 22-state comparison recorded the child-command
count per state in both modes and they are **equal in all 22 states** (the count varies from
5,742 to 8,694 because a child that dies early stops receiving commands; 8,694 is the maximum,
i.e. no candidate died). With 18 live children the per-command latency is
slightly *worse* (each round wakes a different process, cold caches, extra scheduler trips):
0.927× in the controlled 22-state comparison (§2.3) and 0.69× on the H = 600 selfcheck
(3.1172 s parallel vs 2.1502 s serial, same 4,554 frames). Production nevertheless measured
1.4262 s/state vs the 1.97 s/state of the serial mode in the side-by-side run, because the
side-by-side ran under a much heavier external load (see §8.5) — the two numbers are not a
clean A/B and are reported as measured, not normalised.

Consequence for the prereg's contingency ("若单状态成本 > 0.35 s，可把 `--parallel` 提到 18 并把 H
保持不变"): `--parallel` was **already at the 18 cap** in every production run and **H was kept
at 240**; nothing was lowered or raised to chase the cost target. The 0.35 s threshold is
exceeded (1.4262 s) and is recorded here as a deviation, not adjusted away.

### 3.4 Per-row integrity census (all 5,798 rows, all 104,364 labels)

Re-derived from the nine label files, zero violations:

| invariant | violations |
| --- | --- |
| `H == 240` in every row | 0 |
| `parallel == 18` in every row | 0 |
| `max_concurrent_children == 18` in every row | 0 |
| `child_slots_used == 18` in every row | 0 |
| `children.spawn_ok == children.quit_ok == 18` in every row | 0 |
| `len(safe) == len(alive_frames) == 18`; `safe ∈ {0,1}`; `0 ≤ alive ≤ 240` | 0 |
| **`alive_frames == frames_executed − 1` on every `safe == 0` label** (R24's offset rule) | 0 |
| **`alive_frames == 240` on every `safe == 1` label** (H ceiling rule) | 0 |

The last two are the label definition itself: a death offsets one frame (the death frame is
excluded), a survivor is capped at H — exactly v4.5.0's rule, now verified over every label
rather than a sample. Child slots used 18 of the template's hard cap 32; `ERR
spawn-capacity` never occurred; every child was `QUIT` (`OK bye`) before the next `PARK`
released the template (`label_state_parallel` raises otherwise, and the run would have aborted
with rc = 4).

---

## 4. Training (prereg §1: BCE, Adam 1e-3, batch 256, 200 epochs, dev never read)

v4.5.0's own `--mode train`, run as a subprocess with `--work-dir .tmp_v480_hz`, so the
optimiser, the loss, the 200 fixed epochs, the `numpy.default_rng(seed)` permutation and the
`torch.manual_seed(seed)` initialisation are the frozen v4.5.0 code path, not a copy. Round *k*
trains on the labels of rounds 0..k and refuses a round whose summary is not
`status: complete` or whose label file sha256 differs from the recorded one. The observations
are re-fed through `build_features` at train time and every row's vector is hashed:
**all 10,232 row-checks across the 9 training runs reproduced their recorded
`features_sha256`** (a mismatch aborts; none occurred).

| seed | round | rounds used | states | labels | positive rate | loss epoch 1 → 200 | final BCE | train acc | ckpt sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | [0] | 262 | 4,716 | 0.262935 | 0.687704 → 0.336429 | 0.336416 | 0.853690 | `b627bdfc1d41aff6…` |
| 0 | 1 | [0,1] | 1,185 | 21,330 | 0.294468 | 0.679063 → 0.336943 | 0.336744 | 0.843225 | `06655bdff24b8a1d…` |
| 0 | 2 | [0,1,2] | 2,103 | 37,854 | 0.344244 | 0.675292 → 0.375412 | 0.374522 | 0.824695 | `15135b3c92b21143…` |
| 1 | 0 | [0] | 545 | 9,810 | 0.352497 | 0.698373 → 0.392238 | 0.391826 | 0.816514 | `4797fa8fae4e1b09…` |
| 1 | 1 | [0,1] | 1,145 | 20,610 | 0.301747 | 0.691836 → 0.354889 | 0.354434 | 0.828918 | `75e387a5fa015d57…` |
| 1 | 2 | [0,1,2] | 2,010 | 36,180 | 0.334024 | 0.686967 → 0.401284 | 0.401139 | 0.806772 | `884cb32f3f7865e6…` |
| 2 | 0 | [0] | 395 | 7,110 | 0.274824 | 0.692532 → 0.345510 | 0.345098 | 0.843319 | `a2c5703aabe568c2…` |
| 2 | 1 | [0,1] | 902 | 16,236 | 0.238482 | 0.686801 → 0.318172 | 0.317772 | 0.855445 | `3e3e64e0a20922e4…` |
| 2 | 2 | [0,1,2] | 1,685 | 30,330 | 0.311771 | 0.681686 → 0.393557 | 0.393019 | 0.813518 | `30c838c27e35c50f…` |

Full 200-epoch loss curves and per-candidate accuracies: `train/seed{S}_round{R}.json`, index
in [`train_index.json`](train_index.json). Checkpoints stay in
`.tmp_v480_hz/ckpt/seed{0,1,2}/round{0,1,2}.pt` (34,387 bytes each; full sha256 in §7).

**Greedy behaviour on the training windows during collection** (the DAgger behaviour, argmax):
R1's policy walked all 300 decisions in **1** of 12 cells (seed 1, w16 — inherited from its
round-0 random trajectory); R2's policy walked all 300 decisions in **4** of 12 cells (seed 0
w15, w16; seed 2 w15, w16). Every other (seed, round, window) trajectory ended in a death.

---

## 5. Evaluation (prereg §1), dev windows 11/12/17/18, start frame 8,663, 600 frames

`round2.pt` of each seed, evaluated by **v4.5.0's own `--mode eval`** (one parked parent per dev
window, `run_episode` verbatim: 2 frames/decision, 300-decision cap, always `QUIT`), **300
episodes per (seed, window)** for both kinds. Every eval summary recorded
`gate.all_pass = true` and `cfg_muted = true` for its 4 windows, and the `ckpt_sha256` it loaded
matches the training record (checked for all 6 eval runs).

### 5.1 P1 — greedy (12 deterministic results)

`survived / 300` per cell, mean `return_decisions` in parentheses:

| seed | w11 | w12 | w17 | w18 | successes |
| --- | --- | --- | --- | --- | --- |
| 0 | 0/300 (33.0) | 0/300 (164.0) | 0/300 (61.0) | 0/300 (31.0) | 0/1,200 |
| 1 | 0/300 (33.0) | 0/300 (117.0) | **300/300** (300.0) | 0/300 (31.0) | 300/1,200 |
| 2 | 0/300 (35.0) | 0/300 (69.0) | **300/300** (300.0) | **300/300** (300.0) | **600/1,200** |
| **by window** | **0/900** | **0/900** | **600/900** | **300/900** | **900/3,600 = 25.0000 %** |

Because greedy is deterministic, the 12 (seed, window) outcomes are 12 distinct results, each
repeated 300× (`distinct_outcomes = 1` in all 12 cells). The cells that succeed are
**(1, w17), (2, w17), (2, w18)** — **3 of 12 cells**, on **2 of 4 windows** (w17, w18) and
**2 of 3 seeds** (seeds 1 and 2).

### 5.2 P2 — stochastic (softmax(logits / 1.0), 3,600 episodes)

| seed | w11 | w12 | w17 | w18 | successes |
| --- | --- | --- | --- | --- | --- |
| 0 | 13 (61.9) | 26 (123.0) | 38 (117.7) | 6 (45.3) | 83/1,200 |
| 1 | 8 (60.4) | 6 (77.4) | 50 (139.7) | 3 (39.6) | 67/1,200 |
| 2 | 10 (65.2) | 16 (80.9) | 103 (160.8) | 5 (57.1) | 134/1,200 |
| **by window** | **31/900** | **48/900** | **191/900** | **14/900** | **284/3,600 = 7.8889 %** |

Sampler: `torch.multinomial(torch.softmax(logits / 1.0, -1), 1)` with a `torch.Generator`
seeded `seed * 1000 + 7`, sequential over windows/episodes (recorded in every eval summary).
Per-cell `distinct_outcomes` is 47–128, so the 3,600 rows are genuinely distinct episodes.
Per-episode rows: [`eval_greedy.jsonl`](eval_greedy.jsonl) (3,600),
[`eval_stochastic.jsonl`](eval_stochastic.jsonl) (3,600); combined summaries:
[`eval_greedy_summary.json`](eval_greedy_summary.json),
[`eval_stochastic_summary.json`](eval_stochastic_summary.json).

---

## 6. Side by side with v4.5.0 (raw counts only — no test, no inference)

v4.5.0's counts are read from its own summaries
(`.tmp_v450_cf/eval/seed{0,1,2}/eval_{greedy,stochastic}_dev.summary.json`, read-only).

| arm | v4.5.0 (H = 120) | v4.8.0 (H = 240) |
| --- | --- | --- |
| greedy, pooled | **900 / 3,600 = 25.0000 %** | **900 / 3,600 = 25.0000 %** |
| stochastic, pooled | **484 / 3,600 = 13.4444 %** | **284 / 3,600 = 7.8889 %** |
| greedy cells with a success | 3 / 12 (w12, w17) | 3 / 12 (w17, w18) |
| greedy windows with a success | 2 / 4 | 2 / 4 |
| greedy seeds with a success | 2 / 3 | 2 / 3 |
| labelled states / candidate labels | 5,166 / 92,988 | 5,798 / 104,364 |
| label safe rate (all rounds) | 0.4701 / 0.5591 / 0.5793 | 0.3075 / 0.2660 / 0.3940 |
| states with all 18 candidates unsafe | 325 / 332 / 307 | 329 / 358 / 235 |

### 6.1 stochastic per (seed, window)

| seed | arm | w11 | w12 | w17 | w18 | total |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | v4.5.0 | 8 | 101 | 106 | 5 | 220/1,200 |
| 0 | **v4.8.0** | 13 | 26 | 38 | 6 | **83/1,200** |
| 1 | v4.5.0 | 4 | 33 | 96 | 10 | 143/1,200 |
| 1 | **v4.8.0** | 8 | 6 | 50 | 3 | **67/1,200** |
| 2 | v4.5.0 | 11 | 25 | 69 | 16 | 121/1,200 |
| 2 | **v4.8.0** | 10 | 16 | 103 | 5 | **134/1,200** |

### 6.2 greedy per (seed, window) — successes / 300

| seed | arm | w11 | w12 | w17 | w18 | cells with a success |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | v4.5.0 | 0 | **300** | **300** | 0 | 2/4 |
| 0 | v4.8.0 | 0 | 0 | 0 | 0 | 0/4 |
| 1 | v4.5.0 | 0 | 0 | **300** | 0 | 1/4 |
| 1 | v4.8.0 | 0 | 0 | **300** | 0 | 1/4 |
| 2 | v4.5.0 | 0 | 0 | 0 | 0 | 0/4 |
| 2 | v4.8.0 | 0 | 0 | **300** | **300** | 2/4 |

The v4.5.0 rows are quoted from its recorded summaries, not re-measured. The two runs were
separate executions (different label files, different initialisations and different training
data volume), so this is a **directional, cross-run** comparison — not a paired contrast, and
no statistical claim is made here.

---

## 7. Artifacts

Copy of record: `Document/Update/Alpha/v4.8.0/evidence/HZ/`. Every file's sha256, its size, the
path it was copied from and a byte-identity re-check are in [`manifest.json`](manifest.json).

| file | bytes | sha256 |
| --- | --- | --- |
| `labels_round0.jsonl` (1,202 rows) | 3,962,055 | `769b7c99bb73fdba…` |
| `labels_round1.jsonl` (2,030 rows) | 6,679,478 | `afec4dc80a9292ff…` |
| `labels_round2.jsonl` (2,566 rows) | 8,428,936 | `00eafd897f5e234f…` |
| `eval_greedy.jsonl` (3,600 rows) | 2,571,972 | `94587858ceabfd50…` |
| `eval_stochastic.jsonl` (3,600 rows) | 2,590,511 | `9cba31face48d6de…` |
| `eval_greedy_summary.json` | 15,618 | `18fdc5dcb90f375e…` |
| `eval_stochastic_summary.json` | 15,949 | `92adbe7292b47b78…` |
| `labeller_selfcheck.json` (H = 600, 18/18) | 14,806 | `ff43d3e3099d1ba8…` |
| `labeller_selfcheck_v450.json` (frozen v4.5.0 CLI, H = 600, 18/18) | 14,531 | `e405ad851f7aeec5…` |
| `labeller_selfcheck_v450_wrapper.json` | 1,494 | `2a19968e4b69f0b2…` |
| `parallel_vs_serial_tags.json` (22 states, 396 labels) | 74,127 | `c05ba754b42de931…` |
| `labels_stats.json` | 10,217 | `c404b54ab2ba314d…` |
| `audio_audit.json` (68/68 muted) | 10,613 | `2852936a0e9ee987…` |
| `fidelity_d3.json` (copy of the D3 gate report) | 26,563 | `9a8915994c28dcef…` |
| `train_index.json` | 15,630 | `47484bee39a96b6e…` |
| `train/seed{S}_round{R}.json` (9 files) | 4,054–4,105 | see `manifest.json` |
| `RUN.md` | this file | see `manifest.json` |

`labels_round{R}.jsonl` is the row-for-row concatenation of the three per-seed label files
(`seed0 → seed1 → seed2`, each row already carries `seed`); the manifest lists each source
file's sha256 next to the concatenation's. `eval_{greedy,stochastic}.jsonl` is the same for the
three per-seed eval files (1,200 rows each, in `seed0 → seed1 → seed2` order).

Row schema (one JSON object per line, `schema = v480-hz-label/1`):
`round seed window traj_index state_index decision frame features_sha256 safe[18]
alive_frames[18] behavior behavior_action behavior_mask park_reply child_replies_digest
child_reply_lines children{handles,masks,frames_executed,terminals,baseline_frames,wall_s,
spawn_ok,quit_ok,baseline_frame_ok,baseline_state_equal_parent,spawn_reply_example,
quit_reply_example} child_slots_used max_concurrent_children parallel H obs
state_reply(first decision of each trajectory) label_wall_s`.
`obs` is v4.5.0's `compact_observation` (state fields + the 12 nearest live bullets, 4 enemies,
the nearest in-use laser and the three engine counts) — exactly the subset `build_features`
reads, which is why every row's `features_sha256` reproduces at train time.

Checkpoints stay in `.tmp_v480_hz/ckpt/seed{0,1,2}/round{0,1,2}.pt` (34,387 bytes each):

```
seed0/round0.pt  b627bdfc1d41aff66a9e567e3242f3eade3afe28f73fb00a88ef29de62a46dbc
seed0/round1.pt  06655bdff24b8a1d0fa7cf78d36eb14b7966614280141117510b36ca1799bace
seed0/round2.pt  15135b3c92b21143b179ed75fe6ff35cdba87e4db3a07089778ff7f3a7eee64d
seed1/round0.pt  4797fa8fae4e1b0934675b06f31dba97f7709cb7581f09212aa4f75f04fc06fb
seed1/round1.pt  75e387a5fa015d57139c59e1da02d7260ce4982677c096e74ec9da1a1827ec47
seed1/round2.pt  884cb32f3f7865e60de565cfb99982b63b6373b6011d1c4e5adf1c344201fff8
seed2/round0.pt  a2c5703aabe568c27414888807b15a95f3f6ac914107f95c7e699eebbe2fe009
seed2/round1.pt  3e3e64e0a20922e4c0c7b43ee3b59ee6c070a3bd3ad30101364ecc7297cffc1e
seed2/round2.pt  30c838c27e35c50ff5b33a17057a0d0f102e1d9174a6379e74181a41e11ccdf3
```

Module hashes used by every step (re-verified at start-up, a mismatch refuses to run):
`tools/rl/v450_cf_label.py` `b18ce9045e19f40d193c04452bf22b6bc0ab64bfef62f1605fffdcc30772f09a`,
`tools/rl/v432_fork_arm.py` `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b`,
`tools/rl/v480_hz_label.py` `2da3052f6133833cc532b8710bcf06ed77589b96f59b2f41e503d0a5701bbe43`.

---

## 8. Deviations and choices (all of them)

1. **Cost is 5.7× the prereg's target and the brief's contingency could not be applied.**
   Measured 1.4262 s per labelled state (median 1.5528 s), 8,269.4 s of engine time, ≈ 52 min of
   labelling wall clock with three seed pipelines concurrent. Prereg §4 expected ≤ 0.25 s/state
   and 25–40 min. The brief's contingency was "if the per-state cost exceeds 0.35 s, raise
   `--parallel` to 18 and keep H": `--parallel` was **already 18** (the cap) in every production
   run and **H stayed 240** — nothing was lowered.
2. **The parallel labeller does not speed labelling up (recorded, not "fixed").** The template
   loop serialises `CHILD` commands through one parent (`fork.cpp`: write to the child, then
   `poll()` for its reply), so both modes issue the identical 8,694 wire commands per state and
   differ only in their order. Measured: 0.927× (22-state controlled comparison, §2.3) and 0.69×
   (H = 600 selfcheck, 3.1172 s vs v4.5.0's 2.1502 s). The labels are unaffected — that is what
   §2.3 proves: 396/396 bit-identical, plus 396/396 identical to v4.5.0's own `label_state`.
   The implementation is the one the brief specifies (spawn ≤ 18 children first, then
   `STEP <mask> 1` round-robin, one state read per frame per live child, then `QUIT`).
3. **Two selfchecks, not one.** The brief asked for "the v4.5.0 selfcheck path, not H = 240".
   Both were run at H = 600 and both pass 18/18: this run's own parallel labeller
   (`labeller_selfcheck.json`) and v4.5.0's frozen CLI as a subprocess
   (`labeller_selfcheck_v450.json`). Neither used H = 240 for a gate.
4. **`--mode publish` needed its destination `train/` subdirectory to exist.** It was created
   with `mkdir -p` before publishing; the executor was **not** edited after production, so its
   sha256 is the same before and after publishing (`2da3052f…`).
5. **A concurrent external experiment shared the machine.** At the start of this run other
   agents' runs held 40–100 `th08-modern` processes (`.tmp_v500_reg`, `.tmp_v470_bcrl`,
   `.tmp_v460_ma`), and load average moved between 3.4 and 7.3 on 20 cores during the run. This
   affects **timing only** — every label and every episode is a `fork()` of a parked template,
   so load cannot change a trajectory. It is why the side-by-side run measured 1.97 s/state
   while production measured 1.43 s/state for the same H, and why the H = 600 selfcheck shows a
   0.69× ratio while the 22-state comparison shows 0.93×. Both are reported as measured.
6. **R0's trajectories are identical to v4.5.0's; R1/R2's are not.** Round 0's behaviour is
   uniform random from `random.Random(seed)`, so with the same seed and the same engine it
   reproduces v4.5.0's round-0 state counts exactly — **262 / 545 / 395 states** and decisions
   **76/61/56/69, 117/39/89/300, 102/101/92/100** in both runs, including seed 1's round-0
   survival of all 300 decisions on w16. Only the *labels* differ (H = 240 vs 120). Rounds 1 and
   2 are governed by the trained policy, which differs because its labels differ, so their
   state counts are not row-aligned with v4.5.0 (R1 923/600/507 here vs 545/918/614 there;
   R2 918/865/783 vs 495/629/763). This is exactly what a single-factor change of the labels
   implies, and it is why §6 compares evaluation counts, not per-state labels.
7. **No states with all 18 candidates safe at H = 240** (v4.5.0 had 4 / 29 / 24 at H = 120).
   Consistent with a longer horizon: `safe(c)` is monotone in H, so `safe@240 ⊆ safe@120` for
   every candidate, and the all-unsafe fraction can only grow. R0's all-unsafe count moved only
   325 → 329 states, i.e. four round-0 states crossed the line.
8. **`decisions_executed` in the collect summaries counts the decision during which the death
   happened** (that decision's state was alive when it was labelled), exactly as in v4.5.0;
   `run_episode`'s `return_decisions` counts only surviving decisions. The two conventions are
   never mixed inside one file.
9. **Behaviour-action RNG scope**: round 0 uses one `random.Random(seed)` per seed pipeline,
   consumed window by window (window 13 first), not re-seeded per window — same as v4.5.0.
10. **Eval rows are v4.5.0's `run_episode` records** with `seed`, `mode_kind`, `split` and
    `ckpt_sha256` added; `terminal_reply` was dropped to keep the files readable. No episode was
    invalid (`invalid = false` in all 7,200 rows).
11. **Audio (AGENTS.md §9.3).** Every engine start used a freshly generated muted `th08.cfg`
    (`tools/rl/v400_make_cfg.py --out` then `--inspect`, refused if not muted — the refusal path
    is inside `build_private_data_dir`, imported from v4.3.2), `SDL_AUDIODRIVER=dummy` and no
    `DISPLAY`/`WAYLAND_DISPLAY` (recorded as `launch_env` in every summary). The final audit of
    **this run's own** tree (`.tmp_v480_hz/**`, including the D3 and v4.5.0-selfcheck data dirs):
    `audio_audit.json` — **68 `th08.cfg` found, 68 decoded, 68 muted, 0 audible, 0 errors**
    (`all_muted = true`). The shared audit script was **not** run, because it writes a fixed path
    (`Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json`); `--mode audit` decodes
    the same four fields into this run's own JSON instead.
12. **No `git add`/`git commit`**, no deletion, move or overwrite of any listed asset, no
    `pkill`. Written paths: `tools/rl/v480_hz_label.py` (new),
    `Document/Update/Alpha/v4.8.0/evidence/HZ/**` (new), `.tmp_v480_hz/**` (new). Nothing under
    `touhou_rl/**`, `tools/rl/v43*.py`, `tools/rl/v45*.py`, `tools/rl/v46*.py`,
    `Document/Update/Alpha/v4.3.1|v4.3.2|v4.3.3|v4.4.0|v4.5.0|v4.6.0/**` or any preregistration
    was touched (v450's `b18ce904…` and v432's `ae43ec9c…` are unchanged from the values
    recorded before the run, and the executor pins both).
13. **`manifest.json` is written last**, by `.tmp_v480_hz/scripts/finalise.py`, after `RUN.md`
    and the frozen v4.5.0 selfcheck JSON are placed in this directory — so that this file and
    every artifact carry their own sha256 and the byte-identity of each copy is re-verified
    against its `.tmp_v480_hz/` source. The tool's own `--mode publish` writes the same manifest
    without those two files (it cannot hash a file it has not been given); the finaliser's
    version is the one of record.
14. **Process hygiene**: at the end of the run,
    `pgrep -af th08-modern | grep -c .tmp_v480_hz` = **0** (0 engine processes mention this
    run's work dir; the 12 `th08-modern` processes still alive at 21:05 all belong to another
    agent's `.tmp_v500_reg` run and were not touched).
15. `analysis.json`, `ANALYSIS.md`, `README_INDEX.md`, `SUMMARY_FOR_DECISION.md` are **not** in
    this directory: they belong to the independent analysis pass (prereg §3.1/§3.2).

---

## 9. Anomalies worth knowing before the analysis

1. **The greedy cells that succeed changed, while the count did not.** Both runs have 3/12
   cells with a success and 900/3,600 greedy episodes. v4.5.0's successes were (0,w12), (0,w17),
   (1,w17); this run's are (1,w17), (2,w17), (2,w18). **w12 went 300/900 → 0/900** and
   **w18 went 0/900 → 300/900**. So "3 of 12" hides a complete change of *which* windows the
   deterministic policy can solve, and P2's (c) condition cannot distinguish them.
2. **Stochastic fell in 2 of 3 seeds** (seed 0: 220 → 83; seed 1: 143 → 67; seed 2: 121 → 134),
   and the drop is concentrated in w12 (159 → 48 across seeds) and w11 (23 → 31 is flat) —
   while w17 improved for seed 2 (69 → 103). The w17 column carries 191 of the 284 successes
   (67 %).
3. **Greedy is much worse than its pooled rate suggests**: 9 of the 12 deterministic cells die
   at 31–164 decisions, and 0/900 on both w11 and w12. The pooled 25 % is three cells × 300
   identical repetitions (ICC = 1, deff = 300) — not 3,600 independent samples (prereg §5).
4. **The training-time greedy behaviour is weak on the training distribution**: only 1 of 12
   R1 cells and 4 of 12 R2 cells walked all 300 decisions, and R1's is inherited from its
   round-0 random trajectory rather than earned by the round-0 policy.
5. **Round 1's safe rate (0.2660) is lower than round 0's (0.3075)**, and round 1 has the most
   all-unsafe states of any round (358, 17.64 %). Round 2 is better on both (0.3940 / 235,
   9.16 %). So the label distribution is *not* monotone in DAgger round, exactly as v4.5.0's
   round-2 trajectory lengths were not monotone either.
6. **`alive_frames` reaches 0** (a candidate that died on its first held frame) and the H = 240
   ceiling everywhere else; mean 151.85, median 157.
7. **Cost per state rises with the round** (R0 1.2786 s, R1 1.4441 s, R2 1.4813 s). Mechanically
   this is the longer parents (more decisions per window) plus more `stage_clear`/long horizons
   per state; it is not a protocol change — the same H = 240 and the same 18 live children were
   used in every round of every seed.
