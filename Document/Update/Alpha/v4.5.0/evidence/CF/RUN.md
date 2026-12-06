# v4.5.0 CF-001 — execution record (fork counterfactual labeller + DAgger)

Preregistration: [`PREREGISTRATION_CF_001.md`](../PREREGISTRATION_CF_001.md) (FROZEN 2026-11-21).
This file is the executor's record: **raw data, gates, counts, paths, hashes**.
**No statistics were run here** (prereg §3.1's Fisher / Clopper-Pearson analysis is a
separate, independent pass; `analysis.json` / `ANALYSIS.md` are deliberately absent
from this directory because they belong to that pass).

Executor: `tools/rl/v450_cf_label.py` (new, sha256
`b18ce9045e19f40d193c04452bf22b6bc0ab64bfef62f1605fffdcc30772f09a`).
Everything else is imported: `tools/rl/v432_fork_arm.py` (parked parent, SPAWN/CHILD/QUIT
transport, muted private data dir, prefix walk, five-assertion fidelity gate,
`run_episode`), `tools/rl/v431_arm_a.py` (`build_features`, `Policy`),
`tools/rl/v431_dense_driver.py` (`build_masks`), `touhou_rl/v420/counterfactual.py`
(`_terminal_of`, the death rule of `R24`/`C4`).

---

## 0. Bottom line (raw counts only)

| arm | successes / episodes | rate |
| --- | --- | --- |
| **CF greedy (P1, deterministic)** | **900 / 3,600** | **25.0000 %** |
| **CF stochastic (P2, T = 1.0)** | **484 / 3,600** | **13.4444 %** |
| `C-fair` (v4.3.2, uniform random) | 14 / 1,200 | 1.1667 % |
| deployable constant actions (`constants.json`) | 0 / 144 | 0 % |

Gates: D3 fidelity **5/5 PASS**; labeller selfcheck **18/18** (R24 bit for bit);
audio **66/66 `th08.cfg` muted**.

---

## 1. Steps, exit codes, wall clock

All engine work ran under WSL, repo at `/mnt/d/WorkShop/Touhou_RL`, engine
`/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern`
(sha256 `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`),
venv `/root/v400-venv/bin/python` (Python 3.10.12, torch 2.14.1, numpy 2.2.6).

| step | command | rc | wall |
| --- | --- | --- | --- |
| D3 fidelity gate | `v432_fork_arm.py --mode fidelity --seeds 12 --work-dir .tmp_v450_cf/d3 --out .tmp_v450_cf/d3/fidelity.json` | 0 | 4.418 s (report 3.812 s) |
| labeller selfcheck | `v450_cf_label.py --mode selfcheck --out .tmp_v450_cf/labeller_selfcheck.json` | 0 | 3.587 s (labelling 1.520 s) |
| seed0 R0 collect | `v450_cf_label.py --mode collect --round 0 --behavior random --seed 0 --horizon 120 --tag prod-s0-r0` | 0 | 204.55 s |
| seed0 R0 train | `v450_cf_label.py --mode train --round 0 --seed 0` | 0 | 0.40 s |
| seed0 R1 collect | `… --round 1 --behavior policy --seed 0 --horizon 120 --tag prod-s0-r1` | 0 | 511.28 s |
| seed0 R1 train | `… --mode train --round 1 --seed 0` | 0 | 0.63 s |
| seed0 R2 collect | `… --round 2 --behavior policy --seed 0 --horizon 120 --tag prod-s0-r2` | 0 | 486.99 s |
| seed0 R2 train | `… --mode train --round 2 --seed 0` | 0 | 0.92 s |
| seed0 eval greedy | `… --mode eval --mode-kind greedy --seed 0 --episodes 300 --tag prod-s0-eg` | 0 | 497.72 s |
| seed0 eval stochastic | `… --mode eval --mode-kind stochastic --seed 0 --episodes 300 --tag prod-s0-es` | 0 | 333.37 s |
| seed1 R0 collect | (same, `--seed 1`) | 0 | 488.83 s |
| seed1 R0 train | | 0 | 0.49 s |
| seed1 R1 collect | | 0 | 946.78 s |
| seed1 R1 train | | 0 | 0.90 s |
| seed1 R2 collect | | 0 | 603.79 s |
| seed1 R2 train | | 0 | 1.19 s |
| seed1 eval greedy | | 0 | 332.68 s |
| seed1 eval stochastic | | 0 | 196.38 s |
| seed2 R0 collect | | 0 | 337.58 s |
| seed2 R0 train | | 0 | 0.41 s |
| seed2 R1 collect | | 0 | 596.09 s |
| seed2 R1 train | | 0 | 0.65 s |
| seed2 R2 collect | | 0 | 755.01 s |
| seed2 R2 train | | 0 | 0.92 s |
| seed2 eval greedy | | 0 | 356.28 s |
| seed2 eval stochastic | | 0 | 235.79 s |
| audio audit | `v450_cf_label.py --mode audit` | 0 | < 1 s |

**24/24 production steps rc = 0** (logged in `.tmp_v450_cf/logs/seed{0,1,2}_exit_codes.txt`).
The three seeds ran as three independent pipelines
(`.tmp_v450_cf/scripts/run_seed.sh <seed> 0 2`, one background job each), each with its own
round-0 RNG (`random.Random(seed)`), its own `torch.manual_seed(seed)` initialisation and its
own checkpoints — nothing is shared between seeds.
Wall clock: seed0 18:43:04 → 19:17:16, seed1 → 19:26:09, seed2 → 19:21:21 (34–43 min each,
running concurrently). Engine time summed over all steps ≈ 115 min.

---

## 2. Gates

### 2.1 D3 fidelity (`v432_fork_arm.py --mode fidelity`, rc = 0)

`.tmp_v450_cf/d3/fidelity.json` (sha256 `cce30b4ebd22b4e3680b83a78e11d9e30cfda38d18fc24e0bc70eba510c2f236`):

| assertion | passed |
| --- | --- |
| 1 `HELLO` role = shadow | true |
| 2 `DEBUG` threads = 1 before and after PARK | true |
| 3 prefix walk: 2,165 recorded checkpoints, 0 mismatches, final frame 8,663 | true |
| 4 R24's 18 constant candidates, `first_death_offset` 18/18 | true |
| 5 `PARK` → `OK park=1 … frame=8663` | true |

`all_pass = true`. The parent also re-stepped one frame after PARK and reproduced the
recorded hash at frame 8,664 (`post_park_parent.match = true`).

### 2.2 Labeller selfcheck (prereg §2.1, S-label)

`labeller_selfcheck.json` — window 12, PARK at frame 8,663, the labeller's own
`label_child` path at **H = 600**:

| cand | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
| --- | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R24 | 195 | 124 | 58 | 306 | 286 | 201 | 315 | 310 | 176 | 256 | 118 | 60 | 361 | 286 | 269 | 520 | 391 | 304 |
| this labeller | 195 | 124 | 58 | 306 | 286 | 201 | 315 | 310 | 176 | 256 | 118 | 60 | 361 | 286 | 269 | 520 | 391 | 304 |
| match | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |

**18/18, `all_pass = true`, rc = 0.** 4,554 child frames in 1.520 s (0.334 ms/frame).
All 18 children started at frame 8,663 and their decoded `STATE` equalled the parked
parent's state byte for byte (`baseline_state_equal_parent` true for 18/18).
sha256 `b75ee3bafba0d1ffc102923590879bf6c0994783a1a1a2a6217cdc41b56b5a31`.

---

## 3. Labelling (prereg §2.2)

### 3.1 Horizon: H = 120 was kept (the H = 60 fallback was **not** used)

The brief allowed H = 60 only if the measured cost of the 18 candidates at one state
exceeded **1.2 s**. Measured:

| measurement | value |
| --- | --- |
| selfcheck (H = 600), 4,554 frames | 1.520 s → **0.334 ms/frame** |
| smoke state (H = 120, 12 states over 4 windows) | **0.677 s / state** |
| production, per-run mean state cost (9 runs) | **0.727 – 1.012 s** |
| production, single worst state anywhere | 1.449 s |
| production, per-state median across 5,166 states | 0.989 / 1.097 / 1.080 s (R0/R1/R2) |

Intrinsic cost at H = 120 is 18 × 120 × 0.334 ms ≈ 0.72 s, i.e. **below the 1.2 s
threshold**; the occasional > 1.2 s states are CPU contention (see §8.2), and every
per-run mean stayed below the threshold. So **H = 120 (20 decisions) for every label**,
and the selfcheck's H = 600 is a separate call, exactly as prereg §2.1/§2.2 require.

### 3.2 States and labels

| round | behavior | states | candidate labels | safe rate | states all-unsafe | states all-safe |
| --- | --- | --- | --- | --- | --- | --- |
| R0 | uniform random | 1,202 | 21,636 | 0.4701 | 325 (27.0 %) | 4 |
| R1 | R0 policy, argmax | 2,077 | 37,386 | 0.5591 | 332 (16.0 %) | 29 |
| R2 | R1 policy, argmax | 1,887 | 33,966 | 0.5793 | 307 (16.3 %) | 24 |
| total | | **5,166** | **92,988** | | | |

`safe`-count histogram over the 18 candidates per state (index = number of safe candidates):

```
R0  [325, 1, 2, 4, 8, 15, 17, 41, 53, 70, 76, 100, 145, 123, 74, 51, 48, 45, 4]
R1  [332, 3, 13, 32, 52, 75, 95, 73, 51, 78, 56, 89, 133, 217, 190, 214, 209, 136, 29]
R2  [307, 8, 8, 13, 28, 34, 68, 51, 63, 53, 79, 108, 125, 161, 213, 233, 180, 131, 24]
```

`alive_frames` over all labels: R0 mean 84.34 / median 106; R1 mean 96.03 / median 120;
R2 mean 97.04 / median 120 (H = 120 is the ceiling). Labelled frames span 8,663 – 9,261
(one full 300-decision segment). Full per-seed / per-window counts:
[`labels_stats.json`](labels_stats.json).

### 3.3 One trajectory per (seed, round, train window)

| run | states | survived /4 | all-unsafe | mean cost/state | wall | decisions per window (13/14/15/16) |
| --- | --- | --- | --- | --- | --- | --- |
| seed0 R0 | 262 | 0/4 | 108 | 0.727 s | 204.6 s | 76 / 61 / 56 / 69 |
| seed0 R1 | 545 | 0/4 | 111 | 0.910 s | 511.3 s | 138 / 145 / 141 / 121 |
| seed0 R2 | 495 | 0/4 | 110 | 0.953 s | 487.0 s | 62 / 196 / 114 / 123 |
| seed1 R0 | 545 | **1/4** | 109 | 0.868 s | 488.8 s | 117 / 39 / 89 / **300 ✔** |
| seed1 R1 | 918 | 0/4 | 109 | 1.012 s | 946.8 s | 201 / 177 / 247 / 293 |
| seed1 R2 | 629 | **1/4** | 82 | 0.935 s | 603.8 s | 46 / 154 / 129 / **300 ✔** |
| seed2 R0 | 395 | 0/4 | 108 | 0.816 s | 337.6 s | 102 / 101 / 92 / 100 |
| seed2 R1 | 614 | 0/4 | 112 | 0.945 s | 596.1 s | 163 / 147 / 127 / 177 |
| seed2 R2 | 763 | 0/4 | 115 | 0.967 s | 755.0 s | 201 / 243 / 150 / 169 |

`survived` here means "walked all 300 decisions" (`return_decisions == 300`). Raw
per-window records: [`collect_outcomes.json`](collect_outcomes.json).

### 3.4 Child lifecycle (32-slot cap)

Every state spawns the 18 candidates one at a time and **quits each child before
spawning the next**, so at most **1** child is ever live: `max_concurrent_children = 1`
in every row, `child_slots_used = 18` per state (the template reuses slot 0 — the handle
counter increments, the slot table does not grow). The **32-slot cap was never
approached**; no `ERR spawn-capacity` occurred. Every state's block records
`spawn_ok = 18` and `quit_ok = 18` (`quit_reply == "OK bye"`), and `label_state` **raises**
if either count is below 18, so a leaked child aborts the run instead of poisoning the
next PARK (each `PARK` releases the previous template, which would orphan any un-quit
child).

---

## 4. Training (prereg §2.3)

Per-candidate `BCEWithLogitsLoss` over 18 independent sigmoids; Adam lr = 1e-3,
batch = 256, **200 epochs, no early stopping, dev never read**; one seeded permutation
per epoch (`numpy.default_rng(seed)`); `torch.manual_seed(seed)` before the
`Policy(106, 64)` construction. Train reads the labels of rounds 0..k and refuses a
round whose collect summary is not `status: complete` or whose label file sha256 differs
from the recorded one.

The **observations are re-fed through `build_features`** at train time (the label row
stores the exact bullet/enemy/laser subset the frozen 106-dim vector reads), and every
row's recomputed vector is hashed: **all 5,166 rows reproduced their recorded
`features_sha256`** (any mismatch aborts the train step; none occurred).

| seed | round | states | labels | positive rate | loss epoch 1 → 200 | final BCE | train acc | ckpt sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 262 | 4,716 | 0.3959 | 0.6897 → 0.3265 | 0.3260 | 0.863 | `784a5f7ba2964f53…` |
| 0 | 1 | 807 | 14,526 | 0.4844 | 0.6929 → 0.3205 | 0.3200 | 0.851 | `c0bd324acec21050…` |
| 0 | 2 | 1,302 | 23,436 | 0.5015 | 0.6905 → 0.3565 | 0.3553 | 0.835 | `4abee069d087872e…` |
| 1 | 0 | 545 | 9,810 | 0.5157 | 0.6975 → 0.3943 | 0.3939 | 0.809 | `aef780ca89c98d17…` |
| 1 | 1 | 1,463 | 26,334 | 0.5690 | 0.6930 → 0.4047 | 0.4042 | 0.809 | `9f7a7bc820445229…` |
| 1 | 2 | 2,092 | 37,656 | 0.5845 | 0.6888 → 0.3991 | 0.3985 | 0.809 | `a93746bb5d123165…` |
| 2 | 0 | 395 | 7,110 | 0.4565 | 0.6946 → 0.3529 | 0.3524 | 0.825 | `4f380beb43806045…` |
| 2 | 1 | 1,009 | 18,162 | 0.4986 | 0.6919 → 0.3404 | 0.3402 | 0.829 | `2f37152251b27c75…` |
| 2 | 2 | 1,772 | 31,896 | 0.5326 | 0.6875 → 0.3519 | 0.3514 | 0.832 | `c69960fcbbd888e9…` |

Full 200-epoch loss curves and per-candidate accuracies: `train/seed*_round*.json`,
index in [`train_index.json`](train_index.json). Checkpoints stay in
`.tmp_v450_cf/ckpt/seed{0,1,2}/round{0,1,2}.pt` (34,387 bytes each; full hashes in §7).

**Greedy behaviour on the training windows** (prereg §2.2's DAgger behaviour, argmax):
R1 = 0/4 windows survived per seed (seed0 0/4, seed1 0/4, seed2 0/4); R2 = seed0 0/4,
seed1 **1/4** (w16, 300 decisions), seed2 0/4. So on its own training distribution the
greedy policy survives 1 of the 12 training trajectories (R2) and 0 of 12 in R1.

---

## 5. Evaluation (prereg §3.1), dev windows 11/12/17/18

`round2.pt` of each seed; one parked parent per dev window; `run_episode` verbatim
(2 frames/decision, 300-decision cap, always `QUIT`); **300 episodes per
(seed, window)** for both kinds (greedy run 300× as evidence even though it is
deterministic — `distinct_outcomes = 1` in all 12 cells, so all 300 rows are identical).

### 5.1 P1 — greedy (12 deterministic results)

| seed | w11 | w12 | w17 | w18 | successes |
| --- | --- | --- | --- | --- | --- |
| 0 | 0/300 (mean 102.0) | **300/300** (300.0) | **300/300** (300.0) | 0/300 (32.0) | 600/1,200 |
| 1 | 0/300 (60.0) | 0/300 (279.0) | **300/300** (300.0) | 0/300 (38.0) | 300/1,200 |
| 2 | 0/300 (31.0) | 0/300 (236.0) | 0/300 (59.0) | 0/300 (222.0) | 0/1,200 |
| **by window** | 0/900 | 300/900 | 600/900 | 0/900 | **900/3,600 = 25.0000 %** |

Because greedy is deterministic, the 12 (seed, window) outcomes are:
`(0,11) fail, (0,12) success, (0,17) success, (0,18) fail, (1,11) fail, (1,12) fail,
(1,17) success, (1,18) fail, (2,11) fail, (2,12) fail, (2,17) fail, (2,18) fail` —
**3 of 12 successes**, on **2 of 4 dev windows** (w12, w17) and **2 of 3 seeds**
(seed0, seed1). Counts only; the §3.1 verdict (including the Clopper-Pearson
lower bound of condition (c)) belongs to the analysis pass.

### 5.2 P2 — stochastic (softmax(z / 1.0), 3,600 episodes)

| seed | w11 | w12 | w17 | w18 | successes |
| --- | --- | --- | --- | --- | --- |
| 0 | 8 (mean 63.5) | 101 (196.9) | 106 (169.3) | 5 (45.5) | 220/1,200 |
| 1 | 4 (61.9) | 33 (116.4) | 96 (160.4) | 10 (49.0) | 143/1,200 |
| 2 | 11 (59.8) | 25 (167.5) | 69 (142.5) | 16 (66.6) | 121/1,200 |
| **by window** | 23/900 | 159/900 | 271/900 | 31/900 | **484/3,600 = 13.4444 %** |

Sampler: `torch.multinomial(torch.softmax(logits / 1.0, -1), 1)` with a
`torch.Generator` seeded `seed * 1000 + 7`, sequential over windows/episodes
(recorded in every eval summary). Per-episode rows:
[`eval_greedy.jsonl`](eval_greedy.jsonl), [`eval_stochastic.jsonl`](eval_stochastic.jsonl);
per-cell summaries: [`eval_greedy_summary.json`](eval_greedy_summary.json),
[`eval_stochastic_summary.json`](eval_stochastic_summary.json).

---

## 6. Raw comparison (no test, no inference)

| baseline | raw | pooled rate |
| --- | --- | --- |
| CF greedy (this arm, dev) | 900 / 3,600 | 25.0000 % |
| CF stochastic (this arm, dev) | 484 / 3,600 | 13.4444 % |
| `C-fair` uniform random, v4.3.2 (frozen reference) | 14 / 1,200 | 1.1667 % |
| deployable constant actions, v4.3.2 `constants.json` (frozen reference) | 0 / 144 | 0 % |

The two reference rows are quoted from the preregistration (§1), not re-measured here.
No p-value, interval or robustness verdict is claimed in this file.

---

## 7. Artifacts

Copy of record: `Document/Update/Alpha/v4.5.0/evidence/CF/` — every file's sha256 and the
sha256 of its source under `.tmp_v450_cf/` is in [`manifest.json`](manifest.json).

| file | bytes | sha256 |
| --- | --- | --- |
| `labels_round0.jsonl` | 3,909,380 | `0d8ef33e35ace45a…` |
| `labels_round1.jsonl` | 6,696,115 | `56580bc363ca1d8d…` |
| `labels_round2.jsonl` | 6,084,791 | `857daa116f5697d5…` |
| `labeller_selfcheck.json` | 19,411 | `b75ee3bafba0d1ff…` |
| `fidelity_d3.json` (copy of the D3 gate report) | 26,395 | `cce30b4ebd22b4e3…` |
| `eval_greedy.jsonl` | 2,573,842 | `db5aa75612613d89…` |
| `eval_stochastic.jsonl` | 2,589,631 | `daf41e4f4d8a43b9…` |
| `labels_stats.json` | 7,690 | `4b5a7c797d757168…` |
| `collect_outcomes.json` | 11,333 | `3c685241b94be6db…` |
| `train_index.json` | 6,165 | `ce6f0aa0ba70b755…` |
| `audio_audit.json` | 6,444 | `78df457219a03977…` |
| `train/seed{0,1,2}_round{0,1,2}.json` | ~4.1 KB each | see `manifest.json` |
| `RUN.md` | this file | see `manifest.json` |

The three `labels_round*.jsonl` files are the row-for-row concatenation of the three
per-seed label files (`seed0 → seed1 → seed2`, each row already carries `seed`), so they
are the exact rows `.tmp_v450_cf/labels/seed*/labels_round*.jsonl` contain; the manifest
lists each source file's sha256.

Row schema (one JSON object per line, `schema = v450-cf-label/1`):
`round seed window traj_index state_index decision frame features_sha256 safe[18]
alive_frames[18] behavior behavior_action behavior_mask park_reply
child_replies_digest child_reply_lines children{handles,masks,frames_executed,terminals,
baseline_frames,wall_s,spawn_ok,quit_ok,baseline_frame_ok,baseline_state_equal_parent,
spawn_reply_example,quit_reply_example} child_slots_used max_concurrent_children H obs
state_reply(first decision of each trajectory) label_wall_s`.
`obs` is the compact observation (`state` fields + the 12 nearest live bullets, 4 enemies,
the nearest in-use laser and the three engine counts) that reproduces `build_features`
exactly; `safe`/`alive_frames` are indexed by candidate 0..17.

Checkpoints stay in `.tmp_v450_cf/ckpt/seed{0,1,2}/round{0,1,2}.pt` (34,387 bytes each).
Full sha256:

```
seed0/round0.pt  784a5f7ba2964f53515a22a34a907c74440da06b37be2935b192d4bd2f012347
seed0/round1.pt  c0bd324acec210502ce39d8eb8c5b355745c2b99a7ffbe9c4626ffca87214da9
seed0/round2.pt  4abee069d087872e0a2d726cc975850d760e90a705ddcbee60ea91268e5e61dc
seed1/round0.pt  aef780ca89c98d170bd7adbac1dacd2ba77ae9554d7c4efe9f499ae97370c814
seed1/round1.pt  9f7a7bc820445229848a190f7e7c173018d4a868395b39df79cad623119e4e4d
seed1/round2.pt  a93746bb5d123165e77e0271edfc1efcdb21931e9e2d706e5a22d613c5476ca4
seed2/round0.pt  4f380beb43806045568023b251344e0faf27cab6b7771c06650ef7515296cb70
seed2/round1.pt  2f37152251b27c7582cdc29d74a2919062fd34f5fd7314eea41d4757df3d80c5
seed2/round2.pt  c69960fcbbd888e9b252d3fa685c22a6730f8dd637dcfc9edab45491d218fa01
```

(The ckpts are `.pt` state_dicts, so they are identical in size; only their contents
differ. `round2.pt` is the one evaluated in §5.)

---

## 8. Deviations and notes (all of them)

1. **H = 120 kept, H = 60 not used.** See §3.1. Cost means per run were 0.727–1.012 s
   (< 1.2 s); the intrinsic cost is 0.334 ms/frame × 18 × 120 = 0.72 s. No state's
   label was produced at a different horizon inside a round.
2. **A concurrent external experiment was using the same engine during my runs.**
   From 18:35 to ~19:25 another agent's run (`.tmp_v440_term/work/data/v440-train-seed*`)
   held up to 27 `th08-modern` processes. It is the reason the wall clock varies so much
   (state cost 0.634–0.677 s in the earlier smoke runs, 0.727–1.012 s in production) and
   why some single states exceeded 1.2 s. It cannot change any result: every episode
   is a `fork()` of a parked template, so load affects only timing.
   `pgrep -c th08-modern` was **0** after my last run (that external run had exited by
   then); no process was ever killed by me.
3. **`tools/rl/v432_fork_arm.py` was modified by that other agent at 18:36:51**, while
   my D3/selfcheck had already run: `--learner terminal` (v4.4.0 TERM-001) was added,
   +238 lines, sha256 now `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b`.
   **I did not modify it.** The parts I import — `ForkParent`, `build_private_data_dir`,
   `fields`, `_step_fields`, `child_trace`, `run_episode`, `run_gate` — are unchanged:
   every one of them sits at a uniform **+29 line** offset (the docstring growth), and
   the new code (`terminal_rewards`, `ema_baseline`, `normalise_returns_ema`, the
   `terminal` branch of `learner_config`/`make_arm`) is never selected by my commands
   (`--learner` defaults to `frozen` and this executor never passes `--learner`).
   D3 + selfcheck therefore used the pre-change copy and the 24 production steps the
   post-change copy; both copies execute the same code on the paths used here.
4. **`--limit-states`** exists only as a smoke-test guard and refuses to run without an
   explicit `--labels-out`. It was used once (12 states, `.tmp_v450_cf/smoke/` and
   `.tmp_v450_cf/diag/`) to validate the whole pipeline end to end before committing to
   the production runs; **no production row came from it**.
5. **`decisions_executed` in `collect_outcomes.json` counts the decision during which the
   death happened**, because that decision's state was alive when it was labelled (so it
   equals the number of labelled states for that window). v432's `run_episode` instead
   counts only *surviving* decisions (`return_decisions`); the two conventions differ by
   one on a dying trajectory and are not mixed inside one file.
6. **Behaviour-action RNG scope.** Round 0 uses one `random.Random(seed)` for the whole
   run, consumed window by window (window 13 first). With one trajectory per window the
   draw sequence is fully determined by the seed; it is *not* re-seeded per window.
7. **Eval rows are the frozen `run_episode` records** with `seed`, `mode_kind`, `split`
   and `ckpt_sha256` added; `terminal_reply` was dropped to keep the files readable.
   No episode was invalid (`invalid = false` in all 7,200 rows).
8. **Audio (AGENTS.md §9.3).** Every engine start used a freshly generated muted
   `th08.cfg` (`tools/rl/v400_make_cfg.py --out` then `--inspect`, refused if not muted),
   `SDL_AUDIODRIVER=dummy` and no `DISPLAY`/`WAYLAND_DISPLAY` (recorded as `launch_env`
   in every summary). The final audit of **this run's own** private data dirs:
   `audio_audit.json` — 66 `th08.cfg` found, 66 decoded, **66 muted, 0 audible**.
   The shared audit script was **not** run because it writes a fixed path
   (`Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json`); `--mode audit`
   decodes the same four fields into my own JSON instead.
9. **No `git add`/`git commit`**, no deletion, move or overwrite of any listed asset.
   Written paths: `tools/rl/v450_cf_label.py` (new),
   `Document/Update/Alpha/v4.5.0/evidence/CF/**` (new),
   `.tmp_v450_cf/**` (new). Nothing under `touhou_rl/**`, `tools/rl/v43*.py`,
   `Document/Update/Alpha/v4.3.1|v4.3.2|v4.3.3/**` was touched.
10. `analysis.json`, `ANALYSIS.md`, `README_INDEX.md`, `SUMMARY_FOR_DECISION.md` from
    prereg §4 are **not** in this directory: they belong to the independent analysis pass.

---

## 9. Anomalies worth knowing before the analysis

1. **Many states have no safe candidate at H = 120**: 27.0 % of R0's states and ~16 % of
   R1/R2's states have `safe == 0` for all 18 candidates. Those rows carry no positive
   label (the BCE target is all zeros), so they teach "everything fails here" rather than
   a preference. Conversely only 4 / 29 / 24 states have all 18 safe.
2. **The label signal is extremely window-dependent.** seed0's greedy policy survives 300
   decisions on w12 and w17 and dies after 102 decisions on w11 (mean return 102.0 over
   300 identical episodes) — a 3× spread between windows inside one policy.
3. **seed2's greedy is 0/1,200 but two windows end near the cap** (w12 mean 236.0,
   w18 mean 222.0): it fails late rather than early, which no success/failure count shows.
4. **seed1's round-0 random trajectory survived all 300 decisions on w16** (the only
   random survival in 12 random trajectories), so w16 is not uniformly hard and the
   "random ~111 decisions" pool mean hides a 39–300 range.
5. **Round 2 was not uniformly better than round 1**: seed0's R2 trajectory on w13 lasted
   62 decisions vs 138 in R1, and seed1's R2 w13 lasted 46 vs 201 in R1 — more data did
   not monotonically improve the greedy behaviour.
6. **Greedy is bit-for-bit deterministic** across all 300 repetitions in all 12 cells
   (`distinct_outcomes = 1`), so the 3,600 greedy rows are 12 distinct outcomes repeated
   300×. They are evidence of determinism, not 3,600 independent samples (prereg §6).
