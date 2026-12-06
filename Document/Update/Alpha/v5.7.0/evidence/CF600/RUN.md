# v5.7.0 CF600-001 — execution record (counterfactual labels out to 600 decisions, evaluated at the 600-decision budget)

Preregistration: [`PREREGISTRATION_CF600_001.md`](../../PREREGISTRATION_CF600_001.md) (FROZEN 2026-11-21).
This file is the executor's record: **raw data, gates, counts, paths, hashes**.
**No statistics were run here.** P1's one-sided Fisher test and the Clopper-Pearson
bound belong to the independent analysis pass; `analysis.json` / `ANALYSIS.md` are
**not** part of this executor's record — they are written by that separate pass (it
published an `analysis.json` into this directory while this record was being
published; that file is not mine and is not listed in `manifest.json`).

Executor: `tools/rl/v570_cf600.py` (new, sha256
`5cf60d8ec394e00861718db6a93b4b19b8d6dd102facc0a8b1fdfd4cf775aa49`, 80,099 B).
Everything else is imported and **pinned** (a hash mismatch refuses to run, and none
occurred): `tools/rl/v450_cf_label.py` (`978c7cca…`: `label_child`/`label_state`,
`compact_observation`/`features_of`, `load_policy`/`policy_action`, `start_parent`,
`mode_eval`), `tools/rl/v432_fork_arm.py` (`c018758b…`: `ForkParent`, warm `RESET`,
`walk_prefix` with its 2,165 recorded hashes, `build_private_data_dir`),
`tools/rl/v431_arm_a.py` (`96923930…`: `build_features`, `Policy`),
`tools/rl/v431_dense_driver.py` (`1079d93a…`: `build_masks`),
`touhou_rl/v420/counterfactual._terminal_of` (the death rule of `R24`/`C4`).
Neither imported file was modified.

---

## 0. Bottom line (raw counts only)

| endpoint (600-decision cap, dev 11/12/17/18, 300 episodes/cell) | v5.2.0 `S` (H=120, coverage 0–300) | **v5.7.0 CF600** (base H=120 + new H=240, coverage 0–449) |
| --- | ---: | ---: |
| **stochastic reaches 300** | 504 / 3,600 = **14.0000 %** | **257 / 3,600 = 7.1389 %** |
| stochastic reaches 600 | 5 / 3,600 | **14 / 3,600** |
| **stochastic pooled mean (decisions)** | **127.8628** | **140.3094** |
| stochastic pooled median | 55.0 | 88.0 |
| stochastic max | 600 | 600 |
| stochastic distinct return values | 437 | 362 |
| greedy reaches 300 (descriptive) | 900 / 3,600 = 25.0000 % | **0 / 3,600 = 0.0000 %** |
| greedy pooled mean (descriptive) | 179.5 | 177.0 |

Frozen endpoints (prereg §2), raw reading only:

| # | endpoint | threshold | measured | holds? |
| --- | --- | --- | --- | --- |
| **P1 (主)** | stochastic reaches 300 (n = 3,600) | **> 14.0000 %** | **7.1389 %** (257) | **no** |
| **P2** | stochastic reaches 600 | **≥ 5** | **14** | **yes** |
| **P3** | stochastic pooled mean | **≥ 127.8628** | **140.3094** | **yes** |
| P4 | median / max / per-seed / per-window | — | reported in §5 | descriptive |

Per prereg §2.1 this is **S-mixed** (P1 not met, P3 met; P2 additionally met). No
test was run; the verdict is the arithmetic comparison the prereg fixed.

Gates: D3 fidelity **5/5 PASS**; labeller selfcheck **18/18** (R24, H = 600);
audio **71/71 `th08.cfg` muted, 0 audible**; this run's own engine processes at the
end: **0**.

Stop conditions (prereg §2.1): **S-fork** passed (D3), **S-label** passed (selfcheck
18/18 and 2,400 new states ≥ 800). **S-fail / S-ok / S-mixed** is an analysis-pass
decision; the raw counts are in §5 and the arithmetic reading is the table above.

---

## 1. Steps, exit codes, wall clock

All engine work ran under WSL, repo at `/mnt/d/WorkShop/Touhou_RL`, engine
`/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern` (sha256
`691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`),
venv `/root/v400-venv/bin/python` (Python 3.10.12, torch 2.14.1, numpy 2.2.6).

Harness: `.tmp_v570_cf600/exec.sh` (sha256 `07bb0f61…`); every call is recorded with
label / exit code / wall / start / finish / argv in
[`commands.tsv`](commands.tsv) (13,748 B, sha256 `4d003a38…`).

| step | command (abridged) | rc | wall |
| --- | --- | --- | ---: |
| preflight | `py/preflight.py` (hashes + v5.2.0 `S` recount) | 0 | 2.6 s |
| D3 fidelity gate | `v432_fork_arm.py --mode fidelity --seeds 12 --learner frozen` | 0 | 6.2 s |
| labeller selfcheck | `v570_cf600.py --mode selfcheck` (H = 600) | 0 | 5.7 s |
| collect smoke (1 state/cell) | `--mode collect --seed 0 --windows 13 --limit-states 1` | 0 | 91.6 s |
| collect seed 2 | `--mode collect --seed 2 --windows 13,14,15,16 --states-per-cell 200` | 0 | 1,337.8 s |
| collect seed 1 | (same, `--seed 1`) | 0 | 1,417.6 s |
| collect seed 0 | (same, `--seed 0`) | 0 | 1,485.8 s |
| train seed 0/1/2 | `--mode train --pools mixed` | 0/0/0 | 6.8 / 6.6 / 6.8 s |
| train control base | `--mode train --pools base` | 0 | 4.7 s |
| train control new | `--mode train --pools new` | 0 | 3.4 s |
| eval stochastic s0/s1/s2 | `--mode eval --mode-kind stochastic --episodes 300 --decisions 600` | 0/0/0 | 419.0 / 374.5 / 419.5 s |
| eval greedy s0/s1/s2 | (same, `--mode-kind greedy`) | 0/0/0 | 497.4 / 427.8 / 458.8 s |
| control eval (descriptive) | `--mode eval` on `control_{base,new}.pt`, both kinds | 0×4 | 233.7–444.0 s |
| merge | `--mode merge` (pool per-seed files, label statistics) | 0 | 1.3 s |
| diagnostics | `--mode diagnostics` | 0 | 0.3 s |
| audio audit | `--mode audit` (own data dirs only) | 0 | 1.2 s |
| publish | `--mode publish` | 0 | — |

Wall clock of the whole round: **≈ 1 h 40 min (22:57 → 00:37 +08:00)** — collection
≈ 25 min wall with the three seeds concurrent, evaluation ≈ 8 min wall for the six
concurrent runs, control evaluation ≈ 8 min wall. That is **inside the 2.5 h
allowance**, so the pre-authorised fallback (**300 → 200 episodes per cell**, P1's
n → 2,400) was **not used**: every cell has 300 episodes and P1's n is **3,600**.

Four rows in `commands.tsv` are `rc = 2` and are **not** result failures: the first
`train` invocation ran before `merge`, so `labels_extension.jsonl` did not exist yet
(see §8.6). Every other row is rc = 0.

---

## 2. Gates

### 2.1 D3 fidelity (`v432_fork_arm.py --mode fidelity --seeds 12`, rc = 0)

`.tmp_v570_cf600/fidelity_d3.json` (sha256 `56d2762e…`), `all_pass = true`:

| assertion | passed |
| --- | --- |
| 1 `HELLO` role = shadow | true |
| 2 `DEBUG` threads = 1 before and after PARK | true |
| 3 prefix walk: 2,165 recorded checkpoints, 0 mismatches, final frame 8,663 | true |
| 4 R24's 18 constant candidates, `first_death_offset` 18/18 | true |
| 5 `PARK` → `OK park=1 … frame=8663` | true |

### 2.2 Labeller selfcheck (prereg §2.1 / S-label, H = 600)

`.tmp_v570_cf600/labeller_selfcheck.json` (sha256 `6ffefe05…`), window 12, PARK at
frame 8,663, the labeller's own `label_child` path at **H = 600**:

| cand | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
| --- | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R24 | 195 | 124 | 58 | 306 | 286 | 201 | 315 | 310 | 176 | 256 | 118 | 60 | 361 | 286 | 269 | 520 | 391 | 304 |
| this labeller | 195 | 124 | 58 | 306 | 286 | 201 | 315 | 310 | 176 | 256 | 118 | 60 | 361 | 286 | 269 | 520 | 391 | 304 |
| match | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |

**18/18, `all_pass = true`, rc = 0.** 4,554 child frames in 2.175 s. All 18 children
started at frame 8,663 and their decoded `STATE` equalled the parked parent's state
byte for byte (`baseline_state_equal_parent` = 18/18).

---

## 3. Labelling (prereg §1)

### 3.1 What was actually collected (the episode loop, and its consequence)

Behaviour: **`S` itself** — the three v4.5.0 checkpoints
`.tmp_v450_cf/ckpt/seed{0,1,2}/round2.pt` (sha256 verified against v4.5.0 RUN.md §7
before use), **stochastic** `softmax(z / T)`, T = 1.0, `torch.multinomial` with a
`torch.Generator` seeded `seed * 1000 + 7` and consumed sequentially over windows
and episodes (the v4.5.0/v5.2.0 evaluation sampler rule).

`S` crosses decision 300 on only ~14 % of its stochastic episodes, so **one rollout
per (window, seed) would usually contribute no label at all**. Each cell therefore
rolled fresh episodes (each one a warm `RESET` + the 2,165-checkpoint prefix walk
inside the same parent, `rlharness.cpp` T7.1 — verified by the smoke/probe in §8.2)
until its cap was met:

* from frame 8,663, up to **600 decisions**, 2 frames per decision (the v5.2.0 budget);
* every decision **≥ 250** was labelled with **18 candidates at H = 240**;
* a state was **kept only if its episode completed ≥ 300 decisions** ("曾越过 300 决策");
  labels of episodes that died before 300 were computed and **discarded** (52 states);
* cap **200 states per (window, seed)**; 4 training windows (13/14/15/16); 3 behaviour seeds.

**Two consequences that must be read before the analysis** (also §8.1, §8.5):

1. **The 200-state cap binds before 600 decisions.** Every cell that hit the cap
   covers decisions **250–449** (200 consecutive decisions), not 250–599. The new
   supervision therefore extends the labelled range from **0–300 to 0–449**; decisions
   450–599 carry **no label**. The rollouts themselves did reach 454–552 decisions
   (§3.2 "max decisions"), so the states exist — the label budget, not the engine,
   is the limit.
2. When a cell's cap was already met, further decisions of that episode were not
   labelled **only if the episode had provably crossed 300**; 1,187 such labels were
   skipped and counted (`skipped_after_cap`).

### 3.2 States and labels

| seed | window | states | episodes rolled | episodes that crossed 300 | crossing rate | discarded labels | stop reason | max decisions reached |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0 | 13 | 200 | 2 | 1 | 50.00 % | 0 | states_cap | 552 |
| 0 | 14 | 200 | 10 | 1 | 10.00 % | 40 | states_cap | 497 |
| 0 | 15 | 200 | 4 | 2 | 50.00 % | 11 | states_cap | 463 |
| 0 | 16 | 200 | 8 | 1 | 12.50 % | 0 | states_cap | 495 |
| 1 | 13 | 200 | 1 | 1 | 100.00 % | 0 | states_cap | 454 |
| 1 | 14 | 200 | 2 | 1 | 50.00 % | 0 | states_cap | 506 |
| 1 | 15 | 200 | 2 | 1 | 50.00 % | 0 | states_cap | 462 |
| 1 | 16 | 200 | 1 | 1 | 100.00 % | 0 | states_cap | 500 |
| 2 | 13 | 200 | 10 | 2 | 20.00 % | 0 | states_cap | 465 |
| 2 | 14 | 200 | 6 | 3 | 50.00 % | 1 | states_cap | 548 |
| 2 | 15 | 200 | 2 | 2 | 100.00 % | 0 | states_cap | 493 |
| 2 | 16 | 200 | 25 | 2 | 8.00 % | 0 | states_cap | 531 |
| **total** | | **2,400** | **73** | **18** | 24.66 % | **52** | 12× `states_cap` | |

Per seed: seed0 800 states / 24 episodes / 5 crossings / 1,484.1 s; seed1 800 / 6 / 4
/ 1,416.0 s; seed2 800 / 43 / 9 / 1,336.2 s. Full per-episode records (decisions,
death decision, terminal, frames, prefix checks, wall):
[`collect_outcomes.json`](collect_outcomes.json) (sha256 `8cf7bc1a…`).

Labels — [`labels_stats.json`](labels_stats.json) (sha256 `59ef2cff…`):

| property | value |
| --- | --- |
| states / candidate labels | **2,400 / 43,200** |
| horizon | **H = 240** for every row |
| decisions covered | **250–449** (per cell 250–328 … 250–449, see below) |
| frames covered | **9,163 – 9,561** (`8,663 + 2 × decision`) |
| every state's episode crossed 300 | **true** (minimum `decisions_completed` = 308) |
| `safe` candidates | 16,724 / 43,200 = **0.38713** |
| `alive_frames` | mean **168.4475**, median **190**, min 0, max 240 |
| states with all 18 candidates safe | **0** |
| states with no safe candidate | **207** (8.6 %) |
| safe-count histogram (index = # safe) | `[207, 21, 79, 135, 184, 171, 233, 272, 235, 199, 211, 183, 131, 87, 32, 18, 2, 0, 0]` |

Per cell (source distribution: decisions, frames, safe rate, cost):

| seed | window | states | episodes used | decisions | frames | safe rate | mean cost/state | all-unsafe states |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| 0 | 13 | 200 | 1 | 250–449 | 9,163–9,561 | 0.4125 | 1.8919 s | 0 |
| 0 | 14 | 200 | 1 | 250–449 | 9,163–9,561 | 0.4208 | 1.9381 s | 0 |
| 0 | 15 | 200 | 2 | 250–400 | 9,163–9,463 | 0.3767 | 1.3769 s | 30 |
| 0 | 16 | 200 | 1 | 250–449 | 9,163–9,561 | 0.5131 | 1.6130 s | 0 |
| 1 | 13 | 200 | 1 | 250–449 | 9,163–9,561 | 0.4203 | 1.8427 s | 22 |
| 1 | 14 | 200 | 1 | 250–449 | 9,163–9,561 | 0.4336 | 1.9620 s | 0 |
| 1 | 15 | 200 | 1 | 250–449 | 9,163–9,561 | 0.3631 | 1.4739 s | 14 |
| 1 | 16 | 200 | 1 | 250–449 | 9,163–9,561 | 0.4372 | 1.6224 s | 0 |
| 2 | 13 | 200 | 2 | 250–390 | 9,163–9,443 | 0.3019 | 1.6331 s | 28 |
| 2 | 14 | 200 | 3 | 250–328 | 9,163–9,319 | 0.2347 | 1.4597 s | 57 |
| 2 | 15 | 200 | 2 | 250–360 | 9,163–9,383 | 0.3453 | 1.5061 s | 28 |
| 2 | 16 | 200 | 2 | 250–388 | 9,163–9,439 | 0.3864 | 1.3949 s | 28 |

| window | states | safe rate | mean cost/state | | seed | states | safe rate |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| 13 | 600 | 0.3782 | 1.7892 s | | 0 | 800 | 0.4308 |
| 14 | 600 | 0.3631 | 1.7866 s | | 1 | 800 | 0.4135 |
| 15 | 600 | 0.3617 | 1.4523 s | | 2 | 800 | 0.3171 |
| 16 | 600 | 0.4456 | 1.5434 s | | | | |

**Cost per state** (18 children × 240 frames, measured, not estimated):
mean **1.6429 s**, median **1.7507 s**, min 0.0575 s, max 2.9212 s
(**0.380 ms/frame**; v4.5.0's H = 120 self-measurement was 0.334 ms/frame).
Total labelling wall ≈ 3,943 s inside 4,236 s of collection wall.

### 3.3 Child lifecycle

Every labelled state spawned its 18 candidates **one at a time** and quit each child
before spawning the next (`max_concurrent_children = 1`, `child_slots_used = 18`), so
the 32-slot cap was never approached; every row records `spawn_ok = 18`,
`quit_ok = 18`, `baseline_frame_ok = 18`, `baseline_state_equal_parent = 18`.
`label_state` raises if either count is short, and the run records one
`child_replies_digest` per state.

---

## 4. Training (prereg §1)

### 4.1 Two pools, two horizons, 1:1 per epoch

* **base** — the v4.5.0 labels, read-only, **H = 120**, 5,166 states
  (`labels_round{0,1,2}.jsonl`, sha256 `0d8ef33e…` / `56580bc3…` / `857daa11…`,
  verified against the v4.5.0 manifest before every training run);
* **new** — this round's labels, **H = 240**, 2,400 states
  (`labels_extension.jsonl`, sha256 `216bc977…`).

`safe` therefore means "alive for 120 frames" in one pool and "alive for 240 frames"
in the other. The prereg fixes the mixture at **1:1 sampling**; as executed, **each
epoch draws `K = max(n_base, n_new) = 5,166` rows from each pool** (the smaller pool
with replacement, the larger as one seeded permutation prefix), concatenates them and
shuffles → **10,332 rows / 41 batches per epoch**, 8,200 optimizer steps in 200
epochs. Model, optimizer and schedule are unchanged from v4.5.0: `Policy(106, 64, 18)`,
per-candidate `BCEWithLogitsLoss`, Adam lr 1e-3, batch 256, **200 epochs, no early
stopping, dev never read**, `torch.manual_seed(seed)` before construction,
`numpy.default_rng(seed)` for the per-epoch permutations.

Observations are re-fed through `build_features` at train time: **all 7,566 rows
reproduced their recorded `features_sha256`** (5,166 base + 2,400 new; a mismatch
aborts the run; none occurred).

### 4.2 Results

| arm | seed | pools | states | base/new | loss ep1 → ep200 | final BCE | train acc | ckpt sha256 |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | --- |
| main | 0 | mixed 1:1 | 7,566 | 5,166 / 2,400 | 0.6637 → 0.3894 | 0.3779 | 0.8203 | `feb072a43df3984e…` |
| main | 1 | mixed 1:1 | 7,566 | 5,166 / 2,400 | 0.6649 → 0.3908 | 0.3790 | 0.8176 | `4fd00dbda1f8174f…` |
| main | 2 | mixed 1:1 | 7,566 | 5,166 / 2,400 | 0.6650 → 0.3953 | 0.3816 | 0.8171 | `0d2d447a5e703078…` |
| control | 0 | base only | 5,166 | 5,166 / 0 | 0.6756 → 0.3871 | 0.3874 | 0.8169 | `becc496c3bf00bc6…` |
| control | 0 | new only | 2,400 | 0 / 2,400 | 0.6804 → 0.4497 | 0.4493 | 0.7837 | `e1794f5cac616576…` |

Per-pool metrics of the mixed models (same weights scored on each pool separately):

| seed | base BCE / acc / positive rate | new BCE / acc / positive rate |
| --- | --- | --- |
| 0 | 0.3592 / 0.8301 / 0.5458 | 0.4182 / 0.7992 / 0.3871 |
| 1 | 0.3605 / 0.8276 / 0.5458 | 0.4190 / 0.7962 / 0.3871 |
| 2 | 0.3625 / 0.8272 / 0.5458 | 0.4227 / 0.7955 / 0.3871 |

(The mixed positive rate is 0.49547 = (5,166 × 0.5458 + 2,400 × 0.3871) / 7,566.)
Full 200-epoch curves: `train_seed{0,1,2}.json`, `train_control_{base,new}.json`.

### 4.3 The two internal controls (prereg §1: not in P1–P4)

The prereg asks for them so that "coverage expanded" can be told apart from "the
horizon changed". They are **1 seed each and train-only in the checklist**; the
numbers below are their **training** metrics. Because the main arm's endpoint moved a
lot, both controls were **additionally evaluated descriptively** under the identical
protocol (§8.4) — clearly marked, never part of P1–P4, in
[`control_eval.json`](control_eval.json) (sha256 `8b91f9bc…`) and
[`controls.json`](controls.json).

| arm | states | loss ep1 → ep200 | final BCE | train acc |
| --- | ---: | --- | ---: | ---: |
| base only (H = 120, 5,166) | 5,166 | 0.6756 → 0.3871 | 0.3874 | 0.8169 |
| new only (H = 240, 2,400) | 2,400 | 0.6804 → 0.4497 | 0.4493 | 0.7837 |
| mixed 1:1 | 7,566 | 0.6637 → 0.3894 | 0.3779 | 0.8203 |

---

## 5. Evaluation (prereg §2), dev windows 11/12/17/18, 600-decision cap

**Protocol identical to v5.2.0's `S` by construction**: `v570_cf600.py --mode eval`
delegates verbatim to `v450_cf_label.mode_eval` (`start_parent` + `run_episode` +
`policy_action`, 2 frames/decision, always `QUIT`, 300 episodes per (seed, window),
`--decisions 600`), with the new checkpoints fed in via `--ckpt`. Every delegated run
is recorded (`eval/delegate_stochastic_seed*.json`) with the checks
`rc_zero`, `status_complete`, `decisions_cap_600`, `windows = [11,12,17,18]`,
`ckpt_sha256_matches` — **all_pass = true in all 6 runs**; `invalid = false` in all
7,200 rows.

### 5.1 P1 / P2 / P3 — stochastic (softmax(z / 1.0), 3,600 episodes)

| seed | n | mean | median | max | ≥ 300 | ≥ 300 rate | ≥ 600 | distinct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,200 | 145.8492 | 160.0 | 600 | 70 | 5.8333 % | 3 | 236 |
| 1 | 1,200 | 128.2733 | 66.0 | 600 | 91 | 7.5833 % | 8 | 255 |
| 2 | 1,200 | 146.8058 | 106.0 | 600 | 96 | 8.0000 % | 3 | 256 |
| **pooled** | **3,600** | **140.3094** | **88.0** | **600** | **257** | **7.1389 %** | **14** | **362** |

Per (seed, window) cell:

| cell | n | mean | median | max | ≥ 300 | ≥ 300 rate | ≥ 600 | distinct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s0 w11 | 300 | 173.9433 | 174.0 | 377 | 3 | 1.0000 % | 0 | 81 |
| s0 w12 | 300 | 176.6833 | 170.5 | 546 | 5 | 1.6667 % | 0 | 97 |
| s0 w17 | 300 | 154.1200 | 68.0 | 600 | 56 | 18.6667 % | 2 | 113 |
| s0 w18 | 300 | 78.6500 | 42.0 | 600 | 6 | 2.0000 % | 1 | 82 |
| s1 w11 | 300 | 123.0200 | 61.0 | 551 | 5 | 1.6667 % | 0 | 91 |
| s1 w12 | 300 | 152.6800 | 164.0 | 509 | 7 | 2.3333 % | 0 | 105 |
| s1 w17 | 300 | 180.2633 | 102.0 | 600 | 72 | 24.0000 % | 7 | 125 |
| s1 w18 | 300 | 57.1300 | 37.0 | 600 | 7 | 2.3333 % | 1 | 66 |
| s2 w11 | 300 | 172.5467 | 220.0 | 442 | 4 | 1.3333 % | 0 | 87 |
| s2 w12 | 300 | 164.2433 | 191.0 | 346 | 3 | 1.0000 % | 0 | 98 |
| s2 w17 | 300 | 182.6200 | 79.5 | 600 | 78 | 26.0000 % | 3 | 133 |
| s2 w18 | 300 | 67.8133 | 40.0 | 471 | 11 | 3.6667 % | 0 | 71 |

### 5.2 Greedy (descriptive; deterministic)

`distinct_outcomes = 1` in all 12 cells (4 distinct values per seed because the four
windows differ), i.e. the 3,600 greedy rows are **12 distinct outcomes repeated 300×**
— evidence of determinism, not 3,600 independent samples (prereg §5).

| cell | return (decisions) | | cell | return (decisions) |
| --- | ---: | --- | --- | ---: |
| s0 w11 | 226 | | s1 w11 | 227 |
| s0 w12 | 157 | | s1 w12 | 191 |
| s0 w17 | 176 | | s1 w17 | 180 |
| s0 w18 | 227 | | s1 w18 | 38 |
| s2 w11 | 233 | | s2 w17 | 44 |
| s2 w12 | 199 | | s2 w18 | 226 |

Pooled: mean **177.0**, median 195.0, min 38, max 233, **≥ 300: 0 / 3,600**,
≥ 600: 0, 10 distinct values.

### 5.3 Side by side with v5.2.0's `S` (recounted from its rows, no test)

The v5.2.0 rows were **recounted** in `.tmp_v570_cf600/preflight.json` and
`diagnostics.json` (not quoted): `S` stochastic 3,600 rows, mean **127.8628**,
median 55.0, ≥ 300 **504 (14.0000 %)**, ≥ 600 **5**, distinct 437; `S` greedy
900/3,600 = 25.0000 %, mean 179.5. These reproduce the prereg's frozen values
(§0/§2) exactly.

---

## 6. Raw comparison (no test, no inference)

| arm | dev, 600-decision cap | raw |
| --- | --- | --- |
| CF600 stochastic (this arm) | ≥ 300 | 257 / 3,600 = 7.1389 % |
| CF600 stochastic (this arm) | ≥ 600 | 14 / 3,600 |
| CF600 stochastic (this arm) | pooled mean | 140.3094 |
| `S` stochastic (v5.2.0, frozen reference) | ≥ 300 | 504 / 3,600 = 14.0000 % |
| `S` stochastic (v5.2.0, frozen reference) | ≥ 600 | 5 / 3,600 |
| `S` stochastic (v5.2.0, frozen reference) | pooled mean | 127.8628 |
| CF600 greedy (descriptive) | ≥ 300 | 0 / 3,600 = 0.0000 % |
| `S` greedy (v5.2.0, descriptive) | ≥ 300 | 900 / 3,600 = 25.0000 % |
| control: base only (H = 120), stochastic | ≥ 300 / mean | 148 / 1,200 = 12.3333 % / 114.7133 |
| control: new only (H = 240), stochastic | ≥ 300 / mean | 0 / 1,200 = 0 % / 134.7617 |

No p-value, interval or robustness verdict is claimed in this file.

---

## 7. Artifacts

Copy of record: `Document/Update/Alpha/v5.7.0/evidence/CF600/`. Every file's sha256
(both the published copy and its source under `.tmp_v570_cf600/`) is in
[`manifest.json`](manifest.json). Checkpoints also stay in
`.tmp_v570_cf600/ckpt/…` (34,669 B each; full hashes below).

| file | bytes | sha256 |
| --- | ---: | --- |
| `labels_extension.jsonl` | 8,427,235 | `216bc977b9ab0e9accfbed6603b92eef477053b891d1b2c8eb52cba665ac2dc3` |
| `labels_stats.json` | 8,902 | `59ef2cff35609017d898eab92c1a3c6bf98bef9a26ed00c10d18a62b90a7c6b8` |
| `collect_outcomes.json` | 43,767 | `8cf7bc1a28d17be77c7adea8f64ea6a64493026625332b57c8a2a9ff73c0d16a` |
| `labeller_selfcheck.json` | 15,321 | `6ffefe05d1c63889f1ddab0305863baaf5320bd439ed83134fceaa6eab100c9a` |
| `fidelity_d3.json` | 26,552 | `56d2762e5d2a20a16a0e2ad41bbb1753c5a6579376b392e672b59bf903135da5` |
| `preflight.json` | 7,317 | `c277fdc5a68e60c7eabb0f0b600b007911c12991daeaa9d1d49efa76ae6a93cf` |
| `eval_stochastic.jsonl` | 2,588,563 | `17d6b3bf33c23a3afd2a6ca68d20cf64ae656acf86162ea9bc5e3cee07912eb3` |
| `eval_greedy.jsonl` | 2,577,672 | `3ee108489d4afcbeba20079fcbf0303f21756b76b9a72a170f03784ea5830bc6` |
| `diagnostics.json` | 27,713 | `830aa2f7f5aa9cac34649b9e09dad826fbeaed00663d52cc6fb54780d87479ab` |
| `control_eval.json` | 5,581 | `8b91f9bcaed1f2101c6151e2b68a925903b5b9811225dec4a5b2449fb8a3d0bb` |
| `audio_audit.json` | 2,128 | `26e6aacff32c2c9b5227a9edd2fdee1c55c87a8c1a96eac56d2ac821ba89a671` |
| `commands.tsv` | 13,748 | `4d003a385d4f97390289fa5915138d150e396ec405219f024d5d75280b0073c0` |
| `merge.json` | 3,078 | `c34a604c76073d6b36d04bf75e06fb175832d3a2f6a7488c9e724d2d7301eef8` |
| `exec.sh` | 6,601 | `07bb0f61f529710f82dce0dc9a87c0939dc3e38eee2d6cabb65029e50455784f` |
| `train_seed{0,1,2}.json` | ~6.1 KB each | see `manifest.json` |
| `train_control_{base,new}.json` | 5,824 / 5,823 | `8b55c40d…` / `0c2d48fb…` |
| `ckpt_seed{0,1,2}.pt` | 34,669 each | see below |
| `ckpt_control_{base,new}.pt` | 34,669 each | see below |
| `RUN.md` | this file | see `manifest.json` |

The pooled `labels_extension.jsonl` is the row-for-row concatenation of the three
per-seed files (`seed0 → seed1 → seed2`, each row already carries `seed`); the
per-seed sha256 are `7a921bf2…` (800 rows), `fbc69a40…` (800 rows), `cdd12f82…`
(800 rows). The pooled eval files are the concatenation of the three per-seed
evaluations (3,600 rows each).

Checkpoints (full sha256, 34,669 B each):

```
ckpt/seed0/round_extension.pt          feb072a43df3984e9a08539b4efbb3481877c6fae67d026860bd83d673d147f6
ckpt/seed1/round_extension.pt          4fd00dbda1f8174fbbdd2df8ce400f984b43bbe6bcb367bb574365382b0bab52
ckpt/seed2/round_extension.pt          0d2d447a5e7030787bd97571c2514bdf06aec178463e10e4959eace9d1093a31
ckpt/control_base/round_extension.pt   becc496c3bf00bc673a238fbb7fb2734c3bed7eccc81e6db817eb6cb4f5abcf7
ckpt/control_new/round_extension.pt    e1794f5cac616576618397eb4900280086157d5e482e53a367e8967286022965
```

Row schema (one JSON object per line, `schema = v570-cf600-label/1`):
`seed window episode decision frame features_sha256 safe[18] alive_frames[18] H
behavior behavior_action behavior_mask park_reply child_replies_digest
child_reply_lines children{handles,masks,frames_executed,terminals,baseline_frames,
wall_s,spawn_ok,quit_ok,baseline_frame_ok,baseline_state_equal_parent,
spawn_reply_example,quit_reply_example} child_slots_used max_concurrent_children
obs state_reply label_wall_s labels_from_decision decisions_cap
crossed_decisions_required prefix_checks prefix_mismatches
episode_decisions_completed episode_died_at_decision episode_terminal
cell_states_before`.
`safe`/`alive_frames` are indexed by candidate 0..17; `obs` is the compact observation
that reproduces `build_features` exactly (verified row by row at train time).

---

## 8. Deviations and notes (all of them)

1. **The 200-state cap binds, so the new coverage is 250–449, not 250–599.** Each
   of the 12 cells stopped at `states_cap = 200`, which for a surviving episode is
   decisions 250–449. The rollouts reached 454–552 decisions, but decisions 450–599
   were never labelled. **The single factor actually tested is therefore "labels
   extended from 0–300 to 0–449"**, not "to 600". Every conclusion must be read with
   that scope. (Raising the cap to 350/cell would have been 4,200 states, 1.75×
   the prereg's ≈2,000 target; it was not done, and no state was relabelled.)
2. **Several episodes per cell, and warm resets.** `S` crosses decision 300 on
   ~14 % of stochastic episodes, so 12 single rollouts would have produced almost
   nothing (observed crossing rates per cell: 8 %–100 %, 1–25 episodes per cell). A
   probe (`.tmp_v570_cf600/py/probe_reset.py`, `.tmp_v570_cf600/probe/`) confirmed a
   warm `RESET` after a death reproduces all 2,165 recorded prefix hashes (0
   mismatches, final frame 8,663) before the production loop was written; every
   episode's prefix walk is recorded in `collect_outcomes.json`
   (`prefix_checks = 2165`, `prefix_mismatches = 0` in all 73 episodes).
3. **Discarded labels.** 52 states were labelled on episodes that later died before
   decision 300 and were therefore dropped (prereg: only episodes that crossed 300
   contribute). They are counted per cell in §3.2; no discarded label is in the
   published file.
4. **`skipped_after_cap`.** 1,187 would-be labels were not computed because the cell
   cap was already met **and** the episode had provably crossed 300 (their rows could
   only have been truncated). This is a cost optimisation, not a selection rule: it
   never decides which states are kept, only whether a doomed-to-be-truncated label
   is computed.
5. **Mixed horizon.** Base rows keep their H = 120 `safe`; new rows use H = 240;
   they are never relabelled and never merged into one "safe" scale. The two internal
   controls exist for exactly this. Because the horizon also changed the base-pool
   question, the controls were **additionally evaluated descriptively** (§8.6) — an
   addition to the checklist's step 5, marked as such everywhere and excluded from
   P1–P4.
6. **Four `rc = 2` rows in `commands.tsv`** (train-seed0/1/2 and train-control-new).
   The first `train` invocation ran before
   `merge`, so `labels_extension.jsonl` did not exist (`CfError: extension labels
   missing`). `train-control-base` succeeded on that attempt (it needs no new labels)
   and was re-run
   identically after `merge` (same seed, same data, same RNG → identical ckpt sha256
   `becc496c…`). Nothing was trained on a partial file.
7. **Base pool = all 5,166 rows for every training seed** (prereg §1 names the
   5,166-state corpus). v4.5.0's per-seed checkpoints were trained on that seed's own
   cumulative rows only (1,302 / 2,092 / 1,772), so this arm's base pool is larger for
   seeds 0 and 2 than `S`'s was. This is a **real confound** between "coverage" and
   "base data volume"; the base-only control (same pipeline, 5,166 rows, 1 seed) is
   the reference that isolates it: 12.3333 % ≥ 300 (148/1,200) vs `S`'s 14.0000 %.
8. **Concurrent external engine load (not mine).** Two other agents' runs were
   active during this round: `.tmp_v560_curr` held up to 27 `th08-modern` processes
   from 23:10 to ~23:46 (the whole collection window) and `.tmp_v580_obs48` started
   during the evaluations. Load affects timing only (every episode is a fork of a
   parked template), which is why the collection wall (1,336–1,486 s) and the eval
   wall (374–497 s) are longer than the free-machine numbers. **No process was
   killed.**
9. **Audio (AGENTS.md §9.3).** Every engine start used a freshly generated muted
   `th08.cfg` (`tools/rl/v400_make_cfg.py --out` then `--inspect`, refused if not
   muted) plus `SDL_AUDIODRIVER=dummy` and no `DISPLAY`/`WAYLAND_DISPLAY` (recorded
   as `launch_env`/`cfg` in every summary). Final audit of **this run's own** private
   data dirs: `audio_audit.json` — **71 `th08.cfg` found, 71 decoded, 71 muted,
   0 audible**; **this run's own engine processes at the end: 0**. The shared audit
   script was **not** run because it writes a fixed path
   (`Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json`); `--mode audit`
   decodes the same four fields into this round's own JSON instead.
10. **No `git add`/`git commit`**, no deletion, move or overwrite of any listed
    asset. Written paths: `tools/rl/v570_cf600.py` (new),
    `Document/Update/Alpha/v5.7.0/evidence/CF600/**` (new), `.tmp_v570_cf600/**`
    (new). Nothing under `touhou_rl/**`, `tools/rl/v4*.py`, other
    `Document/Update/Alpha/*/` version directories, `.tmp_v450_cf/**` or
    `.tmp_v520_x/**` was written (`v450_cf_label.py` and `v432_fork_arm.py` hashes are
    unchanged: `978c7cca…`, `c018758b…`).
11. **No statistics.** `diagnostics.json` contains counts, means, medians, maxima
    and rates only. No test, no interval, no p-value; P1's Fisher and CP95 are the
    analysis pass's.
12. **Protocol equality with v5.2.0** is structural: the evaluation is
    `v450_cf_label.mode_eval` verbatim, the only difference being the checkpoint.
    A single-episode greedy probe of `S`'s own ckpt reproduced its known returns
    (102 / 397 / 366 / 32 on w11/w12/w17/w18 at the 600 cap), which is the positive
    control for the evaluation path (`.tmp_v570_cf600/diag/greedy_probes.json`).
13. **The `train`/eval outputs of the two controls are descriptive extras**; their raw
    rows stay in `.tmp_v570_cf600/control_eval/` and are referenced (with sha256) from
    `control_eval.json` rather than copied into the evidence directory, to keep the
    published evidence to the prereg §4 list plus summaries.

---

## 9. Anomalies worth knowing before the analysis

1. **P1 halves while P3 rises — the distribution moved, it did not just shrink.**
   Pooled mean 127.8628 → 140.3094 and median 55 → 88, but ≥ 300 falls 504 → 257.
   More mass sits in the 90–250 band and fewer runs reach 300–600. Any "mean went up,
   so it got better" reading would contradict the ≥ 300 endpoint.
2. **The change is concentrated in w12.** `S`'s per-window ≥ 300 rates were
   2.7 / 33.7 / 35.3 / 1.7 % (seed 0); this arm's are 1.0 / 1.7 / 18.7 / 2.0 %. w17
   is the only window that holds (and improves for seeds 1–2: 32 → 24 %, 23 → 26 %);
   w12 collapses by a factor of ~20.
3. **Greedy collapses absolutely while its mean barely moves** (900/3,600 → 0/3,600;
   mean 179.5 → 177.0). `S`'s greedy died at 397 / 366 on w12 / w17 and at 102 / 32 on
   w11 / w18; this arm's greedy is *uniform* (157–233 everywhere), so it is better on
   the windows `S` was bad at and worse on the windows `S` was good at. A single
   deterministic outcome per cell cannot be averaged into "better".
4. **The two controls point at the mixture, not at the pipeline.** Base only
   (5,166 rows, H = 120, same loop) reaches **12.33 %** ≥ 300 and 25.0 % greedy ≥ 300,
   i.e. `S`-class behaviour; new only (2,400 rows, H = 240, no supervision before
   decision 250) reaches **0 %** and greedy mean 96.75; the 1:1 mixture reaches
   **7.14 %**. That ordering is descriptive (1 seed per control, 1,200 episodes each)
   but it is the raw shape the analysis has to explain.
5. **Horizon changes the positive rate by construction**: 0.5458 of base candidates
   are "safe for 120 frames" vs 0.3871 of new candidates "for 240 frames". The mixed
   positive rate is 0.4955. A single sigmoid head is being asked to output two
   different quantities at once — the prereg's own §1 warning, now measurable.
6. **207 of 2,400 new states (8.6 %) have no safe candidate at H = 240** and only
   2 states have 16 safe; 0 have all 18. Those rows carry an all-zero BCE target.
7. **Every new state's episode crossed 300** (minimum completed decisions = 308), so
   the "kept only if crossed" rule was actually exercised, not vacuous.
8. **Determinism**: greedy is bit-for-bit deterministic in all 12 cells
   (`distinct = 1` per cell), so the 3,600 greedy rows are 12 distinct outcomes
   repeated 300× and cannot be treated as 3,600 independent samples.
