# v5.3.0 T20-001 — 执行记录（RUN）

预注册（冻结，先于任何 v5.3.0 结果）：[`PREREGISTRATION_T20_001.md`](../../PREREGISTRATION_T20_001.md)。

本文件由 `.tmp_v530_t20/make_run_md.py` 从本轮原始产物生成，**没有手抄数字**（`preflight.json` / `commands.tsv` / `fidelity_v530.json` / `diagnostics.json` / `summary.json` / ckpt sha256）。**不做任何统计推断**：没有检验、没有区间、没有 p 值、没有 P1/P2 判定——那属于独立分析代理。

运行器 sha256 `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b`（与 v4.3.3/v4.4.0/v5.1.0 发布值 `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b` 相同：**运行器未被本轮修改**）。
引擎 sha256 `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`（与预注册一致 `True`）。

---

## 0. 一句话状态

**D3 保真门 PASS**（`5/5`，R24 18/18，`OK park=1 template=1 pid=14813 frame=8663`）。

**dev 池化 3,600 条：均值 112.2333 决策、中位数 92.0000、Q1 51.0000、Q3 157.0000、max 527.0000；达到 300 决策 18（0.500%）；满段 600 决策 0（0.000%）。**

**S-collapse 口径：12 个 (种子,窗口) 格中 0/12 格只有 1 个 `return_decisions` 取值；门槛 ≥10/12 ⇒ 未命中。**

---

## 1. 命令 / 退出码 / 墙钟

每条都是 `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py …`（`preflight` 除外），全部 `--decisions 600`，由 `.tmp_v530_t20/exec.sh` 记录进 `commands.tsv`。`SDL_AUDIODRIVER=dummy`；`DISPLAY` / `WAYLAND_DISPLAY` 未设。

| 标签 | 退出码 | 墙钟 (s) | 开始 | 结束 | argv |
| --- | ---: | ---: | --- | --- | --- |
| `preflight` | 0 | 1.096 | 2026-11-21T21:35:00+08:00 | 2026-11-21T21:35:01+08:00 | `/root/v400-venv/bin/python .tmp_v530_t20/preflight.py` |
| `d3-fidelity` | 0 | 4.749 | 2026-11-21T21:35:01+08:00 | 2026-11-21T21:35:06+08:00 | `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py --mode fidelity --seeds 12 --learner frozen --decisions 600 --work-dir .tmp_v530_t20/work --out .tmp_v530_t20/fidelity_v530.json --tag v530-fidelity` |
| `train-seed0` | 0 | 888.238 | 2026-11-21T21:35:21+08:00 | 2026-11-21T21:50:09+08:00 | `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py --learner repair --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 4000 --decisions 600 --work-dir .tmp_v530_t20/work --out .tmp_v530_t20/train_seed0.jsonl --ckpt .tmp_v530_t20/t20_seed0.pt --tag v530-train-seed0` |
| `train-seed1` | 0 | 976.888 | 2026-11-21T21:35:21+08:00 | 2026-11-21T21:51:38+08:00 | `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py --learner repair --mode train --seeds 13,14,15,16 --policy-seed 1 --episodes 4000 --decisions 600 --work-dir .tmp_v530_t20/work --out .tmp_v530_t20/train_seed1.jsonl --ckpt .tmp_v530_t20/t20_seed1.pt --tag v530-train-seed1` |
| `train-seed2` | 0 | 1004.218 | 2026-11-21T21:35:21+08:00 | 2026-11-21T21:52:05+08:00 | `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py --learner repair --mode train --seeds 13,14,15,16 --policy-seed 2 --episodes 4000 --decisions 600 --work-dir .tmp_v530_t20/work --out .tmp_v530_t20/train_seed2.jsonl --ckpt .tmp_v530_t20/t20_seed2.pt --tag v530-train-seed2` |
| `eval-seed1` | 0 | 177.376 | 2026-11-21T21:52:21+08:00 | 2026-11-21T21:55:18+08:00 | `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py --learner repair --mode eval --seeds 11,12,17,18 --policy-seed 1 --episodes 1200 --decisions 600 --load-policy .tmp_v530_t20/t20_seed1.pt --work-dir .tmp_v530_t20/work --out .tmp_v530_t20/eval_armA_seed1.jsonl --tag v530-eval-seed1` |
| `eval-seed2` | 0 | 226.817 | 2026-11-21T21:52:21+08:00 | 2026-11-21T21:56:08+08:00 | `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py --learner repair --mode eval --seeds 11,12,17,18 --policy-seed 2 --episodes 1200 --decisions 600 --load-policy .tmp_v530_t20/t20_seed2.pt --work-dir .tmp_v530_t20/work --out .tmp_v530_t20/eval_armA_seed2.jsonl --tag v530-eval-seed2` |
| `eval-seed0` | 0 | 413.733 | 2026-11-21T21:52:21+08:00 | 2026-11-21T21:59:14+08:00 | `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py --learner repair --mode eval --seeds 11,12,17,18 --policy-seed 0 --episodes 1200 --decisions 600 --load-policy .tmp_v530_t20/t20_seed0.pt --work-dir .tmp_v530_t20/work --out .tmp_v530_t20/eval_armA_seed0.jsonl --tag v530-eval-seed0` |

上表墙钟之和（并行不重复计）：**3693.115 s**；训练 3 路并行、dev 评测 3 路并行。

### 1.1 预检（`preflight.json`）

| 项 | 值 |
| --- | --- |
| 运行器 sha256 | `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b`（与已发布值相同：True） |
| 引擎 sha256 | `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`（matches_prereg True） |
| 数据源 | `/root/v400-data/game` |
| Python / torch / numpy | 3.10.12 / 2.14.1+cu130 / 2.2.6 |
| `DEFAULT_DECISIONS`（未改动） | 300 |
| `PREFIX_FRAMES` / `TARGET_FRAME` | 8663 / 8664 |
| 隐藏维 / 候选 / 每决策帧数 | 64 / 18 / 2 |
| `preflight.ok`（全部检查） | True |

---

## 2. D3 保真门（`--mode fidelity --seeds 12 --learner frozen --decisions 600`）

`all_pass = True`，`error = None`，PARK 原文 `OK park=1 template=1 pid=14813 frame=8663`。

| 断言 | passed | 要求 |
| --- | --- | --- |
| `1_hello_role_shadow` | True | §2.1 HELLO replies role=shadow |
| `2_debug_threads_1` | True | §2.2 DEBUG replies threads=1, before and after PARK |
| `3_prefix_2165_checkpoints` | True | §2.3 walking to frame 8663 matches the S1c recording at all 2165 checkpoints |
| `4_r24_18_constants` | True | §2.4 the 18 constant candidates reproduce R24's first_death_offset 18/18 |
| `5_park_frame_8663` | True | §2.5 PARK replies OK park=1 … frame=8663 |

前缀校验点 `2165` / 不符 `0` / 最终帧 `8663`；重放 spawn 逐位相同：[(0, True), (15, True)]；PARK 后父进程未受影响：True。

门内私有 data 目录的 `th08.cfg`：{'musicMode': 0, 'playSounds': 0, 'musicVolume': 0, 'sfxVolume': 0}，四字段全 0 = `True`，sha256 `cc062cfbf9fd2c14a1225376e182beffc52f964c342c187b409045f495d5f0fa`，60 字节。门内偏差日志 `['--decisions 600 overrides the frozen 300-decision segment']`。

完整报告：`fidelity_v530.json`（sha256 `4e0a2961e4780ec4473aac469b801abf14d2c37092a826ebc7f79500dd1442b1`）。

---

## 3. 训练（`--learner repair`，dense 奖励，600 决策/段，3 × 4,000 episode）

`--learner repair` = v4.3.3 REPAIR-001 §2：每存活决策 `+1`、死亡决策 `0`、returns-to-go `gamma=0.99`、逐 episode `(G-mean)/(std+1e-8)` 标准化、熵 `beta=0.01`、Adam `lr=3e-3`、clip `1.0`、无 EMA baseline；初始权重随机（`torch.manual_seed(policy_seed)`），不用 BC。

### 3.1 每 500 episode 的满段（600 决策）成功率与均值

| 块 | episode 区间 | seed0 满段 | seed0 均值 | seed1 满段 | seed1 均值 | seed2 满段 | seed2 均值 | 池化满段 | 池化成功率 | 池化均值 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0-499 | 0 | 102.6260 | 0 | 118.9240 | 0 | 121.9560 | 0 | 0.000% | 114.5020 |
| 1 | 500-999 | 0 | 109.8940 | 0 | 82.6260 | 0 | 104.1280 | 0 | 0.000% | 98.8827 |
| 2 | 1000-1499 | 0 | 92.4120 | 0 | 97.4980 | 0 | 96.7240 | 0 | 0.000% | 95.5447 |
| 3 | 1500-1999 | 0 | 79.1180 | 0 | 76.0700 | 0 | 131.7420 | 0 | 0.000% | 95.6433 |
| 4 | 2000-2499 | 0 | 93.2140 | 0 | 100.3580 | 0 | 97.9360 | 0 | 0.000% | 97.1693 |
| 5 | 2500-2999 | 0 | 69.0720 | 1 | 119.5540 | 1 | 122.1720 | 2 | 0.133% | 103.5993 |
| 6 | 3000-3499 | 3 | 92.1080 | 0 | 78.9280 | 0 | 68.7600 | 3 | 0.200% | 79.9320 |
| 7 | 3500-3999 | 0 | 67.4000 | 0 | 115.0300 | 0 | 80.6560 | 0 | 0.000% | 87.6953 |

（每格 n = 500 episode；「满段」= `survived`，即在本 episode 内走满 600 个决策。）

### 3.2 每个种子整体

| 种子 | episode | 满段 | 满段率 | 均值 | 中位数 | 达到 300 | ckpt sha256 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 4000 | 3 | 0.075% | 88.2305 | 45.0000 | 99 | `69512dc3f2e51bbce2b9902584ee2356…` |
| 1 | 4000 | 1 | 0.025% | 98.6235 | 68.0000 | 114 | `41c5857299db491a63c2c4e6d294f60a…` |
| 2 | 4000 | 1 | 0.025% | 103.0092 | 64.0000 | 135 | `e1a40c875c946f603b5de0f7629a0a00…` |

训练池化（3 × 4,000 = 12,000 episode）：满段 5（0.042%）、均值 96.6211、中位数 56.0000、达到 300 决策 348。

---

## 4. dev 评测（3 policy seed × 4 窗口 × 300 episode = 3,600）

`--learner repair --mode eval --seeds 11,12,17,18 --episodes 1200 --decisions 600 --load-policy t20_seed<k>.pt`；执行是 **stochastic**（`Categorical(logits).sample()`，与 `S` 的 stochastic 口径一致，`T` 的 greedy 口径不同——见 §5）。

### 4.1 12 个 (种子,窗口) 格

| policy seed | 窗口 | n | 均值 | 中位数 | Q1 | Q3 | max | 达到 300 | 达到 600（满段） | 不同取值数 | 单值？ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 11 | 300 | 131.0867 | 131.0000 | 131.0000 | 131.0000 | 165.0000 | 0 | 0 | 4 | False |
| 0 | 12 | 300 | 157.1300 | 157.0000 | 157.0000 | 157.0000 | 163.0000 | 0 | 0 | 3 | False |
| 0 | 17 | 300 | 213.2567 | 218.0000 | 218.0000 | 218.0000 | 218.0000 | 0 | 0 | 3 | False |
| 0 | 18 | 300 | 230.5000 | 231.0000 | 231.0000 | 231.0000 | 301.0000 | 1 | 0 | 7 | False |
| 1 | 11 | 300 | 57.3767 | 52.0000 | 48.0000 | 61.2500 | 118.0000 | 0 | 0 | 67 | False |
| 1 | 12 | 300 | 44.6700 | 29.0000 | 29.0000 | 41.0000 | 255.0000 | 0 | 0 | 57 | False |
| 1 | 17 | 300 | 81.6667 | 69.5000 | 55.0000 | 99.0000 | 314.0000 | 2 | 0 | 77 | False |
| 1 | 18 | 300 | 78.1000 | 57.0000 | 46.0000 | 77.2500 | 527.0000 | 7 | 0 | 107 | False |
| 2 | 11 | 300 | 81.7500 | 71.0000 | 38.0000 | 100.0000 | 246.0000 | 0 | 0 | 112 | False |
| 2 | 12 | 300 | 100.3800 | 94.5000 | 62.0000 | 118.2500 | 296.0000 | 0 | 0 | 121 | False |
| 2 | 17 | 300 | 97.9700 | 72.0000 | 47.7500 | 129.5000 | 478.0000 | 7 | 0 | 127 | False |
| 2 | 18 | 300 | 72.9133 | 55.0000 | 36.0000 | 85.2500 | 302.0000 | 1 | 0 | 105 | False |

12 格均值范围：44.6700 – 230.5000（格均值的平均 112.2333）；有 ≥1 条达到 300 决策的格：5/12；有 ≥1 条满段的格：0/12。

### 4.2 池化（3,600 条）

| n | 均值 | 中位数 | Q1 | Q3 | min | max | 达到 300 | 达到 300 率 | 满段 600 | 满段率 | 不同取值数 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3600 | 112.2333 | 92.0000 | 51.0000 | 157.0000 | 28.0000 | 527.0000 | 18 | 0.500% | 0 | 0.000% | 237 |

存活尾部（描述性）：≥360 决策 11 条、≥420 决策 8 条、≥480 决策 3 条、≥540 决策 0 条。

### 4.3 每个 policy seed / 每个窗口（池化）

| 分组 | n | 均值 | 中位数 | Q1 | Q3 | max | 达到 300 | 满段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| seed 0 | 1200 | 182.9933 | 158.0000 | 131.0000 | 218.0000 | 301.0000 | 1 | 0 |
| seed 1 | 1200 | 65.4533 | 53.0000 | 42.0000 | 75.0000 | 527.0000 | 9 | 0 |
| seed 2 | 1200 | 88.2533 | 70.0000 | 44.0000 | 110.0000 | 478.0000 | 8 | 0 |
| 窗口 11 | 900 | 90.0711 | 82.0000 | 50.0000 | 131.0000 | 246.0000 | 0 | 0 |
| 窗口 12 | 900 | 100.7267 | 100.0000 | 35.7500 | 157.0000 | 296.0000 | 0 | 0 |
| 窗口 17 | 900 | 130.9644 | 101.0000 | 56.0000 | 218.0000 | 478.0000 | 9 | 0 |
| 窗口 18 | 900 | 127.1711 | 82.0000 | 48.0000 | 231.0000 | 527.0000 | 9 | 0 |

### 4.4 S-collapse 口径（预注册 §2.2）

| 项 | 值 |
| --- | --- |
| 规则 | 任一 (种子,窗口) 的 300 条只有 1 个取值，且 12 格中 ≥10 格如此 |
| 单值格数 | **0 / 12** |
| 门槛 | ≥ 10 / 12 |
| 命中 | **False** |
| 各格不同取值数 | [4, 3, 3, 7, 67, 57, 77, 107, 112, 121, 127, 105] |
| 单值格的取值 | [] |

---

## 5. 并排原始计数（**不做检验**）

### 5.1 与 `C-fair`（v5.1.0 实测，1,200 帧预算，n=1,200）

| 臂 | n | 均值 | 中位数 | 达到 300 决策 | 达到 300 率 | 满段 600 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v5.3.0 armA (dense/repair, 600-decision training) | 3600 | 112.2333 | 92.0000 | 18 | 0.500% | 0 |
| C-fair 1,200 frames (v5.1.0 LADDER, n=1,200) | 1200 | 74.8575 | 54.0000 | 15 | 1.250% | 0 |

（`C-fair` 一行来自 `.tmp_v510_ladder/cfair_1200.jsonl` 的只读重算，sha256 见 `diagnostics.json → inputs.references`；本轮**没有重跑**它，因此两行 n 不同（1,200 vs 3,600）。）

### 5.2 与 v5.2.0 的同协议免训练外推（1,200 帧，n=3,600）

| 臂 | n | 均值 | 中位数 | 达到 300 决策 | 达到 300 率 | 满段 600 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v5.3.0 armA (dense/repair, 600-decision training) | 3600 | 112.2333 | 92.0000 | 18 | 0.500% | 0 |
| v5.2.0 T (terminal ckpt, greedy, n=3,600) | 3600 | 90.1172 | 46.0000 | 153 | 4.250% | 1 |
| v5.2.0 S (cf-supervision ckpt, stochastic, n=3,600) | 3600 | 127.8628 | 55.0000 | 504 | 14.000% | 5 |

执行口径差异（必须写清）：本轮与 `S` 都是 **stochastic** 执行；v5.2.0 的 `T` 是 **greedy**（其执行本来就是 argmax），因此 `T` 一行与另外两行不是同一执行口径。

---

## 6. 不能声称什么（预注册 §5）

- 不能声称「学会了 20 s 的躲弹幕」——满段数见 §4.2，任何「学会」表述都不成立；
- 不能把均值更高读成任务成功率更高（`R52`；均值与中位数/成功率可反向）；
- 不能与 600 帧（300 决策）训练的结果直接比成功率（预算不同）；
- 不能声称像素臂结论；
- 不能把 12 个 (种子,窗口) 的确定性结果当 3,600 个独立样本；
- 本文件不含任何统计检验，因此不能引用本文件声称「显著」或「更好」。

---

## 7. 偏差清单

- --decisions 600 overrides the runner's frozen 300-decision default in every runner call. That is the prereg §1 single factor, and the runner records it itself in each run's `deviations` / `deviation_log`.
- The runner was NOT modified: sha256 ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b equals the v4.3.3/v4.4.0/v5.1.0 published value, file mtime 2026-11-21 18:36 (before this round started at 21:34). No file under tools/, touhou_rl/ or third_party/ was written by this round.
- Naming: in this runner `--seeds` means DATA WINDOWS, not RNG seeds. The four training windows are 13,14,15,16 and the four dev windows are 11,12,17,18; the three RNG seeds are `--policy-seed 0,1,2`, and the `<k>` in train_seed<k>.jsonl / t20_seed<k>.pt / eval_armA_seed<k>.jsonl is that policy seed.
- The D3 fidelity gate was invoked with `--decisions 600` (for command uniformity). The gate's own 2,165-checkpoint prefix walk and 18-candidate R24 table use fixed internal frames, so the flag only shows up in the deviation log.
- v5.2.0's `Document/Update/Alpha/v5.2.0/evidence/XLADDER/` directory does not exist in this worktree. The v5.2.0 T/S figures in RUN.md §5.2 were therefore recomputed read-only from `.tmp_v520_x/t_T_seed{0,1,2}.jsonl` and `.tmp_v520_x/eval_S_stochastic_seed{0,1,2}.jsonl` (sha256 in diagnostics.json -> inputs.references); they were NOT re-run this round. The T arm is greedy execution while this round and the S arm are stochastic.
- The C-fair figures in RUN.md §5.1 were recomputed read-only from `.tmp_v510_ladder/cfair_1200.jsonl` (v5.1.0's published evidence); C-fair was NOT re-run this round.
- Another round's engine process tree (`.tmp_v520_x/work/data/v520-s-greedy-seed0/{w11,w12,w17}`, four parked parents, started ~21:20) was running concurrently during this round's training (21:35-21:52) and part of its evaluation. It was not this round's and was not touched, stopped or killed (no pkill, no kill), so the training/eval wall clocks above include that CPU contention. It had exited on its own before this round's last command (21:59:14). At closeout the machine again shows 27 `th08-modern` processes, all under `.tmp_v540_x30` (a later round that started at ~22:03, after this round ended) - those are not this round's either. The constraint that matters is the `--data-dir` filter: `ps -eo args | grep th08-modern | grep -F .tmp_v530_t20` counts 0.
- The worktree was already dirty before this round started (`git status --porcelain` shows 100+ entries, including `M tools/...` and deleted `Document/Dialogs/...`, and `tools/rl/v432_fork_arm.py` itself is untracked `??` at HEAD 7ec767473a72651959e756dfe00c36ac61938be4). This round ran no `git add` / `git commit` and changed nothing outside `.tmp_v530_t20/**` and `Document/Update/Alpha/v5.3.0/**`.
- Observation, not a criterion: policy seed 0's four dev cells take only 3-7 distinct return values each (Q1 = Q3 = median), i.e. that policy is close to deterministic per window. The prereg §2.2 S-collapse rule counts a cell only when it holds exactly ONE value, so the rule is NOT triggered (0/12); this note is recorded because a near-degenerate cell is not the same thing as a healthy distribution.
- dev episodes are 300 per (policy seed, window): `--episodes 1200` rotates over the four dev windows, it is not 1,200 episodes per window.
- Eval runs pass `--learner repair` for command uniformity; in `--mode eval` `args.eval_only` is true, so no update happens (every eval summary records `arm.updates = 0` and its loaded checkpoint sha256).
- No statistical inference was performed anywhere in this round: no permutation test, no Fisher test, no interval, no p-value, no P1/P2/P3 verdict. Those belong to a separate analysis pass over these same JSONL files.

---

## 8. 产物与路径

原始 JSONL、`diagnostics.json`、本文件与 `manifest.json` 已发布到 `Document/Update/Alpha/v5.3.0/evidence/T20/`；checkpoint、运行器工作目录与逐 episode 日志留在 `.tmp_v530_t20/`（sha256 见 `manifest.json`）。

