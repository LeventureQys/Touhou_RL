# v5.6.0 / CURR-001 —— 课程式阈值奖励（75/150/300/600 各 +1）：600 决策预算下的训练与评测（原始数据）

- 生成：`.tmp_v560_curr/make_run_md.py`（**离线**：只读本轮 JSONL/JSON/TSV，不启动引擎，不重算策略；每次运行覆盖本文件）
- 生成时刻：2026-11-21T23:41:46.865298+08:00
- 预注册：`Document/Update/Alpha/v5.6.0/PREREGISTRATION_CURR_001.md`（sha256 `739c28e58630bd10…`）
- 本文件**不做统计推断**：没有检验、没有区间、没有 p 值。判据的阈值照抄预注册，本文只给出与阈值并排的**计数**；P1–P4 与 S-sparse 的**判定**留给分析轮。

## 0. 摘要（只列计数）

| 项 | 本轮 armA（`--learner curr`） | 预注册阈值 | 计数值 vs 阈值（非检验） |
| :---: | :---: | :---: | :---: |
| P1 池化 ≥300 决策率 | 29/3600 = 0.8056% | > 1.2500%（C-fair）/ > 0.5000%（v5.3.0） | ≤ C-fair；> v5.3.0 |
| P2 池化 ≥150 决策率 | 654/3600 = 18.1667% | > 8.7000%（基线） | > 基线 |
| P3 池化平均存活决策 | 78.1453 | ≥ 74.8575 | ≥ 74.8575 |
| P4 满段 600 决策 | 0/3600 | 描述性 | 中位 54，max 445 |
| S-sparse 退化占比（`std(G)<1e-8`） | 2473/3600 = 68.6944% | > 50%（本轮收紧） | **触发** |

四个阈值各自的达到条数（dev 池化；它们**共享同一条** episode，不是四个独立判据，见预注册 §5）：

| 阈值（决策） | 75 | 150 | 300 | 600 |
| :---: | :---: | :---: | :---: | :---: |
| 达到条数 | 1127 | 654 | 29 | 0 |
| 达到率 | 31.3056% | 18.1667% | 0.8056% | 0.0000% |

- 12 格 distinct 取值数：`{"seed0/w11": 65, "seed0/w12": 109, "seed0/w17": 121, "seed0/w18": 55, "seed1/w11": 41, "seed1/w12": 44, "seed1/w17": 66, "seed1/w18": 13, "seed2/w11": 1, "seed2/w12": 1, "seed2/w17": 53, "seed2/w18": 1}`
- 单值格：3/12

## 1. 命令、退出码与墙钟

`commands.tsv` 原文即下表（`exec.sh` 的 `run()` 逐条记录）。

| label | exit | wall_s | started | finished |
| :---: | :---: | :---: | :---: | :---: |
| `d3-fidelity` | 0 | 5.274 | 2026-11-21T23:00:54+08:00 | 2026-11-21T23:00:59+08:00 |
| `ab-before-frozen` | 0 | 25.948 | 2026-11-21T23:00:59+08:00 | 2026-11-21T23:01:25+08:00 |
| `ab-before-repair` | 0 | 27.254 | 2026-11-21T23:01:25+08:00 | 2026-11-21T23:01:53+08:00 |
| `ab-before-terminal` | 0 | 30.460 | 2026-11-21T23:01:53+08:00 | 2026-11-21T23:02:23+08:00 |
| `ab-before-thresh` | 0 | 30.188 | 2026-11-21T23:02:23+08:00 | 2026-11-21T23:02:53+08:00 |
| `ab-after-frozen` | 0 | 25.674 | 2026-11-21T23:03:01+08:00 | 2026-11-21T23:03:27+08:00 |
| `ab-after-repair` | 0 | 26.723 | 2026-11-21T23:03:27+08:00 | 2026-11-21T23:03:53+08:00 |
| `ab-after-terminal` | 0 | 34.295 | 2026-11-21T23:03:53+08:00 | 2026-11-21T23:04:28+08:00 |
| `ab-after-thresh` | 0 | 36.548 | 2026-11-21T23:04:28+08:00 | 2026-11-21T23:05:04+08:00 |
| `train-seed1` | 0 | 1536.053 | 2026-11-21T23:04:00+08:00 | 2026-11-21T23:29:36+08:00 |
| `train-seed2` | 0 | 1677.423 | 2026-11-21T23:04:00+08:00 | 2026-11-21T23:31:57+08:00 |
| `train-seed0` | 0 | 1923.080 | 2026-11-21T23:04:00+08:00 | 2026-11-21T23:36:03+08:00 |
| `eval-seed1` | 0 | 210.771 | 2026-11-21T23:36:05+08:00 | 2026-11-21T23:39:36+08:00 |
| `eval-seed2` | 0 | 224.408 | 2026-11-21T23:36:05+08:00 | 2026-11-21T23:39:49+08:00 |
| `eval-seed0` | 0 | 289.266 | 2026-11-21T23:36:05+08:00 | 2026-11-21T23:40:54+08:00 |

- 合计墙钟（逐条相加）：6103.4 s；非零退出码：**0** 条。

完整 argv：

```text
[d3-fidelity] rc=0 wall=5.274s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --mode fidelity --seeds 12 --learner frozen --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/fidelity_v560.json --tag v560-fidelity
[ab-before-frozen] rc=0 wall=25.948s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/before_run/v432_fork_arm.py --learner frozen --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_before_frozen.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_before_frozen.pt --tag v560-ab-before-frozen
[ab-before-repair] rc=0 wall=27.254s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/before_run/v432_fork_arm.py --learner repair --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_before_repair.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_before_repair.pt --tag v560-ab-before-repair
[ab-before-terminal] rc=0 wall=30.460s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/before_run/v432_fork_arm.py --learner terminal --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_before_terminal.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_before_terminal.pt --tag v560-ab-before-terminal
[ab-before-thresh] rc=0 wall=30.188s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/before_run/v432_fork_arm.py --learner thresh --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_before_thresh.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_before_thresh.pt --tag v560-ab-before-thresh
[ab-after-frozen] rc=0 wall=25.674s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner frozen --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_after_frozen.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_after_frozen.pt --tag v560-ab-after-frozen
[ab-after-repair] rc=0 wall=26.723s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner repair --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_after_repair.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_after_repair.pt --tag v560-ab-after-repair
[ab-after-terminal] rc=0 wall=34.295s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner terminal --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_after_terminal.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_after_terminal.pt --tag v560-ab-after-terminal
[ab-after-thresh] rc=0 wall=36.548s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner thresh --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_after_thresh.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/ab/ab_after_thresh.pt --tag v560-ab-after-thresh
[train-seed1] rc=0 wall=1536.053s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner curr --mode train --seeds 13,14,15,16 --policy-seed 1 --episodes 4000 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/train_seed1.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/curr_seed1.pt --tag v560-train-seed1
[train-seed2] rc=0 wall=1677.423s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner curr --mode train --seeds 13,14,15,16 --policy-seed 2 --episodes 4000 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/train_seed2.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/curr_seed2.pt --tag v560-train-seed2
[train-seed0] rc=0 wall=1923.080s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner curr --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 4000 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/train_seed0.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/curr_seed0.pt --tag v560-train-seed0
[eval-seed1] rc=0 wall=210.771s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner curr --mode eval --seeds 11,12,17,18 --policy-seed 1 --episodes 1200 --decisions 600 --load-policy /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/curr_seed1.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/eval_armA_seed1.jsonl --tag v560-eval-seed1
[eval-seed2] rc=0 wall=224.408s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner curr --mode eval --seeds 11,12,17,18 --policy-seed 2 --episodes 1200 --decisions 600 --load-policy /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/curr_seed2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/eval_armA_seed2.jsonl --tag v560-eval-seed2
[eval-seed0] rc=0 wall=289.266s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner curr --mode eval --seeds 11,12,17,18 --policy-seed 0 --episodes 1200 --decisions 600 --load-policy /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/curr_seed0.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr/eval_armA_seed0.jsonl --tag v560-eval-seed0
```

### 1.1 D3 保真门（`--mode fidelity --seeds 12 --learner frozen --decisions 600`）

| 断言 | passed |
| :---: | :---: |
| `1_hello_role_shadow` | **True** |
| `3_prefix_2165_checkpoints` | **True** |
| `2_debug_threads_1` | **True** |
| `5_park_frame_8663` | **True** |
| `4_r24_18_constants` | **True** |

- `all_pass` = **True**；断言 5 条；`verdict` = `PASS: §2.1-§2.5 hold on this binary and data dir`
- 前缀哈希：2165 个记录检查点，0 个不匹配；到达帧 8663
- §2.4 R24 的 18 个常量候选：18/18 匹配
- 门的数据目录 cfg：`muted_four_zero` = True，sha256 `cc062cfbf9fd2c14…`
- 引擎 sha256 `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`（`match` = True）
- 门自报偏差：`['--decisions 600 overrides the frozen 300-decision segment']`

## 2. runner 改动与四路径 A/B 等价性

### 2.1 改前 / 改后 sha256

|  | 路径 | sha256 | 行数 |
| :---: | :---: | :---: | :---: |
| 改前 | `.tmp_v560_curr/before_run/v432_fork_arm.py` | `cf8d38a42ecff34b9c734dc7d3ef359b57e6998a876fde299e8c164c212342fa` | 2127 |
| 改后 | `tools/rl/v432_fork_arm.py` | `c018758b0ecdb8510067bcedb2d0dd543d0e89cf19476d560dfbd3fedb1fb10d` | 2407 |

- 改前副本来自本轮动手**前**的 `tools/rl/v432_fork_arm.py`（逐字节复制，sha256 实测相同：`True`）；该值也是 v5.5.0 发布记录里 `tools/rl/v432_fork_arm.py` 的 sha256。
- 改后 `LEARNERS` = `['frozen', 'repair', 'terminal', 'thresh', 'curr']`；默认仍是 `frozen`。

### 2.2 diff 摘要

- `10` 个 hunk（`diff -u`），**+283 / −3** 行；difflib opcode 级 `12` 处变更，其中 **3 处是 1:1 替换**（不是删除功能）。
- 被替换的 3 行原文（全表，未省略）：

```text
LEARNERS = ("frozen", "repair", "terminal", "thresh")
        if learner in ("repair", "terminal", "thresh"):
                             "the decision count reaches 300, +1 again at 600)")
```

- 被触碰的冻结块：`none`（检查清单 14 个：`['def run_episode', 'def returns_to_go', 'def normalise_returns', 'def terminal_rewards', 'def thresh_rewards', 'def ema_baseline', 'def normalise_returns_ema', 'def learn_frozen', 'def learn_repair', 'def learn_terminal', 'def summarise', 'class ForkParent', 'def build_private_data_dir', 'def run_gate']`）
- 新增内容：`CURR_*` 常量 8 个、`curr_rewards()`、`learn_curr()`（闭包）、`curr_stats`、`learner_config("curr")` 分支、`make_arm` 的 entropy 采集与 dispatch 各加 `curr`、`main` 里 gate 住的 `arm.curr` 摘要字段、`--learner` 的 help 文本。
- **未改动**：`run_episode`、`returns_to_go`、`normalise_returns`、`thresh_rewards`、`terminal_rewards`、`ema_baseline`、`normalise_returns_ema`、`learn_frozen`、`learn_repair`、`learn_terminal`、`summarise`、`ForkParent`、`build_private_data_dir`、`run_gate`、§2.4 表。
- 全量 diff：`runner.diff`（sha256 `e1a3321ccca576f4…`）

### 2.3 A/B 等价性（同命令各 60 episode，`--decisions 600`）

命令（两侧逐字相同，只有被调用的**文件**不同）：

```text
--learner frozen --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600
--learner repair --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600
--learner terminal --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600
--learner thresh --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600
```

| learner | 记录逐条相同 | ckpt 张量 | ckpt 载荷字节 | `DONE` 行 | 判定 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `frozen` | **60/60** | 4/4（max|Δ|=0.0） | True | True | **PASS** |
| `repair` | **60/60** | 4/4（max|Δ|=0.0） | True | True | **PASS** |
| `terminal` | **60/60** | 4/4（max|Δ|=0.0） | True | True | **PASS** |
| `thresh` | **60/60** | 4/4（max|Δ|=0.0） | True | True | **PASS** |

- 归一化口径：丢弃 `['wall_s', 'spawn_ms']`（两次进程启动必然不同、且不携带策略信息），把 SPAWN 回复里的引擎 pid 归一化为 `pid=<engine pid>`（不是丢弃：回复的其余每个字符仍逐字比对）。
- 未归一化时逐字段差异（诚实清单）：`{"frozen": {"spawn_reply": 60}, "repair": {"spawn_reply": 60}, "terminal": {"spawn_reply": 60}, "thresh": {"spawn_reply": 60}}`
- 总体判定：**PASS**（`ab_compare.json`）

### 2.4 新学习器的算术自检（离线，非引擎）

`32/32` 项通过（失败 0）→ **PASS**，文件 `selfcheck_curr.json`。覆盖：0–600 每个 `walked` 的奖励向量与付费下标、`G_t` 闭式（`γ=0.99`）、`std(G)` 恰好在 `walked<75` 时为 0、退化回退式 `(G−b)/(b(1−b)+1e-8)`、EMA 递推（span 200），以及 fail-closed 守卫（`--decisions<600`、空奖励、形状不符、超预算）。
- 全部检查项（32）：`['marks_are_75_150_300_600', 'mark_count_is_4', 'min_decisions_is_600', 'gamma_is_0.99', 'sparse_threshold_is_0.50', 'entropy_beta_is_0.01', 'adam_lr_is_3e-3', 'clip_is_1.0', 'reward_vector_lengths_0_600', 'crossed_set_is_first_reach_0_600', 'paid_indices_are_mark_minus_1', 'reward_sum_is_number_of_marks', 'at_most_four_payments', 'g_closed_form_gamma_0.99', 'std_zero_iff_walked_lt_75', 'degenerate_fallback_formula', 'ema_alpha_is_2_over_201', 'ema_recursion', 'guard_empty_episode', 'guard_over_budget', 'guard_budget_below_600', 'death_shape_is_accepted_not_raised', 'guard_shape_inconsistent', 'learners_include_the_four_old_and_curr', 'parser_default_learner_still_frozen', 'learner_config_marks', 'learner_config_sparse_50', 'learner_config_prereg_path', 'learner_config_frozen_unchanged_shape', 'learner_config_repair_unchanged_shape', 'learner_config_terminal_unchanged_shape', 'learner_config_thresh_unchanged_shape']`

## 3. 训练（`--learner curr`，3 × 4,000 episode，600 决策）

### 3.1 每 500 episode（3 个策略种子池化，每块 1,500 条）

| episode 区间 | n | 均值 | 中位 | ≥75 | ≥150 | ≥300 | ≥300 率 | ≥600 | 满段 | 退化占比 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0–499 | 1500 | 174.0507 | 172 | 1214 | 852 | 151 | 10.0667% | 4 | 4 | 19.0667% |
| 500–999 | 1500 | 207.8000 | 185 | 1342 | 919 | 300 | 20.0000% | 10 | 10 | 10.5333% |
| 1000–1499 | 1500 | 154.1353 | 140 | 1200 | 681 | 102 | 6.8000% | 3 | 3 | 20.0000% |
| 1500–1999 | 1500 | 142.0547 | 138 | 1452 | 174 | 16 | 1.0667% | 0 | 0 | 3.2000% |
| 2000–2499 | 1500 | 140.5040 | 140 | 1492 | 133 | 0 | 0.0000% | 0 | 0 | 0.5333% |
| 2500–2999 | 1500 | 162.3207 | 155 | 1223 | 771 | 97 | 6.4667% | 1 | 1 | 18.4667% |
| 3000–3499 | 1500 | 164.4347 | 162.5000 | 1238 | 789 | 99 | 6.6000% | 0 | 0 | 17.4667% |
| 3500–3999 | 1500 | 143.4120 | 124 | 1453 | 488 | 15 | 1.0000% | 1 | 1 | 3.1333% |
| **总计** | 12000 | **161.0890** | 140 | 10614 | 4807 | 780 | 6.5000% | 19 | 19 | 11.5500% |

### 3.2 逐策略种子（训练流池化）

| policy_seed | n | 均值 | 中位 | ≥75 | ≥150 | ≥300 | ≥300 率 | ≥600 | 满段 | 退化占比 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 4000 | 184.3777 | 172.5000 | 3407 | 2274 | 530 | 13.2500% | 17 | 17 | 14.8250% |
| 1 | 4000 | 142.2170 | 138 | 3710 | 716 | 70 | 1.7500% | 0 | 0 | 7.2500% |
| 2 | 4000 | 156.6722 | 139 | 3497 | 1817 | 180 | 4.5000% | 2 | 2 | 12.5750% |

### 3.3 运行器自己记录的活计数（`summary.json` 的 `arm.curr`）

| run | updates | 退化占比 | 非零回报率 | 跨 75 | 跨 150 | 跨 300 | 跨 600 | 跨 0/1/2/3/4 个 | b 末值 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v560-train-seed0` | 4000 | 14.8250% | 0.85175 | 3407 | 2274 | 530 | 17 | {"0": 593, "1": 1133, "2": 1744, "3": 513, "4": 17} | 0.9032644050518609 |
| `v560-train-seed1` | 4000 | 7.2500% | 0.9275 | 3710 | 716 | 70 | 0 | {"0": 290, "1": 2994, "2": 646, "3": 70, "4": 0} | 0.7835591849238112 |
| `v560-train-seed2` | 4000 | 12.5750% | 0.87425 | 3497 | 1817 | 180 | 2 | {"0": 503, "1": 1680, "2": 1637, "3": 178, "4": 2} | 0.9937649219292555 |

归一化的数值健康度（训练 run；离线重算的 `std(G)` 范围与运行器记录的 `max|Gnorm|`、EMA 基线 `b` 的范围）：

| run | min std(G) | max std(G) | max abs(Gnorm) | b 范围 | 退化占比 | 按 episode 标准化的条数 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v560-train-seed0` | 0.0 | 0.473851830943911 | 23.122099812121693 | 0.49502487562189057 … 0.956751343240776 | 14.8250% | 3407 |
| `v560-train-seed1` | 0.0 | 0.4738489026466932 | 5626023.349211258 | 0.47618212038164776 … 0.9999998322545609 | 7.2500% | 3710 |
| `v560-train-seed2` | 0.0 | 0.473851830943911 | 1540.2537915957064 | 0.456246987964335 … 0.9993507663523297 | 12.5750% | 3497 |

- **需要点名的一处数值现象（不是判定，只是计数）**：§1 的退化回退式是 `(G−b)/(b(1−b)+1e-8)`。本次课程把非零回报率推到 0.85–0.93，`b` 末值随之逼近 1（最高 `0.99999983`），分母 `b(1−b)+1e-8` 趋于 `1e-8`，于是 `max|Gnorm|` 最大达到 **5,626,023**（seed1；seed2 为 1,540.25，seed0 为 23.12）。梯度按预注册 clip=1.0 截断，所以参数更新幅度受该 clip 约束；但**优势值本身没有被裁剪**——这是预注册 §1 回退式的直接后果，记录在这里供分析轮判断。

评测 run 的 `arm.curr` 计数器**不参与更新**（eval 不打 `learn`），其值保持初值（`episodes=0`、`b=0.5`、`updates=0`）；这里只登记它们的 `loaded_policy`，证明加载的就是本轮训练出的 checkpoint：

| run | gate | prefix 不匹配 | invalid | 载入的 checkpoint | ckpt sha256 | updates |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v560-eval-seed0` | True | 0 | 0 | `curr_seed0.pt` | `2d4f0bc720f24879…` | 0 |
| `v560-eval-seed1` | True | 0 | 0 | `curr_seed1.pt` | `bcce9774203e546f…` | 0 |
| `v560-eval-seed2` | True | 0 | 0 | `curr_seed2.pt` | `64c526738153ea48…` | 0 |

离线重算的退化判据（`std(G)<1e-8`）与运行器活计数在 **3.1/3.2** 与 **本节** 两处给出；两者独立产生（前者读 JSONL 逐行重算，后者是训练时的累加器）。

## 4. dev 评测（3 × 4 × 300 = 3,600 条，600 决策上限）

### 4.1 12 格

| 种子 | 窗口 | n | 均值 | 中位 | max | ≥75 | ≥150 | ≥300 | ≥600 | 满段 | distinct | 退化占比 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 11 | 300 | 69.7300 | 54 | 403 | 60 | 12 | 5 | 0 | 0 | 65 | 80.0000% |
| 0 | 12 | 300 | 100.7900 | 42.5000 | 371 | 137 | 73 | 15 | 0 | 0 | 109 | 54.3333% |
| 0 | 17 | 300 | 163.2200 | 167 | 445 | 238 | 153 | 6 | 0 | 0 | 121 | 20.6667% |
| 0 | 18 | 300 | 66.5467 | 64 | 436 | 27 | 4 | 3 | 0 | 0 | 55 | 91.0000% |
| 1 | 11 | 300 | 51.6767 | 38 | 239 | 38 | 13 | 0 | 0 | 0 | 41 | 87.3333% |
| 1 | 12 | 300 | 64.3233 | 29 | 253 | 126 | 25 | 0 | 0 | 0 | 44 | 58.0000% |
| 1 | 17 | 300 | 107.2467 | 83 | 262 | 197 | 90 | 0 | 0 | 0 | 66 | 34.3333% |
| 1 | 18 | 300 | 30.8067 | 28 | 207 | 4 | 2 | 0 | 0 | 0 | 13 | 98.6667% |
| 2 | 11 | 300 | 57.0000 | 57 | 57 | 0 | 0 | 0 | 0 | 0 | 1 | 100.0000% |
| 2 | 12 | 300 | 30.0000 | 30 | 30 | 0 | 0 | 0 | 0 | 0 | 1 | 100.0000% |
| 2 | 17 | 300 | 167.4033 | 159 | 265 | 300 | 282 | 0 | 0 | 0 | 53 | 0.0000% |
| 2 | 18 | 300 | 29.0000 | 29 | 29 | 0 | 0 | 0 | 0 | 0 | 1 | 100.0000% |

- **单值格（`distinct=1`，即该格的 300 条 episode 返回同一个 `return_decisions`）**：3/12——`seed2/w11`=57、`seed2/w12`=30、`seed2/w18`=29。这是策略在该窗口退化成确定性单点（不是采样噪声：300 次采样全同值），按预注册 §5「不能把 12 格 greedy 当独立样本」的口径，它们既不能算 12 个独立样本，也不能单独当作结论；此处只报数。

### 4.2 池化四项（+ 满段、退化）

| 量 | 值 |
| :---: | :---: |
| n | 3600 |
| 均值（P3 的被测量） | **78.1453** |
| 中位（P4） | **54** |
| Q1 / Q3 | 30 / 94 |
| min / max | 28 / 445 |
| 达到 75 决策 | 1127 = 31.3056% |
| 达到 150 决策（P2） | 654 = 18.1667% |
| 达到 300 决策（P1） | 29 = 0.8056% |
| 达到 600 决策 | 0 = 0.0000% |
| 满段（`survived`） | **0** |
| distinct 取值数 | 266 |
| 退化（`std(G)<1e-8`） | 2473 = 68.6944% |
| crossed 0/1/2/3/4 个 mark | {"0": 2473, "1": 473, "2": 625, "3": 29, "4": 0} |
| invalid | 0 |
| 尾部计数 | {"ge150": 654, "ge300": 29, "ge450": 0, "ge540": 0} |

### 4.3 逐种子 / 逐窗口

| 切分 | n | 均值 | 中位 | max | ≥75 | ≥150 | ≥300 | ≥300 率 | 满段 | 退化占比 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| seed 0 | 1200 | 100.0717 | 66 | 445 | 462 | 242 | 29 | 2.4167% | 0 | 61.5000% |
| seed 1 | 1200 | 63.5133 | 34 | 262 | 365 | 130 | 0 | 0.0000% | 0 | 69.5833% |
| seed 2 | 1200 | 70.8508 | 43.5000 | 265 | 300 | 282 | 0 | 0.0000% | 0 | 75.0000% |
| window 11 | 900 | 59.4689 | 57 | 403 | 98 | 25 | 5 | 0.5556% | 0 | 89.1111% |
| window 12 | 900 | 65.0378 | 30 | 371 | 263 | 98 | 15 | 1.6667% | 0 | 70.7778% |
| window 17 | 900 | 145.9567 | 152 | 445 | 735 | 525 | 6 | 0.6667% | 0 | 18.3333% |
| window 18 | 900 | 42.1178 | 29 | 436 | 31 | 6 | 3 | 0.3333% | 0 | 96.5556% |

## 5. 退化 / S-sparse（预注册 §2.2，本轮收紧到 50%）

| 切片 | n | 退化条数 | 退化占比 | 阈值 | 是否触发 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| dev 池化 | 3600 | 2473 | 68.6944% | > 50.0000% | **触发** |
| 训练流池化 | 12000 | 1386 | 11.5500% | > 50.0000% | 未触发 |

- dev 里退化占比 > 50% 的格数：9/12（`['seed0/w11', 'seed0/w12', 'seed0/w18', 'seed1/w11', 'seed1/w12', 'seed1/w18', 'seed2/w11', 'seed2/w12', 'seed2/w18']`）
- 判据：`std(G) < 1e-8 over the episode's own G (the runner's normalise_returns std, unbiased); with §1's reward this is exactly 'crossed no mark', i.e. return_decisions < 75`

## 6. 与基线、v5.3.0、v5.5.0 并排（**不做检验**）

| 臂 | n | 均值 | 中位 | max | ≥75 | ≥150 | ≥300 | ≥300 率 | 满段 600 | 退化占比 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| C-fair（零训练基线） | 1200 | 74.8575 | 54 | 486 | 396 | 104 | 15 | 1.2500% | 0 | — |
| v5.3.0 armA（密集奖励） | 3600 | 112.2333 | 92 | 527 | 2061 | 1105 | 18 | 0.5000% | 0 | — |
| v5.5.0 armA（阈值奖励 {300,600}） | 3600 | 93.4347 | 74 | 562 | 1797 | 582 | 49 | 1.3611% | 0 | 98.6389% |
| **v5.6.0 armA（课程阈值 {75,150,300,600}）** | 3600 | 78.1453 | 54 | 445 | 1127 | 654 | 29 | 0.8056% | 0 | 68.6944% |

三条参考行都是从它们**自己的原始 JSONL 重算**的（不是抄预注册里的数字）；v5.5.0 的退化占比用**它自己的**奖励（两个 mark）重算：

| 参考 | 文件 | n | 均值 | ≥300 率 | 满段 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| C-fair | `cfair_1200.jsonl` | 1200 | 74.8575 | 1.2500% | 0 |
| v5.3.0 armA | `eval_armA_seed0.jsonl`, `eval_armA_seed1.jsonl`, `eval_armA_seed2.jsonl` | 3600 | 112.2333 | 0.5000% | 0 |
| v5.5.0 armA | `eval_armA_seed0.jsonl`, `eval_armA_seed1.jsonl`, `eval_armA_seed2.jsonl` | 3600 | 93.4347 | 1.3611% | 0 |

- 预注册 §0/§2.2 记的参考值：C-fair 均值 74.8575 / ≥300 1.25% / 满段 0；v5.3.0 均值 112.2333 / ≥300 0.5%；v5.5.0 均值 93.4347 / ≥300 1.3611% / 退化 0.9864。重算值见上表。**不比较、不做检验**（本文件没有 p 值）。
- 基线四个阈值的达到率（预注册 §0 的 C-fair 分位）：75=33.0%，150=8.7%，300=1.25%，600=0；本轮从 `cfair_1200.jsonl` 重算得到 75=33.0000%，150=8.6667%，300=1.2500%，600=0。

## 7. 音频（AGENTS.md §9.3）

- 自审范围：`['/mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr']`（**只审本轮目录**；既有 audit JSON 未调用其 `main()`，mtime/sha256 已登记在 `other_rounds_audits_untouched`）
- `th08.cfg` 文件数 57，解码成功 57，60 字节 57，`muted` 57，**`audible` 0**，四字段全 0 的 57（全零 = True）
- 启动环境：`SDL_AUDIODRIVER=dummy`（exec.sh 与 runner 各设一次）、`DISPLAY` / `WAYLAND_DISPLAY` 均未设
- 每个私有 data 目录的 cfg 由 `tools/rl/v400_make_cfg.py --out` 生成、`--inspect` 四字段全 0 后才允许启动引擎（`build_private_data_dir` fail-closed）；每次启动前重建，所以引擎退出时改写的 cfg 不会泄漏到下一次

## 8. 偏差清单

| run | 运行器自报的偏差（`summary.json.deviations`） |
| --- | --- |
| `v560-train-seed0` | --decisions 600 overrides the frozen 300-decision segment |
| `v560-eval-seed0` | --decisions 600 overrides the frozen 300-decision segment |
| `v560-train-seed1` | --decisions 600 overrides the frozen 300-decision segment |
| `v560-eval-seed1` | --decisions 600 overrides the frozen 300-decision segment |
| `v560-train-seed2` | --decisions 600 overrides the frozen 300-decision segment |
| `v560-eval-seed2` | --decisions 600 overrides the frozen 300-decision segment |

除上表之外，本轮相对预注册的偏差：

1. **`--decisions 600`** 覆盖了 v4.3.2 冻结的 300 决策段——这是预注册 §1 的设计因子本身（本轮预算 600），不是事故；运行器把它记进 `deviations`。
2. **`--learner curr` 是新增的第 5 个学习器**（预注册 §1 要求的课程阈值集）；`frozen` 仍是默认，四条既有路径已由 §2.3 的 A/B 逐条证明不变（本轮首次把 `thresh` 也纳入 A/B，因为它在 v5.5.0 之后已成为既有路径）。
3. **未做的统计**：预注册 §2.1 写了「单侧 Fisher + CP95」，本轮**不执行**（任务口径：不做统计推断）。因此本文件不给 p 值，也不给 P1/P2/S-ok/S-fail 的判定，只给计数与阈值并排。
4. **保真门跑在 `--learner frozen` 上**（D3），与训练/评测用的 `curr` 不同；这是预注册 §2.2 S-fork 的口径（门只验证引擎与数据目录，不验证奖励）。
5. 训练与评测的窗口集不相交（train 13/14/15/16 vs dev 11/12/17/18），所以 train 与 dev 的数字不可互相替代。
6. **`tools/rl/__pycache__/v432_fork_arm.cpython-310.pyc` 被刷新**：离线自检与离线诊断都 `import` 了 runner，Python 会重写它旁边的字节码缓存。这是派生产物，不是源码改动（`tools/` 下除 runner 外没有其它文件被写）。
7. **并发轮次的写入（不是本轮）**：本轮运行期间同一个 worktree 里另有轮次在写 `Document/Update/Alpha/v5.5.0/evidence/THRESH/analysis.json`、`Document/Update/Alpha/v5.5.0/evidence/THRESH/ANALYSIS.md`、`Document/Update/Alpha/v5.7.0/PREREGISTRATION_CF600_001.md` 与 `.tmp_analysis_55/`。本轮的命令全部记录在 `commands.tsv`，其 argv 只落在 `tools/rl/v432_fork_arm.py`、`.tmp_v560_curr/**`、`Document/Update/Alpha/v5.6.0/**` 三处；`verify.out` 把这些并发写入单列并排除，不会把它们算成本轮的写。
8. **未做 git 操作**：本轮没有 `git add` / `git commit`；没有删除、移动或覆盖任何既有资产或既有证据；结束前按 `--data-dir` 过滤的本轮引擎进程数为 0（见 `verify.out`）。
9. **`curr` 的退化回退在高非零率下分母趋零**（详见 §3.3 的健康度表与那条说明）：这是预注册 §1 回退式的直接后果，本轮**没有**改公式，只把 `max|Gnorm|` 记录下来。

## 9. 落盘路径与 sha256

工作副本（`.tmp_v560_curr/`；发布时逐字节复制到 `evidence/CURR/`）：

| 文件 | bytes | sha256 |
| :---: | :---: | :---: |
| `train_seed0.jsonl` | 3485021 | `c56cc36f1415109d87acfe1675579b687c778c419b9b623a180ea1843ba51059` |
| `train_seed1.jsonl` | 3490775 | `d884222b66c491ff3d7897913027db11f00aeb960bf5e673b2a0d3f4688858bd` |
| `train_seed2.jsonl` | 3489378 | `0c4378de5276e74abf50a35ba409ede315951f375f8ea0444a3c6d2179e8d782` |
| `eval_armA_seed0.jsonl` | 1041068 | `c23ffd16656a6c61d7dd2710a169b4af68570a30e3800457512066598f4a97e6` |
| `eval_armA_seed1.jsonl` | 1041439 | `74ab83d7d65dde6bf43db99b1187c07623a270878d7cd56dfee9b8086d97c29d` |
| `eval_armA_seed2.jsonl` | 1041883 | `d039843026a48e790723457750896a9de789f7cfe5b6452e208e3c8f0d4a9a11` |
| `diagnostics.json` | 60393 | `d604db8673548bf6d5cac8b0b06486b2a56a233f71789596224c54dbc641813c` |
| `ab_compare.json` | 19599 | `7296582bd0fc147f796c9ac1b5e0f16e4220c205f327401af01ffeb0d4ddb6dc` |
| `preflight.json` | 2703 | `63ee5b3372856ebc13f6d188cef44fc8992f42549a4098cda2375b4c29dbb61c` |
| `selfcheck_curr.json` | 4535 | `557ee86b49851648bf9d86b10eb8b05f8867ac3b8288feaeef92cdc3aff66a01` |
| `diff_stats.json` | 3048 | `fa128a57c9a1f4cac6df9bba402430b4f2bd4929a8feb5e60d7cfc77536bd5fc` |
| `fidelity_v560.json` | 26569 | `73de1299dbf7cbf0a300cdaeae6a1d70df8dbb19abd5fb2896c326c9117bdc64` |
| `audio_cfg_audit_self.json` | 15179 | `2d46340830255a6b04ce341c010a8c1e18f222db1577021b6331060dbdf082e7` |
| `commands.tsv` | 7085 | `932bb0c381ccb52e30e4f15deb96ca61cb986cbdf9d562e1a8fdecdbe11b03c7` |
| `runner.diff` | 20562 | `e1a3321ccca576f46f92479aba2a4b599bc1bf54e2b17affa3a5699afa542a46` |

checkpoint（**留在 `.tmp_v560_curr/`**，按 AGENTS.md §8.2 属资产、不发布）：

| 文件 | bytes | sha256 |
| :---: | :---: | :---: |
| `curr_seed0.pt` | 34619 | `2d4f0bc720f248794987866cf67bbf9963bf3be2a9b9b60cfbb365330a950c9a` |
| `curr_seed1.pt` | 34619 | `bcce9774203e546f22bfb6a20a97202719ffe1bc1e3a77dd327bb1b4a8f0a04c` |
| `curr_seed2.pt` | 34619 | `64c526738153ea48e03d07bf2000463e91f936b438c926a0c6d92bb8f35c5cfe` |

只读参考（本轮**未改动**）：

| 文件 | sha256 |
| :---: | :---: |
| `/mnt/d/WorkShop/Touhou_RL/.tmp_v510_ladder/cfair_1200.jsonl` | `0f612abd620ef39759554d4a809de135d2e4ec070f3d1c12244d6cc5bf864632` |
| `/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v5.3.0/evidence/T20/eval_armA_seed0.jsonl` | `bec5a16428b2955ba14b469cae142aba89ab4e3a0cd05516f67df927a08c610c` |
| `/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v5.3.0/evidence/T20/eval_armA_seed1.jsonl` | `036fe651b1ae3c3caba4b8da3538747d8ee84db5a1aec4c6612c3c122b301a92` |
| `/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v5.3.0/evidence/T20/eval_armA_seed2.jsonl` | `757ce195d3ad998a78e3e2cf95c9531940ef47cf469b8c724e4da14d9a7a9dfd` |
| `/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v5.5.0/evidence/THRESH/eval_armA_seed0.jsonl` | `46125e731e7ed0d9075320fe14245ad6eac4b33cdf2b90cd64ccbba8dd86a205` |
| `/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v5.5.0/evidence/THRESH/eval_armA_seed1.jsonl` | `b627ddb1b4b192e17fe22abf30070e4e49716d6cfd8657a6d2b5403805a2dbd2` |
| `/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v5.5.0/evidence/THRESH/eval_armA_seed2.jsonl` | `496956631118c8f9a84927f8fd802d4c7f46f46aed016f6355d575f72cdfb927` |

运行的逐条日志：`.tmp_v560_curr/logs/log_*.out`；每个 run 的 `gate.json` / `summary.json` 在 `.tmp_v560_curr/work/runs/<tag>/`。

---

机器可读版本：`diagnostics.json`（schema `v560-curr-diagnostics/1`）与 `manifest.json`（schema `v560-curr-manifest/1`）。本文件由 `make_run_md.py` 从同一批数字渲染，未手工编辑。

## 10. 校验

`verify.py`（只读；只写 `.tmp_v560_curr/verify.out` 与已发布目录里的同名伴随文件）的检查项：

1. `manifest.json` 里每个 `published` 文件逐个重算 sha256；
2. 已发布目录里没有 manifest 之外的文件；
3. 以 `--data-dir` 过滤的本轮引擎进程数（必须 0）；
4. 任意 `th08-modern` 进程数（必须 0）；
5. 代码树（`tools/` `touhou_rl/` `tests/` `configs/`）里除 runner 与 `.pyc` 之外的新写入数（必须 0）；
6. 本轮起始时刻之后、允许路径（`.tmp_v560_curr/`、`Document/Update/Alpha/v5.6.0/`）之外的写入（必须 0）；
7. §8.2 的资产目录（`.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round1/2/3`、`/root/v400-data`、`/root/Touhou_RL/third_party`）里是否有新条目（必须 0）；
8. runner / 改前副本 / 引擎三者的 sha256 再确认，以及三个 ckpt 的 sha256；
9. 本文件 §9 的 sha256 表逐行与已发布文件对照。

它最后一次运行的输出随本目录发布为 `verify.out`（该文件每次运行都会重写自己，因此**不在** `manifest.json` 的 `published` 列表里，而在 `companions` 里；判据是它自己打印的 `VERDICT:` 行）。
