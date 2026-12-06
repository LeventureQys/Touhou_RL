# v5.5.0 / THRESH-001 —— 阈值导向奖励：600 决策预算下的训练与评测（原始数据）

- 生成：`.tmp_v550_th/make_run_md.py`（**离线**：只读本轮 JSONL/JSON，不启动引擎，不重算策略）
- 预注册：`Document/Update/Alpha/v5.5.0/PREREGISTRATION_THRESH_001.md`（sha256 `d9978d1b1e59e58f…`）
- 本文件**不做统计推断**：没有检验、没有区间、没有 p 值。判据的阈值照抄预注册，本文只给出与阈值并排的**计数**；P1/P2/P3 与 S-sparse 的**判定**留给分析轮。

## 0. 摘要（只列计数）

| 项 | 本轮 armA（`--learner thresh`） | 预注册阈值 | 计数值 vs 阈值（非检验） |
| --- | ---: | ---: | --- |
| P1 池化 ≥300 决策率 | 49/3600 = 1.3611% | > 1.2500%（C-fair）/ > 0.5000%（v5.3.0） | > C-fair；> v5.3.0 |
| P2 池化平均存活决策 | 93.4347 | ≥ 74.8575 | ≥ 74.8575 |
| P3 满段 600 决策 | 0/3600 | 描述性 | 中位 74 |
| S-sparse 退化占比（`std(G)<1e-8`） | 3551/3600 = 98.6389% | > 80% | **触发** |

- 12 格 distinct 取值数：
  - seed 0：w11=74 / w12=80 / w17=30 / w18=93
  - seed 1：w11=43 / w12=70 / w17=47 / w18=63
  - seed 2：w11=101 / w12=150 / w17=143 / w18=40
- 单值格：0/12

## 1. 命令、退出码与墙钟

`commands.tsv` 原文即下表（`exec.sh` 的 `run()` 逐条记录）。

| label | exit | wall_s | started | finished |
| --- | ---: | ---: | --- | --- |
| `ab-before-frozen` | 0 | 25.417 | 2026-11-21T22:14:26+08:00 | 2026-11-21T22:14:52+08:00 |
| `ab-after-frozen` | 0 | 25.350 | 2026-11-21T22:14:52+08:00 | 2026-11-21T22:15:17+08:00 |
| `ab-before-repair` | 0 | 27.048 | 2026-11-21T22:15:17+08:00 | 2026-11-21T22:15:44+08:00 |
| `ab-after-repair` | 0 | 26.696 | 2026-11-21T22:15:44+08:00 | 2026-11-21T22:16:11+08:00 |
| `ab-before-terminal` | 0 | 29.799 | 2026-11-21T22:16:11+08:00 | 2026-11-21T22:16:41+08:00 |
| `ab-after-terminal` | 0 | 29.499 | 2026-11-21T22:16:41+08:00 | 2026-11-21T22:17:10+08:00 |
| `d3-fidelity` | 0 | 4.411 | 2026-11-21T22:17:16+08:00 | 2026-11-21T22:17:20+08:00 |
| `train-seed2` | 0 | 1436.456 | 2026-11-21T22:17:27+08:00 | 2026-11-21T22:41:23+08:00 |
| `train-seed0` | 0 | 1468.260 | 2026-11-21T22:17:27+08:00 | 2026-11-21T22:41:55+08:00 |
| `train-seed1` | 0 | 1481.001 | 2026-11-21T22:17:27+08:00 | 2026-11-21T22:42:08+08:00 |
| `eval-seed1` | 0 | 232.502 | 2026-11-21T22:42:22+08:00 | 2026-11-21T22:46:14+08:00 |
| `eval-seed0` | 0 | 246.554 | 2026-11-21T22:42:22+08:00 | 2026-11-21T22:46:28+08:00 |
| `eval-seed2` | 0 | 258.648 | 2026-11-21T22:42:22+08:00 | 2026-11-21T22:46:41+08:00 |

- 合计墙钟（逐条相加）：5291.6 s；非零退出码：0 条。

完整 argv：

```text
[ab-before-frozen] rc=0 wall=25.417s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/before_run/v432_fork_arm.py --learner frozen --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/ab/ab_before_frozen.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/ab/ab_before_frozen.pt --tag v550-ab-before-frozen
[ab-after-frozen] rc=0 wall=25.350s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner frozen --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/ab/ab_after_frozen.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/ab/ab_after_frozen.pt --tag v550-ab-after-frozen
[ab-before-repair] rc=0 wall=27.048s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/before_run/v432_fork_arm.py --learner repair --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/ab/ab_before_repair.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/ab/ab_before_repair.pt --tag v550-ab-before-repair
[ab-after-repair] rc=0 wall=26.696s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner repair --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/ab/ab_after_repair.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/ab/ab_after_repair.pt --tag v550-ab-after-repair
[ab-before-terminal] rc=0 wall=29.799s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/before_run/v432_fork_arm.py --learner terminal --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/ab/ab_before_terminal.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/ab/ab_before_terminal.pt --tag v550-ab-before-terminal
[ab-after-terminal] rc=0 wall=29.499s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner terminal --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/ab/ab_after_terminal.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/ab/ab_after_terminal.pt --tag v550-ab-after-terminal
[d3-fidelity] rc=0 wall=4.411s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --mode fidelity --seeds 12 --learner frozen --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/fidelity_v550.json --tag v550-fidelity
[train-seed2] rc=0 wall=1436.456s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner thresh --mode train --seeds 13,14,15,16 --policy-seed 2 --episodes 4000 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/train_seed2.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/thresh_seed2.pt --tag v550-train-seed2
[train-seed0] rc=0 wall=1468.260s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner thresh --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 4000 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/train_seed0.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/thresh_seed0.pt --tag v550-train-seed0
[train-seed1] rc=0 wall=1481.001s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner thresh --mode train --seeds 13,14,15,16 --policy-seed 1 --episodes 4000 --decisions 600 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/train_seed1.jsonl --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/thresh_seed1.pt --tag v550-train-seed1
[eval-seed1] rc=0 wall=232.502s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner thresh --mode eval --seeds 11,12,17,18 --policy-seed 1 --episodes 1200 --decisions 600 --load-policy /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/thresh_seed1.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/eval_armA_seed1.jsonl --tag v550-eval-seed1
[eval-seed0] rc=0 wall=246.554s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner thresh --mode eval --seeds 11,12,17,18 --policy-seed 0 --episodes 1200 --decisions 600 --load-policy /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/thresh_seed0.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/eval_armA_seed0.jsonl --tag v550-eval-seed0
[eval-seed2] rc=0 wall=258.648s
  /root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner thresh --mode eval --seeds 11,12,17,18 --policy-seed 2 --episodes 1200 --decisions 600 --load-policy /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/thresh_seed2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/eval_armA_seed2.jsonl --tag v550-eval-seed2
```

### 1.1 D3 保真门（`--mode fidelity --seeds 12 --learner frozen --decisions 600`）

| 断言 | passed |
| --- | --- |
| `1_hello_role_shadow` | **True** |
| `2_debug_threads_1` | **True** |
| `3_prefix_2165_checkpoints` | **True** |
| `4_r24_18_constants` | **True** |
| `5_park_frame_8663` | **True** |

- `all_pass` = **True**；断言 5 条全过；`verdict` = `PASS: §2.1-§2.5 hold on this binary and data dir`
- 前缀哈希：2165 个记录检查点，0 个不匹配；到达帧 8663
- §2.4 R24 的 18 个常量候选：18/18 匹配
- 门的数据目录 cfg：`muted_four_zero` = True，sha256 `cc062cfbf9fd2c14…`
- 引擎 sha256 `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`（`match` = True）
- 门自报偏差：`['--decisions 600 overrides the frozen 300-decision segment']`

## 2. runner 改动与三路径 A/B 等价性

### 2.1 改前 / 改后 sha256

| | 路径 | sha256 | 行数 |
| --- | --- | --- | ---: |
| 改前 | `.tmp_v550_th/before_run/v432_fork_arm.py` | `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b` | 1851 |
| 改后 | `tools/rl/v432_fork_arm.py` | `cf8d38a42ecff34b9c734dc7d3ef359b57e6998a876fde299e8c164c212342fa` | 2127 |

- 改前副本来源：`.tmp_v520_x/tools_before/v432_fork_arm.py`（上一轮留下、未改动的快照），复制后 sha256 = `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b`，与本轮动手**前**对 `tools/rl/v432_fork_arm.py` 实测的值（`ae43ec9c63fdf03a…`，也是 v5.3.0 发布记录里的值）一致：`True`
- 改后 `LEARNERS` = `['frozen', 'repair', 'terminal', 'thresh']`；默认仍是 `frozen`。

### 2.2 diff 摘要

- `12` 处变更（`difflib` opcode 级；`diff -u` 合并成 10 个 hunk），**+279 / −3** 行（新增为主 + 3 行 1:1 替换（不是删除功能））
- 被替换的 3 行原文（全表，未省略）：

```text
LEARNERS = ("frozen", "repair", "terminal")
        if learner in ("repair", "terminal"):
                             "300 decisions were walked)")
```

- 被触碰的冻结块：`none`（检查清单 ['def run_episode', 'def returns_to_go', 'def normalise_returns', 'def terminal_rewards', 'def normalise_returns_ema', 'def ema_baseline', 'def learn_frozen', 'def learn_repair', 'def learn_terminal', 'def summarise', 'class ForkParent', 'def build_private_data_dir']）
- 新增内容：`THRESH_*` 常量 8 个、`thresh_rewards()`、`learn_thresh()`（闭包）、`thresh_stats` / `thresh_ema_state`、`learner_config("thresh")` 分支、`make_arm` 的 entropy 采集与 dispatch 各加 `thresh`、`main` 里 gate 住的 `arm.thresh` 摘要字段、`--learner` 的 help 文本。
- **未改动**：`run_episode`、`returns_to_go`、`normalise_returns`、`terminal_rewards`、`normalise_returns_ema`、`ema_baseline`、`learn_frozen`、`learn_repair`、`learn_terminal`、`summarise`、`ForkParent`、`build_private_data_dir`、gate 与 §2.4 表。
- 全量 diff：`.tmp_v550_th/runner.diff`

### 2.3 A/B 等价性（同命令各 60 episode，`--decisions 600`）

命令（两侧逐字相同，只有被调用的**文件**不同）：

```text
--learner frozen --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600
--learner repair --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600
--learner terminal --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600
```

| learner | 记录逐条相同 | ckpt 张量 | ckpt 载荷字节 | `DONE` 行 | 判定 |
| --- | ---: | ---: | --- | --- | --- |
| `frozen` | **60/60** | 4/4（max\|Δ\|=0.0） | True | True | **PASS** |
| `repair` | **60/60** | 4/4（max\|Δ\|=0.0） | True | True | **PASS** |
| `terminal` | **60/60** | 4/4（max\|Δ\|=0.0） | True | True | **PASS** |

- 归一化口径：丢弃 `['wall_s', 'spawn_ms']`（两次进程启动必然不同、且不携带策略信息），把 SPAWN 回复里的引擎 pid 归一化为 `pid=<engine pid>`（不是丢弃：回复的其余每个字符仍逐字比对）。
- 未归一化时逐字段差异（诚实清单）：`{'spawn_reply': 60}`
- 总体判定：**PASS**（`ab_compare.json`）

### 2.4 新学习器的算术自检（离线，非引擎）

`64/64` 项通过（失败 0）→ **PASS**，文件 `selfcheck_thresh.json`。覆盖：每种 `walked` 的奖励向量/付费下标、`G_t` 闭式（`γ=0.99`）、`std(G)` 恰好在 `walked<300` 时为 0（0–600 全枚举）、退化回退式 `(G−b)/(b(1−b)+1e-8)`、以及 fail-closed 守卫（`--decisions<600`、空奖励、形状不符、超预算）。

## 3. 训练（`--learner thresh`，3 × 4,000 episode，600 决策）

### 3.1 每 500 episode（3 个策略种子池化，每块 1,500 条）

| episode 区间 | n | 均值 | 中位 | ≥300 | ≥300 率 | ≥600 | 满段 | 退化占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–499 | 1500 | 175.2993 | 175 | 124 | 8.2667% | 1 | 1 | 91.7333% |
| 500–999 | 1500 | 151.55 | 137 | 112 | 7.4667% | 0 | 0 | 92.5333% |
| 1000–1499 | 1500 | 150.9147 | 125 | 138 | 9.2% | 3 | 3 | 90.8% |
| 1500–1999 | 1500 | 152.8247 | 147 | 63 | 4.2% | 1 | 1 | 95.8% |
| 2000–2499 | 1500 | 162.8887 | 151 | 130 | 8.6667% | 1 | 1 | 91.3333% |
| 2500–2999 | 1500 | 158.2487 | 146 | 106 | 7.0667% | 7 | 7 | 92.9333% |
| 3000–3499 | 1500 | 132.7487 | 126 | 59 | 3.9333% | 0 | 0 | 96.0667% |
| 3500–3999 | 1500 | 173.65 | 164 | 179 | 11.9333% | 0 | 0 | 88.0667% |
| **总计** | 12000 | 157.2656 | 146 | 911 | 7.5917% | 13 | 13 | 92.4083% |

### 3.2 逐策略种子（训练流池化）

| policy_seed | n | 均值 | 中位 | ≥300 | ≥300 率 | ≥600 | 满段 | 退化占比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4000 | 158.8003 | 147 | 342 | 8.55% | 4 | 4 | 91.45% |
| 1 | 4000 | 159.4988 | 156 | 252 | 6.3% | 2 | 2 | 93.7% |
| 2 | 4000 | 153.4977 | 146 | 317 | 7.925% | 7 | 7 | 92.075% |

### 3.3 运行器自己记录的活计数（`summary.json` 的 `arm.thresh`）

| run | updates | 退化 episode 占比 | 非零回报率 | 跨 300 | 跨 600 | 0/1/2 个事件 | b 末值 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `v550-train-seed0` | 4000 | 91.45% | 0.0855 | 342 | 4 | 3658/338/4 | 0.001137 |
| `v550-train-seed1` | 4000 | 93.7% | 0.063 | 252 | 2 | 3748/250/2 | 0.094341 |
| `v550-train-seed2` | 4000 | 92.075% | 0.0793 | 317 | 7 | 3683/310/7 | 0.102778 |

评测 run 的 `arm.thresh` 计数器**不参与更新**（eval 不打 `learn`），其值保持初值；这里只登记它们的 `loaded_policy`，证明加载的就是本轮训练出的 checkpoint：

| run | gate | prefix 不匹配 | invalid | 载入的 checkpoint | ckpt sha256 |
| --- | --- | ---: | ---: | --- | --- |
| `v550-train-seed0` | True | 0 | 0 | `—` | `—` |
| `v550-eval-seed0` | True | 0 | 0 | `thresh_seed0.pt` | `b5132dfd422f9d337648b2a93b852a8255c65535dd021c97025c84232e19272c` |
| `v550-train-seed1` | True | 0 | 0 | `—` | `—` |
| `v550-eval-seed1` | True | 0 | 0 | `thresh_seed1.pt` | `8868b4ed39742d9d78e22b3ed9be7512af6416dde923082011e4ef86c31454a6` |
| `v550-train-seed2` | True | 0 | 0 | `—` | `—` |
| `v550-eval-seed2` | True | 0 | 0 | `thresh_seed2.pt` | `c186c73db7a1d6c0e4c432aea5d7931667661168ab4a79bc2665b964b5ee24e1` |

离线重算的退化判据（`std(G)<1e-8`）与运行器活计数在**.3.1/3.2**与**本表**两处给出；两者独立产生（前者读 JSONL 逐行重算，后者是训练时的累加器）。

## 4. dev 评测（3 × 4 × 300 = 3,600 条，600 决策上限）

### 4.1 12 格

| 种子 | 窗口 | n | 均值 | 中位 | max | ≥300 | ≥600 | 满段 | distinct | 退化占比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 11 | 300 | 100.2933 | 83 | 246 | 0 | 0 | 0 | 74 | 100% |
| 0 | 12 | 300 | 109.0467 | 99 | 245 | 0 | 0 | 0 | 80 | 100% |
| 0 | 17 | 300 | 50.1333 | 44 | 373 | 2 | 0 | 0 | 30 | 99.3333% |
| 0 | 18 | 300 | 109.3067 | 111.5 | 262 | 0 | 0 | 0 | 93 | 100% |
| 1 | 11 | 300 | 48.8433 | 36 | 313 | 1 | 0 | 0 | 43 | 99.6667% |
| 1 | 12 | 300 | 131.2833 | 140 | 308 | 4 | 0 | 0 | 70 | 98.6667% |
| 1 | 17 | 300 | 95.9067 | 79 | 426 | 1 | 0 | 0 | 47 | 99.6667% |
| 1 | 18 | 300 | 74.6833 | 41.5 | 315 | 1 | 0 | 0 | 63 | 99.6667% |
| 2 | 11 | 300 | 76.8067 | 56 | 333 | 2 | 0 | 0 | 101 | 99.3333% |
| 2 | 12 | 300 | 159.1333 | 127 | 562 | 22 | 0 | 0 | 150 | 92.6667% |
| 2 | 17 | 300 | 120.3533 | 73 | 391 | 11 | 0 | 0 | 143 | 96.3333% |
| 2 | 18 | 300 | 45.4267 | 32 | 399 | 5 | 0 | 0 | 40 | 98.3333% |

### 4.2 池化三项与满段

| 量 | 值 |
| --- | ---: |
| n | 3600 |
| 均值（P2 的被测量） | **93.4347** |
| 中位（P3） | 74 |
| Q1 / Q3 | 40 / 119 |
| min / max | 29 / 562 |
| 达到 300 决策（P1） | 49 = 1.3611% |
| 达到 600 决策 | 0 |
| 满段（`survived`） | **0** |
| distinct 取值数 | 296 |
| 退化（`std(G)<1e-8`） | 3551 = 98.6389% |
| invalid | 0 |
| 尾部计数 | {'ge360': 12, 'ge420': 3, 'ge480': 2, 'ge540': 1} |

### 4.3 逐种子 / 逐窗口

| 切分 | n | 均值 | 中位 | max | ≥300 | ≥300 率 | 满段 | 退化占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| seed 0 | 1200 | 92.195 | 84 | 373 | 2 | 0.1667% | 0 | 99.8333% |
| seed 1 | 1200 | 87.6792 | 55 | 426 | 7 | 0.5833% | 0 | 99.4167% |
| seed 2 | 1200 | 100.43 | 60.5 | 562 | 40 | 3.3333% | 0 | 96.6667% |
| window 11 | 900 | 75.3144 | 62.5 | 333 | 3 | 0.3333% | 0 | 99.6667% |
| window 12 | 900 | 133.1544 | 116 | 562 | 26 | 2.8889% | 0 | 97.1111% |
| window 17 | 900 | 88.7978 | 55 | 426 | 14 | 1.5556% | 0 | 98.4444% |
| window 18 | 900 | 76.4722 | 63 | 399 | 6 | 0.6667% | 0 | 99.3333% |

每格 distinct 取值数（S-collapse 口径的原料）：`{'seed0/w11': 74, 'seed0/w12': 80, 'seed0/w17': 30, 'seed0/w18': 93, 'seed1/w11': 43, 'seed1/w12': 70, 'seed1/w17': 47, 'seed1/w18': 63, 'seed2/w11': 101, 'seed2/w12': 150, 'seed2/w17': 143, 'seed2/w18': 40}`

## 5. 退化 / S-sparse（预注册 §2.2）

- 判据：`std(G) < 1e-8` 的 episode 占比 **> 80%**。
- dev 池化：**3551/3600 = 98.6389%**
- 训练流池化：11089/12000 = 92.4083%
- 逐格最高：100%（seed0/w11, seed0/w12, seed0/w18）
- 12 格里 ≥80% 的格数：12/12
- 结论（**只报数**）：S-sparse **触发**。退化在数学上等价于「一次阈值都没跨过」，也就是 `return_decisions < 300`；该等价性由 `selfcheck_thresh.json` 的 0–600 全枚举证明，并被本文件的离线重算逐行使用。

## 6. 与基线和 v5.3.0 并排（**不做检验**）

| 臂 | n | 均值 | 中位 | max | ≥300 | ≥300 率 | 满段 600 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C-fair（零训练基线） | 1200 | 74.8575 | 54 | 486 | 15 | 1.25% | 0 |
| v5.3.0 armA（密集奖励） | 3600 | 112.2333 | 92 | 527 | 18 | 0.5% | 0 |
| **v5.5.0 armA（阈值奖励）** | 3600 | **93.4347** | 74 | 562 | 49 | **1.3611%** | **0** |

- 两条参考行都是从它们**自己的原始 JSONL 重算**的（不是抄预注册里的数字）：

| 参考 | 文件 | n | 均值 | 中位 | ≥300 率 | 满段 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C-fair | `cfair_1200.jsonl` | 1200 | 74.8575 | 54 | 1.25% | 0 |
| v5.3.0 armA | `eval_armA_seed0.jsonl, eval_armA_seed1.jsonl, eval_armA_seed2.jsonl` | 3600 | 112.2333 | 92 | 0.5% | 0 |

- 预注册 §0 记的参考值：C-fair 均值 74.8575 / ≥300 1.25% / 满段 0；v5.3.0 均值 112.2333 / ≥300 0.5% / 满段 0。重算值见上表。**不比较、不做检验**（本文件没有 p 值）。

## 7. 音频（AGENTS.md §9.3）

- 自审范围：`['/mnt/d/WorkShop/Touhou_RL/.tmp_v550_th']`（**只审本轮目录**；既有 audit JSON 未调用其 `main()`，mtime/sha256 已登记在 `other_rounds_audits_untouched`）
- `th08.cfg` 文件数 49，解码成功 49，60 字节 49，`muted` 49，**`audible` 0**，四字段全 0 的 49（全零 = True）
- 启动环境：`SDL_AUDIODRIVER=dummy`（exec.sh 与 runner 各设一次）、`DISPLAY` / `WAYLAND_DISPLAY` 均未设
- 每个私有 data 目录的 cfg 由 `tools/rl/v400_make_cfg.py --out` 生成、`--inspect` 四字段全 0 后才允许启动引擎（`build_private_data_dir` fail-closed）；每次启动前重建，所以引擎退出时改写的 cfg 不会泄漏到下一次

## 8. 偏差清单

| run | 运行器自报的偏差（`summary.json.deviations`） |
| --- | --- |
| `v550-eval-seed0` | --decisions 600 overrides the frozen 300-decision segment |
| `v550-eval-seed1` | --decisions 600 overrides the frozen 300-decision segment |
| `v550-eval-seed2` | --decisions 600 overrides the frozen 300-decision segment |
| `v550-train-seed0` | --decisions 600 overrides the frozen 300-decision segment |
| `v550-train-seed1` | --decisions 600 overrides the frozen 300-decision segment |
| `v550-train-seed2` | --decisions 600 overrides the frozen 300-decision segment |

除上表之外，本轮相对预注册的偏差：

1. **`--decisions 600`** 覆盖了 v4.3.2 冻结的 300 决策段——这是预注册 §1 的设计因子本身（本轮预算 600），不是事故；运行器把它记进 `deviations`。
2. **`--learner thresh` 是新增的第 4 个学习器**（预注册 §1 要求的新奖励）；`frozen` 仍是默认，三条既有路径已由 §2.3 的 A/B 证明逐条不变。
3. **未做的统计**：预注册 §2.1 写了「单侧 Fisher + CP95」，本轮**不执行**（任务口径：不做统计推断）。因此本文件不给 p 值，也不给 P1/P2/S-ok/S-fail 的判定，只给计数与阈值并排。
4. **保真门跑在 `--learner frozen` 上**（D3），与训练/评测用的 `thresh` 不同；这是预注册 §2.2 S-fork 的口径（门只验证引擎与数据目录，不验证奖励）。
5. 训练与评测的窗口集不相交（train 13/14/15/16 vs dev 11/12/17/18），所以 train 与 dev 的数字不可互相替代。
6. **环境说明（不是本轮的偏差，但会污染 mtime 类检查）**：本轮运行期间，同一个 worktree 里有**另一个轮次在并发写** `Document/Update/Alpha/v5.3.0/README_INDEX.md`、`Document/Update/Alpha/v5.3.0/SUMMARY_FOR_DECISION.md`（22:42）与 `Document/Update/Alpha/v5.4.0/evidence/XL30/**`（22:16–22:30）。这些不是本轮的写入：本轮的命令全部记录在 `commands.tsv`，其路径只落在 `tools/rl/v432_fork_arm.py`、`.tmp_v550_th/**`、`Document/Update/Alpha/v5.5.0/**` 三处。`verify.sh` 因此把这两条目录单列为「并发轮次」并排除，同时单独检查代码树（`tools/`、`touhou_rl/`、`tests/`、`configs/`、`third_party/`）里除 runner 与其 `.pyc` 之外**没有**新写入，并用 v5.3.0 自己的 `manifest.json` 重算它的 14 个已发布文件（14/14 逐字节一致）。
7. **`tools/rl/__pycache__/v432_fork_arm.cpython-310.pyc` 被刷新**：离线自检与离线诊断都 `import` 了 runner，Python 会重写它旁边的字节码缓存。这是派生产物，不是源码改动（`tools/` 下除 runner 外没有其它文件被写）。

## 10. 校验

`verify.sh`（只读；只写 `.tmp_v550_th/verify.out`）的检查项：

1. `manifest.json` 里 26 个 `published` 文件逐个重算 sha256；
2. 本文件 §9 的 16 行 sha256 表逐行与已发布文件对照；
3. 以 `--data-dir` 过滤的本轮引擎进程数（必须 0）；
4. 任意 `th08-modern` 进程数（必须 0）；
5. 本轮起始时刻之后、允许路径之外的写入（并发轮次与 `.pyc` 单列排除）；
6. 代码树（`tools/` `touhou_rl/` `tests/` `configs/` `third_party/`）里除 runner 与 `.pyc` 之外的新写入数（必须 0）；
7. v5.3.0 / v5.4.0 各自 `manifest.json` 的已发布文件重算（v5.3.0 的 14 个全部早于本轮起始，可判；v5.4.0 的 20 个全部晚于本轮起始，只登记不判）；
8. §8.2 的资产目录（`.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round1/2/3`、`/root/v400-data`、`/root/Touhou_RL/third_party`）里是否有新条目（必须 0）；
9. runner / 改前副本 / 引擎三者的 sha256 再确认。

它最后一次运行的输出随本目录发布为 `verify.out`（该文件每次运行都会重写自己，因此**不在** `manifest.json` 的 `published` 列表里；判据是它自己打印的 `VERDICT:` 行）。

### 10.1 发布修订（诚实记录）

本目录不是一次写完的：最终化阶段重写了 manifest 三次，每次都只是把本轮**自己几分钟前刚创建**的文件换成修正版（从未覆盖任何本轮之前就存在的文件）：

1. 第一次：26 个文件 + `manifest.json`；随后发现 `verify.sh` 的 mtime 判据把上一轮 22:03–22:10 的证据误判成「新写入」，于是改判据。
2. 第二次（`--refresh`）：`RUN.md`、`make_run_md.py`、`publish.py`、`verify.sh` 换成修正版；`manifest.json` 记下替换前后的 sha256 与「它所取代的 manifest 的 sha256」。
3. 第三次（`--refresh`）：加入 `recheck.py`，并把 `verify.out` 作为**伴随文件**放进目录（不进 `published`、不进 manifest 的哈希表）。

`manifest.json` 的 `refreshed_in_place` 只记**最近一次**发布的替换（含替换前后sha256）；`supersedes_manifest_sha256` 与 `manifest_history` 是被它取代的manifest 的 sha256 链（从引入该字段的那一次起算）。上面三段叙述是完整的修订轨迹。`recheck.py` 在最后一次 `verify.sh` 之后只读地重算全部 `published` 条目并打印结论。

## 9. 落盘路径与 sha256

工作副本（`.tmp_v550_th/`；发布时逐字节复制到 `evidence/THRESH/`）：

| 文件 | bytes | sha256 |
| --- | ---: | --- |
| `train_seed0.jsonl` | 3488953 | `cf956b62583c8161681ccdc9c49e857830895656d62a94165180a6377044fa73` |
| `train_seed1.jsonl` | 3490804 | `7d17ca225a888a3fe2e7800be5dbdd42a37d4299dad3303a918ad6db9a3d9d01` |
| `train_seed2.jsonl` | 3488580 | `23e9b4c21ed49457f266b00df060dcbb1db7e3db3cfb408da8ed6a29adc20527` |
| `eval_armA_seed0.jsonl` | 1043652 | `46125e731e7ed0d9075320fe14245ad6eac4b33cdf2b90cd64ccbba8dd86a205` |
| `eval_armA_seed1.jsonl` | 1041483 | `b627ddb1b4b192e17fe22abf30070e4e49716d6cfd8657a6d2b5403805a2dbd2` |
| `eval_armA_seed2.jsonl` | 1041847 | `496956631118c8f9a84927f8fd802d4c7f46f46aed016f6355d575f72cdfb927` |
| `diagnostics.json` | 41485 | `235970dcad5f10268ab996a5adcc037f0de875aae75831c0392fe00fe907dcc5` |
| `audio_cfg_audit_self.json` | 13071 | `d3fc88b8d0c34324dba41ff13a63b9993569c00da5c521335558389bc3ec952c` |
| `ab_compare.json` | 14944 | `a49c9390bff1a11122985ee8a266e004cda6bce9fbf49d348827b61d02eec433` |
| `preflight.json` | 2657 | `9a891781733c7a2139f62040918733e96726e1aac1ab58f78c18599fab95cddd` |
| `selfcheck_thresh.json` | 8675 | `25e35970369b58e094af07a09513297934439ad531eb86ec54eba6d9dfc167fd` |
| `runner.diff` | 20465 | `e74591563b00426121b6e0c198803cfe1d43202212ec42c1569b5b2e1b3f2d14` |
| `fidelity_v550.json` | 26638 | `dc9272e700f2798a725e52a878a74bdeeb7bea9b8c3c4e2d5f4a294254fff8a4` |

checkpoint（**留在 `.tmp_v550_th/`**，按 AGENTS.md §8.2 属资产、不发布）：

| 文件 | bytes | sha256 |
| --- | ---: | --- |
| `thresh_seed0.pt` | 34639 | `b5132dfd422f9d337648b2a93b852a8255c65535dd021c97025c84232e19272c` |
| `thresh_seed1.pt` | 34639 | `8868b4ed39742d9d78e22b3ed9be7512af6416dde923082011e4ef86c31454a6` |
| `thresh_seed2.pt` | 34639 | `c186c73db7a1d6c0e4c432aea5d7931667661168ab4a79bc2665b964b5ee24e1` |

只读参考（本轮**未改动**）：

| 文件 | sha256 |
| --- | --- |
| `/mnt/d/WorkShop/Touhou_RL/.tmp_v510_ladder/cfair_1200.jsonl` | `0f612abd620ef39759554d4a809de135d2e4ec070f3d1c12244d6cc5bf864632` |
| `/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v5.3.0/evidence/T20/eval_armA_seed0.jsonl` | `bec5a16428b2955ba14b469cae142aba89ab4e3a0cd05516f67df927a08c610c` |
| `/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v5.3.0/evidence/T20/eval_armA_seed1.jsonl` | `036fe651b1ae3c3caba4b8da3538747d8ee84db5a1aec4c6612c3c122b301a92` |
| `/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v5.3.0/evidence/T20/eval_armA_seed2.jsonl` | `757ce195d3ad998a78e3e2cf95c9531940ef47cf469b8c724e4da14d9a7a9dfd` |

运行的逐条日志：`.tmp_v550_th/logs/log_*.out`；每个 run 的 `gate.json` / `summary.json` 在 `.tmp_v550_th/work/runs/<tag>/`。

---

机器可读版本：`diagnostics.json`（schema `v550-thresh-diagnostics/1`）与 `manifest.json`（schema `v550-thresh-manifest/1`）。本文件由 `make_run_md.py` 从同一批数字渲染，未手工编辑。
