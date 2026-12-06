# v4.4.0 TERM-001 — 执行记录（RUN）

预注册（冻结）：[`PREREGISTRATION_TERM_001.md`](../../PREREGISTRATION_TERM_001.md)。
本轮**只改奖励**（`--learner terminal`，§2 逐字实现），以及为它加的那一个开关。
本文件里的每个数字都由 `.tmp_v440_term/make_run_md.py` 从原始产物生成，
**没有任何手抄数字**（仅预注册自身引用的冻结值以“预注册原文”标注）；
`analysis.json` / `ANALYSIS.md` 与 P1/P2、S-* 判定**不在本文件范围内**——
统计推断（Fisher/置换/置信区间）由独立分析代理完成，本文件只给原始计数与描述性统计。

生成时刻：2026-11-21T19:21:43+0800　·　运行器 sha256 `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b`（改动前 `d68bfb103b1579d1a8efbefad20873fe9b8b8aa7721d27bef12e8a82e916bd40`）。

---

## 0. 一句话状态

**D3 保真门 PASS（5/5，R24 18/18）**；**D4 确定性复算 PASS（主表 16/16，完整 18×8 144/144）**；**frozen/repair 双 A/B 60/60、60/60 逐条相同**；训练 3×4,000 与 dev 3×1,200 全部 valid（invalid=0 / 0）。

**原始计数（无检验）**：dev 池化成功 **161/3600**（0.044722 = 4.472%），池化均值 **89.3356**，中位数 46.0000。

整体判定（本文件只报门）：**全部门通过**。

---

## 1. 命令 / 退出码 / 墙钟

（每条都是 `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py …`，由
`.tmp_v440_term/exec.sh` 记录进 `commands.tsv`；A/B 的 before 侧走
`.tmp_v440_term/ab.sh` 的独立记录 `ab.tsv`（含运行器路径与 sha256）。
`SDL_AUDIODRIVER=dummy`、`DISPLAY`/`WAYLAND_DISPLAY` 未设。训练与评测的 3 个
种子是**并行**三个进程，各自 4 个 parked 父进程、各自的 `--tag` 与私有 data 目录。）

| 标签 | 退出码 | 墙钟 (s) | 命令 |
| --- | --- | --- | --- |
| `d3-fidelity` | 0 | 4.470 | `--mode fidelity --seeds 12 --learner frozen --work-dir .tmp_v440_term/work --out .tmp_v440_term/fidelity_v440.json --tag v440-fidelity` |
| `d4-constants-train` | 0 | 17.207 | `--learner frozen --mode constant --sweep-constants --episodes 1 --seeds 13,14,15,16 --work-dir .tmp_v440_term/work --out .tmp_v440_term/d4_constants_train.jsonl --tag v440-d4-constants-train` |
| `d4-constants-dev` | 0 | 17.943 | `--learner frozen --mode constant --sweep-constants --episodes 1 --seeds 11,12,17,18 --work-dir .tmp_v440_term/work --out .tmp_v440_term/d4_constants_dev.jsonl --tag v440-d4-constants-dev` |
| `smoke-terminal-train` | 0 | 9.963 | `--learner terminal --mode train --seeds 13 --policy-seed 0 --episodes 8 --decisions 300 --work-dir .tmp_v440_term/work --out .tmp_v440_term/smoke_train_terminal.jsonl --ckpt .tmp_v440_term/smoke_terminal.pt --tag v440-smoke-train` |
| `train-seed2` | 0 | 1568.600 | `--learner terminal --mode train --seeds 13,14,15,16 --policy-seed 2 --episodes 4000 --decisions 300 --work-dir .tmp_v440_term/work --out .tmp_v440_term/train_seed2.jsonl --ckpt .tmp_v440_term/term_seed2.pt --tag v440-train-seed2` |
| `train-seed0` | 0 | 1673.046 | `--learner terminal --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 4000 --decisions 300 --work-dir .tmp_v440_term/work --out .tmp_v440_term/train_seed0.jsonl --ckpt .tmp_v440_term/term_seed0.pt --tag v440-train-seed0` |
| `train-seed1` | 0 | 1748.508 | `--learner terminal --mode train --seeds 13,14,15,16 --policy-seed 1 --episodes 4000 --decisions 300 --work-dir .tmp_v440_term/work --out .tmp_v440_term/train_seed1.jsonl --ckpt .tmp_v440_term/term_seed1.pt --tag v440-train-seed1` |
| `eval-seed2` | 0 | 248.201 | `--learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 2 --episodes 1200 --decisions 300 --load-policy .tmp_v440_term/term_seed2.pt --work-dir .tmp_v440_term/work --out .tmp_v440_term/eval_armA_seed2.jsonl --tag v440-eval-seed2` |
| `eval-seed0` | 0 | 298.491 | `--learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 0 --episodes 1200 --decisions 300 --load-policy .tmp_v440_term/term_seed0.pt --work-dir .tmp_v440_term/work --out .tmp_v440_term/eval_armA_seed0.jsonl --tag v440-eval-seed0` |
| `eval-seed1` | 0 | 330.180 | `--learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 1 --episodes 1200 --decisions 300 --load-policy .tmp_v440_term/term_seed1.pt --work-dir .tmp_v440_term/work --out .tmp_v440_term/eval_armA_seed1.jsonl --tag v440-eval-seed1` |
| `d3-fidelity-default` | 0 | 5.177 | `--mode fidelity --seeds 12 --work-dir .tmp_v440_term/work --out .tmp_v440_term/fidelity_default_learner.json --tag v440-fidelity-default` |

| A/B 标签 | 运行器 | 退出码 | 墙钟 (s) | 运行器 sha256（前 16） | 命令 |
| --- | --- | --- | --- | --- | --- |
| `ab-before-frozen` | `.tmp_v440_term/before_run/v432_fork_arm.py` | 0 | 24.751 | `d68bfb103b1579d1…` | `--learner frozen --mode train --seeds 13,14 --policy-seed 0 --episodes 60 --decisions 300 --work-dir .tmp_v440_term/work --out .tmp_v440_term/ab/ab_before_frozen.jsonl --ckpt .tmp_v440_term/ab/ab_before_frozen.pt --tag v440-ab-frozen` |
| `ab-after-frozen` | `tools/rl/v432_fork_arm.py` | 0 | 22.747 | `ae43ec9c63fdf03a…` | `--learner frozen --mode train --seeds 13,14 --policy-seed 0 --episodes 60 --decisions 300 --work-dir .tmp_v440_term/work --out .tmp_v440_term/ab/ab_after_frozen.jsonl --ckpt .tmp_v440_term/ab/ab_after_frozen.pt --tag v440-ab-frozen` |
| `ab-before-repair` | `.tmp_v440_term/before_run/v432_fork_arm.py` | 0 | 22.497 | `d68bfb103b1579d1…` | `--learner repair --mode train --seeds 13,14 --policy-seed 0 --episodes 60 --decisions 300 --work-dir .tmp_v440_term/work --out .tmp_v440_term/ab/ab_before_repair.jsonl --ckpt .tmp_v440_term/ab/ab_before_repair.pt --tag v440-ab-repair` |
| `ab-after-repair` | `tools/rl/v432_fork_arm.py` | 0 | 21.531 | `ae43ec9c63fdf03a…` | `--learner repair --mode train --seeds 13,14 --policy-seed 0 --episodes 60 --decisions 300 --work-dir .tmp_v440_term/work --out .tmp_v440_term/ab/ab_after_repair.jsonl --ckpt .tmp_v440_term/ab/ab_after_repair.pt --tag v440-ab-repair` |

合计墙钟（`commands.tsv` 全部命令之和，含并行重复计）：**5921.786 s**；A/B 四跑之和 **91.526 s**。

### 1.1 真实端到端墙钟

| 段 | 墙钟 |
| --- | --- |
| D3 保真门（单次） | 3.726 s |
| D4 两批 sweep | 35.150 s |
| 训练 3 种子（并行） | 1748.508 s |
| dev 评测 3 种子（并行） | 330.180 s |

---

## 2. D3 保真门（§1 五条，`--mode fidelity --seeds 12`）

`gate all_pass=True`，`error=None`，PARK 原文 `OK park=1 template=1 pid=538 frame=8663`，
前缀校验点 `2165` / 不符 `0`。

| 断言 | passed | 要求 |
| --- | --- | --- |
| `1_hello_role_shadow` | True | §2.1 HELLO replies role=shadow |
| `3_prefix_2165_checkpoints` | True | §2.3 walking to frame 8663 matches the S1c recording at all 2165 checkpoints |
| `2_debug_threads_1` | True | §2.2 DEBUG replies threads=1, before and after PARK |
| `5_park_frame_8663` | True | §2.5 PARK replies OK park=1 … frame=8663 |
| `4_r24_18_constants` | True | §2.4 the 18 constant candidates reproduce R24's first_death_offset 18/18 |

R24 的 18 个恒定动作 `first_death_offset`：
`[195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520, 391, 304]`
= 参考 `[195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520, 391, 304]` ⇒ **18/18**。

完整 JSON：`/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/fidelity_v440.json`。

---

## 3. D4 确定性复算（冻结路径 vs v4.3.2 `constants.json`）

命令：`--learner frozen --mode constant --sweep-constants --episodes 1`
（train 4 窗 + dev 4 窗，各一次 PARK 内跑完 18 个候选）。
对照基准：`/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v4.3.2/evidence/FORK/constants.json` 的 144 格。

| cand | window | return_decisions | frames | first_death_offset | 逐位相同 |
| --- | --- | --- | --- | --- | --- |
| 12 | 13 | 37 → 37 | 76 → 76 | 75 → 75 | yes |
| 12 | 14 | 217 → 217 | 436 → 436 | 435 → 435 | yes |
| 12 | 15 | 275 → 275 | 552 → 552 | 551 → 551 | yes |
| 12 | 16 | 216 → 216 | 433 → 433 | 432 → 432 | yes |
| 12 | 11 | 258 → 258 | 517 → 517 | 516 → 516 | yes |
| 12 | 12 | 180 → 180 | 362 → 362 | 361 → 361 | yes |
| 12 | 17 | 221 → 221 | 443 → 443 | 442 → 442 | yes |
| 12 | 18 | 30 → 30 | 61 → 61 | 60 → 60 | yes |
| 15 | 13 | 52 → 52 | 106 → 106 | 105 → 105 | yes |
| 15 | 14 | 242 → 242 | 485 → 485 | 484 → 484 | yes |
| 15 | 15 | 33 → 33 | 68 → 68 | 67 → 67 | yes |
| 15 | 16 | 204 → 204 | 409 → 409 | 408 → 408 | yes |
| 15 | 11 | 272 → 272 | 545 → 545 | 544 → 544 | yes |
| 15 | 12 | 260 → 260 | 521 → 521 | 520 → 520 | yes |
| 15 | 17 | 45 → 45 | 91 → 91 | 90 → 90 | yes |
| 15 | 18 | 257 → 257 | 516 → 516 | 515 → 515 | yes |

主表：**16/16** 逐位相同；完整 18×8 表（附赠，成本为零）：**144/144** 逐位相同，差异格 `[]`。

> 这一条同时是「**`--learner frozen` 与改前逐字节等价**」的环境侧证明：144 格
> 全部由本轮改动后的 runner 在**真实引擎**上重跑得出，与改动前产出的
> `constants.json` 逐位相同。dev 72 格（18 候选 × 4 dev 窗）池化均值 111.4722（v4.3.2 同格 111.4722），与预注册 §1 记的「池均值 111.47」在两位小数上一致。

---

## 4. 双 A/B（要求 1 的直接证明：`frozen` 与 `repair` 逐条不变）

把改动前的文件原样复制到 `.tmp_v440_term/before_run/v432_fork_arm.py`
（这个深度让它的 `REPO = Path(__file__).resolve().parents[2]` 仍指向仓库根，
因此加载的是**同一套** `v431_arm_a.Policy`/`build_features`），然后**同一条命令**
跑两次：`--mode train --seeds 13,14 --policy-seed 0 --episodes 60 --decisions 300`，
两侧共用同一个 `--tag`（同一批私有 data 目录），唯一变量是那个文件。
同时备份了 `.tmp_v440_term/v432_fork_arm.before.py`（与 `before_run/` 里的逐字节相同）。

| learner | 比较条数 | 整条相同（忽略计时+引擎 pid） | 三元组相同 | 权重张量同 | 权重最大差 | ckpt 载荷逐字节同 | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| frozen | 60 | **60/60** | 60/60 | 4/4 | 0.0000 | True | **PASS** |
| repair | 60 | **60/60** | 60/60 | 4/4 | 0.0000 | True | **PASS** |

* 忽略字段：`['wall_s', 'spawn_ms']`（墙钟/往返耗时）；
* 不归一化任何 pid 时整条相同的只有 **0/60（frozen）**、**0/60（repair）** —— 差别**只有一个字段**：`spawn_reply`，`{'spawn_reply': 60}`（frozen）、`{'spawn_reply': 60}`（repair），因为里面嵌着**引擎进程 pid**（`OK spawned=1 pid=… handle=… template=…`），任何两次进程启动都不同；
* 把 pid 归一化成 `pid=<engine pid>` 后整条相同：**60/60（frozen）**、**60/60（repair）** —— 除 pid 外没有别的差异；`handle`/`template`/`terminal`/`quit_reply` 全在比较范围内；
* `.pt` 容器的 sha256 不同**不代表权重不同**：`torch.save` 把输出文件名写进每个 zip
  条目的名字（`ab_before_*/data/0` vs `ab_after_*/data/0`），10 字节的容器大小差异
  正好是 `before`/`after` 的名称长度差；所以逐条载荷比较才是内容比较——
  两个 learner 的 10 个载荷条目（pickle + 4 个张量 + 版本/字节序元数据）**全部逐字节相同**，
  权重张量最大差 0.0；
* `DONE` 行的统计也逐字段相同（`done_equal`）。

---

## 5. `--learner terminal` 的数学（§2 逐字实现）

| 项 | 实现 | 代码位置 |
| --- | --- | --- |
| 逐决策奖励 | `r_t = 0`（所有决策都不给） | `terminal_rewards()` |
| 终局奖励 | `r_T = 1` **当且仅当**走满 300 决策（满段成功）；死亡那条 episode 全 0 | `terminal_rewards()` |
| returns-to-go | `G_t = Σγ^(k−t)·r_k`，γ=0.99 ⇒ 成功时 `G_t = γ^(T−t)`、失败时 `G_t = 0` | `returns_to_go()`（**复用**） |
| 归一化（主路径） | `(G_t − mean(G)) / (std(G) + 1e-08)`，`std` 无偏（`correction=1`） | `normalise_returns()`（**复用**） |
| 归一化（退化路径） | 当该 episode 的 `std < 1e-08` 时改用 `(G_t − b) / (b(1−b) + 1e-8)`，`b` = 最近 200 episode 成功率的 EMA | `normalise_returns_ema()` / `ema_baseline()` |
| EMA 参数 | span=200、α=2/(200+1)=0.009950248756218905、初值 b₀=0.5；**先读后用**（b 覆盖本条之前的 episode） | `TERM_EMA_*` |
| 熵 | `Categorical(logits).entropy()` 在**做决策时**取，逐 episode 取均值，β=0.01 | `make_arm.decide` / `learn_terminal` |
| 损失 | `−(mean(logp_t · Gnorm_t)) − β·mean(H(π_t))` | `learn_terminal()` |
| 优化 | Adam lr=0.003，clip_grad_norm=1.0 —— **与 repair 相同** | `learn_terminal()` |
| baseline | **无 EMA reward baseline**（`baseline` 保持 0，从不读取） | `learn_terminal()` |
| 退化判定阈值 | `std < 1e-8`（§2 note 的 `std` 为 0 的退化情形） | `TERM_DEGENERATE_STD` |

**为什么退化集合恰好等于失败集合（这是一个结构事实，不是统计结论）**：按 §2 的
`r_T = 1 iff 满段成功`，成功 episode 的 `G_t = γ^(T−t)` 在 300 个 t 上**各不相同**
⇒ `std > 0`；失败 episode 的 `r ≡ 0` ⇒ `G_t ≡ 0` ⇒ `std = 0`。所以
`std < 1e-8` ⇔ 该 episode 失败。§3.3 的 S-degenerate 计数因此被这一奖励定义**决定**，
本文件按任务要求**只报计数、不下结论**；两种读法都给出（§8）。

离线算术自检（不启引擎）：`82 项全部通过 / 失败 0 项 ⇒ **PASS**`（`.tmp_v440_term/test_terminal_math.py`，`terminal_math_selfcheck.json`）。它把
`terminal_rewards` 的成功/失败/末决策死亡/长度越界、`returns_to_go` 与闭式
`γ^(T−t)`、`normalise_returns` 与手算 ddof=1、`normalise_returns_ema` 与手算
`(G−b)/(b(1−b)+1e-8)`、EMA 递推与 `0.5(1−α)^k`、以及**真实反传**下的损失/梯度
逐项比对；同时证明 frozen 的训练更新仍复现 v4.3.2 的公式（同一 episode 手算相同）。

### 5.1 训练时这些量的实测范围（运行器内计数，逐种子）

| 策略种子 | successes | failures | 退化（EMA 路径）条数 | 逐 episode 标准化条数 | EMA b 最小 | EMA b 末值 | std(G) 最小 | std(G) 最大 | Gnorm 绝对值最大 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 274 | 3726 | 3726 | 274 | 0.002902 | 0.042515 | 0.000000 | 0.258542 | 2.6418 |
| 1 | 325 | 3675 | 3675 | 325 | 0.015966 | 0.091749 | 0.000000 | 0.258542 | 2.6418 |
| 2 | 312 | 3688 | 3688 | 312 | 0.000014 | 0.098163 | 0.000000 | 0.258542 | 2.6418 |

（`episodes_standardised` 就是成功 episode 的条数，`退化条数`＋`标准化条数`＝4,000；这两列与 §8 的离线重算逐种子完全一致。）

---

## 6. 训练（`--learner terminal`，3 策略种子 × 4,000 episode × 300 决策）

| 策略种子 | n | invalid | success | 成功率 | 均值 | 中位数 | Q1 | Q3 | min | max | distinct return | 最频 return |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 4000 | 0 | **274** | 6.850% | 153.1050 | 145.0000 | 84.0000 | 214.0000 | 29.0 | 300.0 | 272 | 300.0×274 |
| 1 | 4000 | 0 | **325** | 8.125% | 162.4205 | 165.0000 | 92.0000 | 226.0000 | 29.0 | 300.0 | 272 | 300.0×325 |
| 2 | 4000 | 0 | **312** | 7.800% | 144.9125 | 109.0000 | 84.0000 | 214.0000 | 31.0 | 300.0 | 269 | 300.0×312 |

三种子池化：n=12000，success=911（7.592%），均值 153.4793，中位数 142.0000，distinct 272。

`success` 与 `return_decisions == 300` 是同一个集合（自检字段 `success_flags_agree` = [True, True, True]）。

### 6.1 训练曲线（每 500 episode 的成功数与均值）

| 策略种子 | episodes | n | success | 成功率 | 均值 | 中位数 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1-500 | 500 | 29 | 5.800% | 146.3660 | 139.5000 |
| 0 | 501-1000 | 500 | 12 | 2.400% | 162.8380 | 173.0000 |
| 0 | 1001-1500 | 500 | 27 | 5.400% | 168.6840 | 174.0000 |
| 0 | 1501-2000 | 500 | 40 | 8.000% | 145.9100 | 136.0000 |
| 0 | 2001-2500 | 500 | 59 | 11.800% | 167.7880 | 165.0000 |
| 0 | 2501-3000 | 500 | 27 | 5.400% | 138.3540 | 126.0000 |
| 0 | 3001-3500 | 500 | 61 | 12.200% | 167.5360 | 162.0000 |
| 0 | 3501-4000 | 500 | 19 | 3.800% | 127.3640 | 115.0000 |
| 1 | 1-500 | 500 | 35 | 7.000% | 148.6320 | 135.0000 |
| 1 | 501-1000 | 500 | 42 | 8.400% | 164.9260 | 174.0000 |
| 1 | 1001-1500 | 500 | 29 | 5.800% | 160.5820 | 168.0000 |
| 1 | 1501-2000 | 500 | 58 | 11.600% | 178.0020 | 176.0000 |
| 1 | 2001-2500 | 500 | 59 | 11.800% | 164.6440 | 156.5000 |
| 1 | 2501-3000 | 500 | 44 | 8.800% | 170.8540 | 173.5000 |
| 1 | 3001-3500 | 500 | 16 | 3.200% | 138.7320 | 132.0000 |
| 1 | 3501-4000 | 500 | 42 | 8.400% | 172.9920 | 172.5000 |
| 2 | 1-500 | 500 | 54 | 10.800% | 165.5180 | 168.0000 |
| 2 | 501-1000 | 500 | 44 | 8.800% | 176.1480 | 176.0000 |
| 2 | 1001-1500 | 500 | 36 | 7.200% | 177.7280 | 176.0000 |
| 2 | 1501-2000 | 500 | 34 | 6.800% | 126.5320 | 89.0000 |
| 2 | 2001-2500 | 500 | 0 | 0.000% | 89.4080 | 89.0000 |
| 2 | 2501-3000 | 500 | 2 | 0.400% | 74.8160 | 72.0000 |
| 2 | 3001-3500 | 500 | 66 | 13.200% | 173.3360 | 173.0000 |
| 2 | 3501-4000 | 500 | 76 | 15.200% | 175.8140 | 175.5000 |

三种子按块汇总（每块 1,500 条）：

| episodes | n | success | 成功率 | 均值（三种子块均值） | 各种子 success |
| --- | --- | --- | --- | --- | --- |
| 1-500 | 1500 | 118 | 7.867% | 153.5053 | [29, 35, 54] |
| 501-1000 | 1500 | 98 | 6.533% | 167.9707 | [12, 42, 44] |
| 1001-1500 | 1500 | 92 | 6.133% | 168.9980 | [27, 29, 36] |
| 1501-2000 | 1500 | 132 | 8.800% | 150.1480 | [40, 58, 34] |
| 2001-2500 | 1500 | 118 | 7.867% | 140.6133 | [59, 59, 0] |
| 2501-3000 | 1500 | 73 | 4.867% | 128.0080 | [27, 44, 2] |
| 3001-3500 | 1500 | 143 | 9.533% | 159.8680 | [61, 16, 66] |
| 3501-4000 | 1500 | 137 | 9.133% | 158.7233 | [19, 42, 76] |

### 6.2 每 train 窗口（每窗 1,000 条）

| 策略种子 | 窗口 | n | success | 均值 | 中位数 |
| --- | --- | --- | --- | --- | --- |
| 0 | 13 | 1000 | 37 | 116.7130 | 69.0000 |
| 0 | 14 | 1000 | 68 | 162.7010 | 150.0000 |
| 0 | 15 | 1000 | 57 | 136.2320 | 110.0000 |
| 0 | 16 | 1000 | 112 | 196.7740 | 197.0000 |
| 1 | 13 | 1000 | 38 | 128.8660 | 102.5000 |
| 1 | 14 | 1000 | 103 | 173.2330 | 164.5000 |
| 1 | 15 | 1000 | 71 | 141.7360 | 112.0000 |
| 1 | 16 | 1000 | 113 | 205.8470 | 205.0000 |
| 2 | 13 | 1000 | 45 | 117.7470 | 89.0000 |
| 2 | 14 | 1000 | 103 | 160.7590 | 146.0000 |
| 2 | 15 | 1000 | 67 | 129.5530 | 89.0000 |
| 2 | 16 | 1000 | 97 | 171.5910 | 194.0000 |

---

## 7. dev 评测（`--learner terminal`，3 种子 × 4 dev 窗口 × 300 = 1,200/种子）

### 7.1 每 (种子, 窗口)：300 条的成功数 / 均值 / 中位数 / distinct

| 种子 | 窗口 | n | success | 成功率 | 均值 | 中位数 | Q1 | Q3 | min | max | distinct | 最频 | std<1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 11 | 300 | **4** | 1.333% | 85.7033 | 71.0000 | 35.0000 | 108.0000 | 31.0 | 300.0 | 90 | 33.0×34 | 296 |
| 0 | 12 | 300 | **24** | 8.000% | 121.2167 | 88.0000 | 30.0000 | 179.0000 | 29.0 | 300.0 | 92 | 29.0×62 | 276 |
| 0 | 17 | 300 | **19** | 6.333% | 104.2033 | 55.0000 | 44.0000 | 156.0000 | 35.0 | 300.0 | 94 | 44.0×25 | 281 |
| 0 | 18 | 300 | **6** | 2.000% | 52.4667 | 32.0000 | 31.0000 | 35.0000 | 29.0 | 300.0 | 47 | 31.0×87 | 294 |
| 1 | 11 | 300 | **6** | 2.000% | 72.3133 | 45.0000 | 41.0000 | 60.0000 | 31.0 | 300.0 | 66 | 45.0×46 | 294 |
| 1 | 12 | 300 | **23** | 7.667% | 121.6900 | 99.0000 | 32.0000 | 172.5000 | 29.0 | 300.0 | 92 | 30.0×27 | 277 |
| 1 | 17 | 300 | **37** | 12.333% | 170.1900 | 186.5000 | 76.0000 | 242.0000 | 38.0 | 300.0 | 105 | 300.0×37 | 263 |
| 1 | 18 | 300 | **11** | 3.667% | 55.4167 | 33.0000 | 31.0000 | 39.0000 | 28.0 | 300.0 | 43 | 32.0×53 | 289 |
| 2 | 11 | 300 | **5** | 1.667% | 57.4100 | 45.0000 | 43.0000 | 50.0000 | 32.0 | 300.0 | 47 | 43.0×31 | 295 |
| 2 | 12 | 300 | **9** | 3.000% | 75.7100 | 43.0000 | 31.7500 | 95.2500 | 29.0 | 300.0 | 96 | 31.0×36 | 291 |
| 2 | 17 | 300 | **15** | 5.000% | 111.8400 | 64.0000 | 45.0000 | 180.0000 | 33.0 | 300.0 | 133 | 300.0×15 | 285 |
| 2 | 18 | 300 | **2** | 0.667% | 43.8667 | 35.0000 | 31.0000 | 41.0000 | 29.0 | 300.0 | 46 | 30.0×45 | 298 |

### 7.2 每策略种子（1,200 条）

| 策略种子 | n | invalid | success | 成功率 | 均值 | 中位数 | Q1 | Q3 | min | max | distinct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1200 | 0 | **53** | 4.417% | 90.8975 | 53.0000 | 33.0000 | 111.0000 | 29.0 | 300.0 | 196 |
| 1 | 1200 | 0 | **77** | 6.417% | 104.9025 | 56.5000 | 35.0000 | 168.0000 | 28.0 | 300.0 | 203 |
| 2 | 1200 | 0 | **31** | 2.583% | 72.2067 | 44.0000 | 35.0000 | 64.0000 | 29.0 | 300.0 | 180 |

### 7.3 每 dev 窗口（3 种子合并，900 条）

| dev 窗口 | n | success | 成功率 | 均值 | 中位数 | distinct |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | 900 | **15** | 1.667% | 71.8089 | 45.0000 | 147 |
| 12 | 900 | **56** | 6.222% | 106.2056 | 85.0000 | 183 |
| 17 | 900 | **71** | 7.889% | 128.7444 | 78.0000 | 202 |
| 18 | 900 | **19** | 2.111% | 50.5833 | 33.0000 | 95 |

### 7.4 池化（3,600 条）

| n | invalid | success | 成功率 | 均值 | 中位数 | Q1 | Q3 | min | max | distinct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3600 | 0 | **161** | 4.472% | 89.3356 | 46.0000 | 34.0000 | 109.0000 | 28.0 | 300.0 | 264 |

---

## 8. 退化计数（§3.3 S-degenerate，**只报计数，不下结论**）

读法 A（任务的字面口径：**该 episode** 的 `std(G) < 1e-8`）：

| 策略种子 | n | std<1e-8 的 episode | 占比 | 运行器内计数（交叉核对） | 是否超过 §3.3 的 10% 阈值 |
| --- | --- | --- | --- | --- | --- |
| 0 | 4000 | **3726** | 93.150% | 3726 | True |
| 1 | 4000 | **3675** | 91.875% | 3675 | True |
| 2 | 4000 | **3688** | 92.200% | 3688 | True |

离线重算与运行器内计数**逐种子一致**：True。四种子的合计：**11089/12000**。

读法 B（§2 note 的字面措辞「某**批** episode 里全部成功或全部失败」：整块同标签）：

| 策略种子 | 块数（每块 500 条） | 整块同标签的块数 | 这些块里的 episode 数 | 块范围个数 |
| --- | --- | --- | --- | --- |
| 0 | 8 | 0 | 0 | 0 |
| 1 | 8 | 0 | 0 | 0 |
| 2 | 8 | 1 | 500 | 1 |

三种子合并后的同一读法：1/24 块整块同标签，500 条 episode 落在这些块里，块范围 `['10001-10500']`。

> 两种读法都列出来，因为 §2 的表格写的是「逐 episode 标准化」，而 §2 的注解写的是
> 「某批 episode 里全部成功或全部失败」。判定留给分析代理。

---

## 9. 与参照臂的原始计数并排（**不做检验**）

| 参照臂 | n | success | 成功率 | 均值 | 中位数 |
| --- | --- | --- | --- | --- | --- |
| `C-fair`（v4.3.2） | 1200 | 14 | 1.167% | 72.2875 | 53.0000 |
| 可部署恒定动作（cand 12，144 格） | 144 | 0 | 0.000% | 172.25（dev 4 窗均） | — |
| v4.3.2 `frozen`（dev 3,600） | 3600 | 0 | 0.000% | 132.8008 | 143.0000 |
| v4.3.3 `repair`（dev 3,600） | 3600 | 145 | 4.028% | 75.1022 | 43.0000 |
| **v4.4.0 `terminal`（dev 3,600）** | 3600 | **161** | **4.472%** | **89.3356** | **46.0000** |

> 预注册 §1 的冻结引用是 `C-fair` **14/1,200（1.167%）** 与可部署恒定动作 **0/144**；上表把它们各自的原始文件重算了一遍（`C-fair` 来自 `v4.3.2/evidence/FORK/eval_cfair.jsonl` 的 1,200 条；恒定动作来自 `constants.json` 的 144 格），v4.3.2 `frozen` 与 v4.3.3 `repair` 两行也是从各自 evidence 里的 3×1,200 条 JSONL 重算的。**不做 Fisher/置换/区间**。

> 「均值」这一列在 v4.3.2 之后已**不可比**（v4.3.2 的均值是存活决策数，本轮 `return_decisions` 仍是存活决策数、口径相同，但策略不同）；
> 列在这里只是为了并排原始计数，不是比较结论。

### 9.1 dev 的形态（纯计数）

* 有成功的 dev 窗口：**4/4** → `[(11, 15), (12, 56), (17, 71), (18, 19)]`；
* 有成功的策略种子：**3/3** → `[(0, 53), (1, 77), (2, 31)]`；
* （以上只是两个计数的并排，P1 的稳健性判定属于分析代理。）

---

## 10. 音频与进程合规（AGENTS.md §9.3）

| 项 | 值 |
| --- | --- |
| 私有 data 目录的 `th08.cfg` | 每次启动引擎前由 `v400_make_cfg.py --out` 重新生成、`--inspect` 四字段全 0（runner 内 fail-closed，不静音就拒绝启动） |
| 启动环境 | `SDL_AUDIODRIVER=dummy`；`DISPLAY`/`WAYLAND_DISPLAY` 未设（`exec.sh`/`ab.sh` 与 runner 双重处理） |
| 本轮自己的 cfg 审计 | `th08.cfg` **39 个**：muted **39** / audible **0**；四字节全 0：**39/39**；尺寸错误 0 个 |
| 审计脚本 | `.tmp_v440_term/audit_audio_self.py`（复用 `v431_audio_cfg_audit.py::decode` 的同一套字节偏移，**不调用其 `main()`**，因此 `v4.3.1/evidence/R14/audio_cfg_audit.json` 未被覆盖） |
| `/root/v400-data/game` | 只读、未写（runner 只从它 symlink `th08.dat`/`thbgm.dat`，`th08.cfg` 一律新生成） |

### 10.1 进程收尾（`pgrep -c th08-modern`）

**本轮的口径必须说清楚**：这台机器上同时有**另一个代理**的 v4.5.0 CF 采集在跑
（`--data-dir` 全部落在 `.tmp_v450_cf/**`，目录名会随它的进度变化），所以全局
`pgrep -c th08-modern` **不是 0**，而那些进程**不是本轮的**、也不允许碰。
本轮可验证的等价断言是：

```
pgrep -af th08-modern | grep -c '\.tmp_v440_term'   # 必须为 0
pgrep -af th08-modern | grep -v '\.tmp_v440_term'   # 另一个代理的，不要动
```

生成本文件时（一次独立快照）：`th08-modern_total=7`、`th08-modern_mine=0`；`.tmp_v440_term/final_status.txt` 是另一时刻的快照，数字随别人的进度变化，
但 `th08-modern_mine` 在两次里都是 **0**。

另一个代理的引擎进程（本轮**未触碰**）：

```
122150 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/data/prod-s1-eg/w11 --rl-control 0,1 --rl-role shadow
122176 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/data/prod-s1-eg/w11 --rl-control 0,1 --rl-role shadow
122782 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/data/prod-s1-eg/w12 --rl-control 0,1 --rl-role shadow
122802 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/data/prod-s1-eg/w12 --rl-control 0,1 --rl-role shadow
123918 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/data/prod-s1-eg/w17 --rl-control 0,1 --rl-role shadow
123954 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/data/prod-s1-eg/w17 --rl-control 0,1 --rl-role shadow
124890 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/data/prod-s1-eg/w17 --rl-control 0,1 --rl-role shadow
```

> 没有用 `pkill -f`；每个命令只由 runner 自己 SPAWN/QUIT 子进程，
> 并在 `finally` 里关闭全部 parked 父进程。

---

## 11. runner 改动（`tools/rl/v432_fork_arm.py`）

该文件是**未跟踪的新文件**，没有 `git diff` 基线；用改动前后的副本做
`git diff --no-index`（人类可读版：`.tmp_v440_term/v432_fork_arm.diff`）。

| 项 | 值 |
| --- | --- |
| 改动前 sha256 | `d68bfb103b1579d1a8efbefad20873fe9b8b8aa7721d27bef12e8a82e916bd40` |
| 改动后 sha256 | `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b` |
| 副本（可审计） | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/v432_fork_arm.before.py`、`/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/before_run/v432_fork_arm.py`（**可执行的那份**，`REPO=parents[2]` 必须指向仓库根）、`/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/v432_fork_arm.after.py` |
| 完整 diff | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/v432_fork_arm.diff` |
| diffstat | **249 insertions(+), 11 deletions(-)** |

改动内容（全部围绕唯一新开关 `--learner terminal`，默认仍是 `frozen`）：

1. `LEARNERS = ("frozen", "repair", "terminal")`；`--learner` 的 `choices`
   与 help 文本各多一项；
2. 新常量 `TERMINAL_SUCCESS_REWARD / TERM_EMA_SPAN=200 / TERM_EMA_ALPHA=2/201 /
   TERM_EMA_INIT=0.5 / TERM_DEGENERATE_STD=1e-8`；
3. 新纯函数 `terminal_rewards()` / `ema_baseline()` / `normalise_returns_ema()`
   （只被 terminal 使用；`returns_to_go` / `normalise_returns` **原样复用**）；
4. `learner_config()` 多一个 `terminal` 分支（自描述，写进每个 `summary.json`）；
5. `make_arm()` 里新增 `learn_terminal()` 并把选择改成三分支；`decide()` 里
   存 entropies 的条件从 `learner == "repair"` 变成
   `learner in ("repair", "terminal")`（**对 repair 是同一条件**）；
6. 每个 terminal `summary.json` 多一个 `arm.terminal` 计数器块（frozen/repair 的
   summary **不加**，保持原形）；`run_episode()` **一行未改**。

**没有改动**：观测 `build_features`、模型 `Policy(106,64)`、18 候选、每决策 2 帧、
300 决策上限、窗口切分、保真门、`run_episode` 的奖励构造与死亡判定、
frozen 的 REINFORCE 块、repair 的全部算术、Adam/clip。frozen 与 repair 的等价性
由三件事共同证明：§4 的**双 A/B**（各 60/60 条 + 权重逐字节相同）、§3 的 **D4**
（144 格逐位相同）、§5 的离线自检（frozen/repair 的损失与手算公式相同）。

---

## 12. 落盘文件与 sha256

`Document/Update/Alpha/v4.4.0/evidence/TERM/` 下的正式证据（源文件在 `.tmp_v440_term/`）：

| 文件 | 来源 | sha256 |
| --- | --- | --- |
| `ab.sh` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/ab.sh` | `427363cdc8c4aaac2877c975a6073381761afb80871a1bfe14a16382c08aee2f` |
| `ab.tsv` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/ab.tsv` | `2e2991634697560eacce15f4654b432e4bf32306923a71be3c92929fd52d8d70` |
| `ab_compare.json` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/ab_compare.json` | `e0602338e327c39f2a02161508221c5cd517d3f98bf0ee836df89ed77a3ed4a1` |
| `audio_cfg_audit_self.json` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/audio_cfg_audit_self.json` | `64f4981534d4f2f63c1efbb4cdcbe34b0f7462135d82e8028724644df0b7ac42` |
| `audit_audio_self.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/audit_audio_self.py` | `94b65f9428badc6d4eed174cdba5f439a7f1b61b68862e3978e01307a1cf877a` |
| `commands.tsv` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/commands.tsv` | `6cd21d5678caf0b58ad4952cadd7b763ca57d21b345a6b2a0806d3b3c355f106` |
| `compare_ab.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/compare_ab.py` | `592148df247812e4ebc53d3cf72d8a5f6fd777e820278eabe935e1b7d6b43470` |
| `d4_compare.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/d4_compare.py` | `d7e05c72741fda335806262cd2765ba23ed890abb5f18341f73966e9e94ba324` |
| `d4_constants_compare.json` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/d4_constants_compare.json` | `9fbc4932bf0b5eae1c14d8d21332bf4ca12d7eee2da484e89354c18f3f14cec0` |
| `d4_constants_dev.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/d4_constants_dev.jsonl` | `4ce34133629204269aa06545d97c959ac31018c5b0bd2ba7d0888fb61aeaee92` |
| `d4_constants_train.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/d4_constants_train.jsonl` | `b6582c87f13749c093cf3c0ff181ff32ebd7b6730c7457347030bd62d7fd2ca7` |
| `diagnostics.json` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/diagnostics.json` | `92c27fb83816bff11dcbe90c154c8a915b6b028868acf009f52e09412c115323` |
| `diagnostics.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/diagnostics.py` | `2b862087b07cd5cc5a49535834767979629957c6cb91cc0af655a3200c092e50` |
| `eval_armA_seed0.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/eval_armA_seed0.jsonl` | `29fb6c654b60d3bdd0437034142a7dd274fd60a9d87c4ae2af27a7d1168bd537` |
| `eval_armA_seed1.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/eval_armA_seed1.jsonl` | `33afeac2dc68d9f5c4b02a447c563df0b86850343fda1196ce3236eab62ee432` |
| `eval_armA_seed2.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/eval_armA_seed2.jsonl` | `5177829ce467a1a961d4f84049aabc9edf9d10d2b08549039d4eca37cb3135c7` |
| `exec.sh` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/exec.sh` | `99b82ab441fe1696977661186e6236fc29ab87a038b0d02c9b4c794b882d0a55` |
| `fidelity_v440.json` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/fidelity_v440.json` | `97f314c82716bee31b6fb98bab5ce6304cc87a440f6ef6d64d032158eb6fe018` |
| `final_report_data.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/final_report_data.py` | `dfc28d8e507b24c69ef410c419e7a1a0ae2467ca6636192f4bfe470273f8c4e2` |
| `final_status.txt` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/final_status.txt` | `d6ba3ce8b623fed17558836cf206fd9d00b11c2c115a39e66ae3ce0cd0fa85a0` |
| `footprint.sh` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/footprint.sh` | `a7ca43774fd4573c75f096c1756babc16e7ae73b71339a63e2d3ce7e17e74098` |
| `footprint.txt` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/footprint.txt` | `e7fdaf4e53e43fa8be1e69aef794e2b420c7663d193fd0837d8ab49b5b1568a7` |
| `inspect_ab_diffs.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/inspect_ab_diffs.py` | `f13e1a0ba14cdbc7c0b2dd8ee18fe98cc5ab2b19eab7826984db8025cd4e1ad0` |
| `inspect_pt.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/inspect_pt.py` | `e51ee803eafde6b97a2f9904a8658cb48f2fe9d9b3512ed5eb32ba2a6abcad9e` |
| `make_run_md.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/make_run_md.py` | `c92d143c023d423b9720886f984ff535ebf29197a0998c4cbd0d84737410bc2f` |
| `mtime_check.sh` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/mtime_check.sh` | `efdb5186bbc57966fea86b0db3413153f8bb08a9c47ba2cfa994660807b8cd51` |
| `probe.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/probe.py` | `e36947ab0ec06d74d440659636ec6f000ff5a9be728158da75a94e7b00cf772e` |
| `publish.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/publish.py` | `2d7c2a9ae8b8852786709908c3458ef86d85804273b7cc9c02c3b782be73c86b` |
| `run_eval_all.sh` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/run_eval_all.sh` | `ea1803c26087d385b9c559989d828f27d55dbd965ca7b19effb3d296c7850b89` |
| `run_train_all.sh` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/run_train_all.sh` | `4c3cfbb1115894cce21a09aecd33692172ae656d5d0b6dd3a393b19844adf666` |
| `show_train.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/show_train.py` | `3982f1758ef547d78a1cb246bd6a937daf7b13640d40390c294094d9f545ea5c` |
| `status.sh` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/status.sh` | `2b7932d06127ab5e1a9ecf571f468a85da225d0e908bc67c94f1c23ad1a9e29d` |
| `terminal_math_selfcheck.json` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/terminal_math_selfcheck.json` | `90cbf8ccceb77f1a57aae4807e600b76cda70c3a24e53a1ccdad85b5e40b4209` |
| `test_terminal_math.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/test_terminal_math.py` | `3ab0f00c4d0fa645b14ab97a5c2825989fa7328cc5be3b338a406f4d4906a8b7` |
| `train_seed0.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/train_seed0.jsonl` | `a6054ce0484b07965151ba0501799bbfd32d94204dbca7e622604e1c725a15ac` |
| `train_seed1.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/train_seed1.jsonl` | `4b7cec428828ccaffd7bddb6c8ba8385593280f85d7ddb139a1d0512f8a68196` |
| `train_seed2.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/train_seed2.jsonl` | `a6c046047620fbc8582414cae0420144ae12400acda39dc50694cf56bc0cd963` |
| `v432_fork_arm.after.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/v432_fork_arm.after.py` | `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b` |
| `v432_fork_arm.before.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/v432_fork_arm.before.py` | `d68bfb103b1579d1a8efbefad20873fe9b8b8aa7721d27bef12e8a82e916bd40` |
| `v432_fork_arm.diff` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/v432_fork_arm.diff` | `a78a3c927222f26bfbd856878392f5b62dd224b7256506b9a7d4813b78207d44` |
| `verify_run_md.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/verify_run_md.py` | `0a7be71982442f12c3da1f40bc9deb6bb3a9ff3a85e0c92086fd5248a00a4bec` |

checkpoint（**留在 `.tmp_v440_term/`，不进 `Document/`**，登记 sha256 备查）：

| 路径 | sha256 |
| --- | --- |
| `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed0.pt` | `45915385dc6ea6bc1db3d66f8ab64817f2c34f7a016e09cce72b78a8a84ce195` |
| `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed1.pt` | `5ddace76a5d3791c366308424694905b38cdeb5c3bd0b5a98700ba161436a191` |
| `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed2.pt` | `dd2b54c5d751062d0917e0fcb9c3d16c935ae26caac74843ee64494d6eabf8c4` |
| `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/smoke_terminal.pt` | `bf75da690c58e66715d93e23d85637a78c68af13415fab07d779d513fe828520` |
| `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/ab/ab_before_frozen.pt` | `eb785708af20335d80a298d713b2949ea17ba2ffd6bfa457299b161d23c91dcf` |
| `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/ab/ab_after_frozen.pt` | `62845cbfca135c740612ebf3b6e756c3df5937b20285265ce349306c6ad9d4ec` |
| `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/ab/ab_before_repair.pt` | `bdd41aecbb7c98003d915196bdeeec8d39f0c2d92b40bf0255d67662907fcc7f` |
| `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/ab/ab_after_repair.pt` | `6c8d8b1f0498bda6a8113527530dfb44e74886c0dc18022380adc71b2e5d0942` |

---

## 13. 偏差清单（判据的一部分）

1. **`--work-dir` 指到 `.tmp_v440_term/work`**（默认值是 `.tmp_v432_arm`）。
   原因：本轮允许写的目录是 `.tmp_v440_term/**`，把日志/私有 data 目录/
   `gate.json` 全部收在自己的目录里，避免污染 v4.3.2/v4.3.3 的产物。**不影响**
   任何 episode 数值（data 目录内容与以前一致：`th08.cfg` 每次重新生成，其余从
   同一个 `/root/v400-data` 源复制/symlink）。
2. **改动前的可执行副本放在 `.tmp_v440_term/before_run/`，不是任务书字面的
   `.tmp_v440_term/v432_fork_arm.before.py`**。原因：runner 用
   `REPO = Path(__file__).resolve().parents[2]` 定位仓库根，放在 `.tmp_v440_term/`
   正下方会让 `REPO` 变成 `/mnt/d/WorkShop`，`import touhou_rl` 与
   `tools/rl/v431_arm_a.py` 都找不到，**before 侧根本无法运行**。
   任务书点名的那份仍然存在（`.tmp_v440_term/v432_fork_arm.before.py`，与
   `before_run/` 里的**逐字节相同**，sha256 见表），只是不作为可执行入口。
3. **D3 的 `--learner` 显式写成 `frozen`**（默认也是它）；D4 同样显式 `frozen`。
4. **A/B 的 60 episode 命令是 `--mode train --seeds 13,14 --policy-seed 0`**
   （与 v4.3.3 同一口径：60 条训练 episode 会更新 60 次权重，比 eval 60 条
   多一层「算术相同」的证明）。两侧共用同一个 `--tag`，所以 `runs/<tag>/summary.json`
   被后跑的一侧覆盖；**证据用的是 JSONL 逐条记录与 checkpoint 载荷**，不是那份 summary。
5. **退化计数的两种读法都报**（§8）。任务书要求的是「该 episode 的 std<1e-8」，
   本轮按这个口径实现并计数；因为 §2 的奖励定义使「std=0 ⇔ 失败」成为恒等式，
   同时把 §2 note 措辞的「整批同标签」口径也数出来，供分析代理判断，**不给结论**。
6. **`pgrep -c th08-modern` 全局不为 0**，因为另一个代理的 v4.5.0 CF 采集同时在跑
   （`.tmp_v450_cf/...`，见 §10.1）。本轮可验证的断言是「属于 `.tmp_v440_term/` 的
   引擎进程数 = 0」，并给出归属清单；**没有**对别人的进程做任何操作。
7. **本轮没有做的事**：`analysis.json` / `ANALYSIS.md` / P1 / P2 / S-fork /
   S-degenerate / S-no-signal / S-2x 的**判定**——按任务书「不做统计推断」，
   留给独立分析代理。本轮只产出原始计数与描述性统计。
8. **`--mode eval` 的 `--episodes 1200` 是总条数**（4 窗 × 300），不是每窗 1,200；
   每 (种子, 窗口) 恰好 300 条。

---

## 14. 合规自检

* 未改 `Document/Update/Alpha/v4.3.1|v4.3.2|v4.3.3/**`、任何预注册、
  `touhou_rl/**`、`/root/Touhou_RL/third_party/**`；
* 未 `git add` / `commit`；未删除/移动/覆盖 `.tmp_v400_d1`、`.tmp_v410_s1c`、
  `.tmp_v410_wp05_round*`、`.tmp_v410_wp05_round3`、`/root/v400-data`、既有 checkpoint、
  引擎二进制、既有 evidence JSON；
* 引擎 sha256 由 runner 每次启动前校验 = `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`
  （`check_engine_binary`，不符即拒跑）；
* 未 `pkill -f`；每个命令只由 runner 自己 SPAWN/QUIT 子进程；
* 没有编造/补数：所有表格来自 `commands.tsv`、`ab.tsv`、`work/runs/*/summary.json`、
  `*.jsonl` 与上列 JSON。

### 14.1 本轮**实际写过**的全部路径（可复核）

```
tools/rl/v432_fork_arm.py                  （唯一被修改的既有代码文件）
tools/rl/__pycache__/v432_fork_arm*.pyc     （python -m py_compile 的副产物，已忽略）
.tmp_v440_term/**                           （本轮全部运行产物、日志、私有 data 目录）
Document/Update/Alpha/v4.4.0/evidence/TERM/**（本轮正式证据）
```

实测（`.tmp_v440_term/footprint.sh` → `footprint.txt`，随证据发布）：

```
now: 2026-11-21T11:20:23Z  (2026-11-21T19:20:23+0800)
=== 1. files under tools/ touched in the last 6 hours (this round's only tools/ write):
tools/rl/v432_fork_arm.py
tools/rl/v450_cf_label.py   <- 另一个代理（v4.5.0 CF），不是本轮写的
tools/rl/__pycache__/v432_fork_arm.cpython-310.pyc
tools/rl/__pycache__/v450_cf_label.cpython-310.pyc
tools/rl/__pycache__/v450_cf_label.cpython-312.pyc
=== 3. frozen trees: anything newer than this round's start?
0
(0 = untouched by this round; mtimes of representative files:)
2026-11-21 12:39:52.997323500 +0800  Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json
2026-11-21 14:41:25.000000000 +0800  Document/Update/Alpha/v4.3.2/evidence/FORK/constants.json
2026-11-21 15:26:28.509750500 +0800  Document/Update/Alpha/v4.3.3/evidence/REPAIR/RUN.md
2026-11-21 18:33:39.976296500 +0800  Document/Update/Alpha/v4.4.0/PREREGISTRATION_TERM_001.md
=== 4. engine processes: mine vs other agents'
th08-modern_total=14  th08-modern_mine=0
dirty entries in the whole repo: 3998
dirty entries inside v4.3.1/2/3 + touhou_rl: 179
```

**关于 `git status` 的既有脏状态**：整个仓库有 3998 条 dirty 条目（其中 v4.3.1/2/3 + `touhou_rl` 里 179 条），**不是本轮造成的**——这些文件的 mtime 全部早于本轮开始，而且抽样 `git diff` 显示整文件 `-` / `+` 成对出现，是**行尾（CRLF↔LF）**级别
的差异，`Document/Dialogs/**` 的 `D` 也是既有状态。本轮**没有** `git add`/`commit`，
也没有改动这些路径（只读访问）。
