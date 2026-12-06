# v4.3.3 REPAIR-001 — 执行记录（RUN）

预注册（冻结）：[`PREREGISTRATION_REPAIR_001.md`](../../PREREGISTRATION_REPAIR_001.md)。
本轮**只改学习器**（`--learner repair`，§2 逐字实现），以及为它加的那一个开关。
本文件里的每个数字都由 `.tmp_v433_repair/make_run_md.py` 从原始产物生成，
**没有任何手抄数字**；`analysis.json` / `ANALYSIS.md`（P1/P2/P3 与 §4.4 三条判定）
**不在本文件范围内**——统计推断由独立分析代理完成。

生成时刻：2026-11-21T15:25:17+0800　·　运行器 sha256 `d68bfb103b1579d1a8efbefad20873fe9b8b8aa7721d27bef12e8a82e916bd40`
（改动前 `44b1fad24720479e51c0c90bb2bb1d1400ba684ddea4455e2ae6fc46b73d195a`）。

---

## 0. 一句话状态

**D3 保真门 PASS（5/5，R24 18/18）**；**D4 确定性复算 PASS（主表 16/16，完整 18×8 144/144）**；**frozen 路径 A/B 逐条相同 60/60**；训练 3×4,000 与 dev 3×1,200 全部 valid、invalid=0。

---

## 1. 命令 / 退出码 / 墙钟

（每条都是 `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py …`，由
`.tmp_v433_repair/exec.sh` 记录；`SDL_AUDIODRIVER=dummy`、`DISPLAY`/`WAYLAND_DISPLAY`
未设。训练与评测的 3 个种子是**并行**三个进程，各自 4 个 parked 父进程、各自的
`--tag` 与私有 data 目录。）

| 标签 | 退出码 | 墙钟 (s) | 命令 |
| --- | ---: | ---: | --- |
| `d3-fidelity` | 0 | 4.309 | `--mode fidelity --seeds 12 --learner frozen --work-dir .tmp_v433_repair/work --out .tmp_v433_repair/fidelity_v433.json --tag v433-fidelity` |
| `smoke-repair-train` | 0 | 9.745 | `--learner repair --mode train --seeds 13 --policy-seed 0 --episodes 8 --decisions 300 --work-dir .tmp_v433_repair/work --out .tmp_v433_repair/smoke_train_repair.jsonl --ckpt .tmp_v433_repair/smoke_repair.pt --tag v433-smoke-train` |
| `smoke-repair-eval` | 0 | 8.658 | `--learner repair --mode eval --seeds 11 --policy-seed 0 --episodes 4 --decisions 300 --load-policy .tmp_v433_repair/smoke_repair.pt --work-dir .tmp_v433_repair/work --out .tmp_v433_repair/smoke_eval_repair.jsonl --tag v433-smoke-eval` |
| `d4-constants-train` | 0 | 17.677 | `--learner frozen --mode constant --sweep-constants --episodes 1 --seeds 13,14,15,16 --work-dir .tmp_v433_repair/work --out .tmp_v433_repair/d4_constants_train.jsonl --tag v433-d4-constants-train` |
| `d4-constants-dev` | 0 | 17.533 | `--learner frozen --mode constant --sweep-constants --episodes 1 --seeds 11,12,17,18 --work-dir .tmp_v433_repair/work --out .tmp_v433_repair/d4_constants_dev.jsonl --tag v433-d4-constants-dev` |
| `ab_before` | 0 | 29.869 | `.tmp_v433_repair/before_run/v432_fork_arm.py --mode train --seeds 13,14 --policy-seed 0 --episodes 60 --learner(default=frozen)` |
| `ab_after` | 0 | 30.426 | `tools/rl/v432_fork_arm.py --mode train --seeds 13,14 --policy-seed 0 --episodes 60 --learner(default=frozen)` |
| `train-seed0` | 0 | 674.915 | `--learner repair --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 4000 --decisions 300 --work-dir .tmp_v433_repair/work --out .tmp_v433_repair/train_seed0.jsonl --ckpt .tmp_v433_repair/armA_repair_seed0.pt --tag v433-train-seed0` |
| `train-seed1` | 0 | 902.122 | `--learner repair --mode train --seeds 13,14,15,16 --policy-seed 1 --episodes 4000 --decisions 300 --work-dir .tmp_v433_repair/work --out .tmp_v433_repair/train_seed1.jsonl --ckpt .tmp_v433_repair/armA_repair_seed1.pt --tag v433-train-seed1` |
| `train-seed2` | 0 | 955.094 | `--learner repair --mode train --seeds 13,14,15,16 --policy-seed 2 --episodes 4000 --decisions 300 --work-dir .tmp_v433_repair/work --out .tmp_v433_repair/train_seed2.jsonl --ckpt .tmp_v433_repair/armA_repair_seed2.pt --tag v433-train-seed2` |
| `eval-seed1` | 0 | 134.903 | `--learner repair --mode eval --seeds 11,12,17,18 --policy-seed 1 --episodes 1200 --decisions 300 --work-dir .tmp_v433_repair/work --load-policy .tmp_v433_repair/armA_repair_seed1.pt --out .tmp_v433_repair/eval_armA_seed1.jsonl --tag v433-eval-seed1` |
| `eval-seed0` | 0 | 203.655 | `--learner repair --mode eval --seeds 11,12,17,18 --policy-seed 0 --episodes 1200 --decisions 300 --work-dir .tmp_v433_repair/work --load-policy .tmp_v433_repair/armA_repair_seed0.pt --out .tmp_v433_repair/eval_armA_seed0.jsonl --tag v433-eval-seed0` |
| `eval-seed2` | 0 | 207.703 | `--learner repair --mode eval --seeds 11,12,17,18 --policy-seed 2 --episodes 1200 --decisions 300 --work-dir .tmp_v433_repair/work --load-policy .tmp_v433_repair/armA_repair_seed2.pt --out .tmp_v433_repair/eval_armA_seed2.jsonl --tag v433-eval-seed2` |

合计墙钟（所有命令之和，含并行重复计）：**3196.6 s**
（并行段的真实端到端墙钟见 §1.1）。

### 1.1 真实端到端墙钟

| 段 | 墙钟 |
| --- | ---: |
| D3 保真门（单次） | 4.309 s |
| D4 两批 sweep | 35.2 s |
| 训练 3 种子（并行） | 955.1 s（最慢的一个） |
| dev 评测 3 种子（并行） | 207.7 s（最慢的一个） |

---

## 2. D3 保真门（§1 五条，`--mode fidelity --seeds 12`）

`gate all_pass=True`，`error=None`，
PARK 原文 `OK park=1 template=1 pid=502 frame=8663`，
前缀校验点 `2165 / 不符 `
`0`。

| 断言 | passed | 要求 |
| --- | --- | --- |
| `1_hello_role_shadow` | True | §2.1 HELLO replies role=shadow |
| `3_prefix_2165_checkpoints` | True | §2.3 walking to frame 8663 matches the S1c recording at all 2165 checkpoints |
| `2_debug_threads_1` | True | §2.2 DEBUG replies threads=1, before and after PARK |
| `5_park_frame_8663` | True | §2.5 PARK replies OK park=1 … frame=8663 |
| `4_r24_18_constants` | True | §2.4 the 18 constant candidates reproduce R24's first_death_offset 18/18 |

R24 的 18 个恒定动作 `first_death_offset`：
`[195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520, 391, 304]`
= 参考 `[195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520, 391, 304]`
⇒ **18/18**。
完整 JSON：`/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/fidelity_v433.json`。

---

## 3. D4 确定性复算（冻结路径 vs v4.3.2 `constants.json`）

命令：`--learner frozen --mode constant --sweep-constants --episodes 1`
（train 4 窗 + dev 4 窗，各一次 PARK 内跑完 18 个候选）。
对照基准：`Document/Update/Alpha/v4.3.2/evidence/FORK/constants.json` 的 144 格。

| cand | window | return_decisions | frames | first_death_offset | v4.3.2 → v4.3.3 | 逐位相同 |
| ---: | ---: | --- | --- | --- | --- | --- |
| 12 | 11 | 258.0 → 258.0 | 517 → 517 | 516 → 516 | = / = / = | yes |
| 12 | 12 | 180.0 → 180.0 | 362 → 362 | 361 → 361 | = / = / = | yes |
| 12 | 13 | 37.0 → 37.0 | 76 → 76 | 75 → 75 | = / = / = | yes |
| 12 | 14 | 217.0 → 217.0 | 436 → 436 | 435 → 435 | = / = / = | yes |
| 12 | 15 | 275.0 → 275.0 | 552 → 552 | 551 → 551 | = / = / = | yes |
| 12 | 16 | 216.0 → 216.0 | 433 → 433 | 432 → 432 | = / = / = | yes |
| 12 | 17 | 221.0 → 221.0 | 443 → 443 | 442 → 442 | = / = / = | yes |
| 12 | 18 | 30.0 → 30.0 | 61 → 61 | 60 → 60 | = / = / = | yes |
| 15 | 11 | 272.0 → 272.0 | 545 → 545 | 544 → 544 | = / = / = | yes |
| 15 | 12 | 260.0 → 260.0 | 521 → 521 | 520 → 520 | = / = / = | yes |
| 15 | 13 | 52.0 → 52.0 | 106 → 106 | 105 → 105 | = / = / = | yes |
| 15 | 14 | 242.0 → 242.0 | 485 → 485 | 484 → 484 | = / = / = | yes |
| 15 | 15 | 33.0 → 33.0 | 68 → 68 | 67 → 67 | = / = / = | yes |
| 15 | 16 | 204.0 → 204.0 | 409 → 409 | 408 → 408 | = / = / = | yes |
| 15 | 17 | 45.0 → 45.0 | 91 → 91 | 90 → 90 | = / = / = | yes |
| 15 | 18 | 257.0 → 257.0 | 516 → 516 | 515 → 515 | = / = / = | yes |

主表：**16/16** 逐位相同；完整 18×8 表（附赠，成本为零）：**144/144** 逐位相同，差异格 `[]`。

> 这一条同时是「**`--learner frozen` 与改前逐字节等价**」的环境侧证明：
> 144 个格子全部由本轮改动后的 runner 在**真实引擎**上重跑得出，与改动前产出的
> `constants.json` 逐位相同。

---

## 4. frozen 路径 A/B（要求 1 的直接证明）

把改动前的文件原样复制到 `.tmp_v433_repair/before_run/v432_fork_arm.py`
（这样它自己的 `REPO = Path(__file__).resolve().parents[2]` 仍指向仓库根），
然后**同一条命令**跑两次：`--mode train --seeds 13,14 --policy-seed 0 --episodes 60`。

| 项 | 值 |
| --- | --- |
| 比较 episode 数 | 60 |
| `return_decisions` / `frames` / `first_death_offset` 不一致的条数 | **0** |
| 忽略墙钟字段后整条记录相同的条数 | **60/60** |
| 判定 | **PASS: frozen path is record-for-record unchanged** |

---

## 5. `--learner repair` 的数学（§2 逐字实现）

| 项 | 实现 | 代码位置 |
| --- | --- | --- |
| 逐决策奖励 | `r_t = 1`（存活）、`r_T = 0`（死亡那决策），与 v4.3.2 完全相同 | `run_episode` 的 `rewards` |
| returns-to-go | `G_t = Σ_{k=t}^{T} γ^{k-t} r_k`，`γ=0.99` | `returns_to_go()` |
| 归一化 | `(G_t − mean(G)) / (std(G) + 1e-8)`；**`std` 用无偏（`correction=1` / `ddof=1`）** | `normalise_returns()` |
| 熵 | `torch.distributions.Categorical(logits).entropy()` 在**做决策时**取，逐 episode 取均值 | `make_arm.decide` / `learn_repair` |
| 损失 | `−(mean(logp_t · Gnorm_t)) − β·mean(H(π_t))`，`β=0.01` | `learn_repair()` |
| 优化 | Adam `lr=3e-3`，`clip_grad_norm_(…, 1.0)` —— **与 v4.3.2 相同** | `learn_repair()` |
| baseline | **去掉 EMA baseline**（`baseline` 保持 0，从不读取） | `learn_repair()` |
| 单决策 episode | `std` 取 0（`torch.std` 在 n=1 是 NaN），该 episode 无优势信号；本轮**未出现**（训练最短 return 见 §6） | `normalise_returns()` |

离线算术自检（不启引擎）：`45 项，失败 `
`0 项 ⇒ **PASS**`
（`.tmp_v433_repair/test_learner_math.py`）。它把
`returns_to_go` 与闭式解、随机序列的递归定义逐项比对，把
`normalise_returns` 与 `numpy.std(ddof=1)` 比对，把 frozen 更新块与手写的
v4.3.2 公式比对（**5 个 episode 的权重逐位相同**），并验证 repair 的损失复算。

---

## 6. 训练（`--learner repair`，3 策略种子 × 4,000 episode × 300 决策）

| 策略种子 | n | 前 1/3 均值 | 后 1/3 均值 | 池化均值 | 中位数 | min | max | survived | distinct return | 最频 return |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 4000 | 89.5919 | 66.5469 | 75.6735 | 42.0 | 29.0 | 300.0 | 57 | 241 | (30.0, 1120) |
| 1 | 4000 | 120.5229 | 86.5641 | 106.2105 | 73.0 | 29.0 | 300.0 | 122 | 270 | (30.0, 267) |
| 2 | 4000 | 112.0158 | 103.144 | 114.1965 | 86.0 | 29.0 | 300.0 | 241 | 268 | (300.0, 241) |

每种子 4 个 train 窗口的均值（`--mode train` 的轮转窗口）：

| 策略种子 | w13 | w14 | w15 | w16 | survived(train) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 54.11 | 49.22 | 39.92 | 159.44 | 57 |
| 1 | 70.16 | 99.55 | 76.25 | 178.88 | 122 |
| 2 | 91.01 | 107.51 | 89.86 | 168.41 | 241 |

判定「是否仍在塌缩」的原始计数：**训练集里 `return_decisions` 的 distinct 值个数**
（v4.3.2 的塌缩表现为 dev 上每窗 300 条只有 1 个取值；训练里若 distinct 只有个位数，
说明又开始塌）。上表最后两列即此计数与最频取值。

---

## 7. dev 评测（`--learner repair`，3 种子 × 4 dev 窗口 × 300 = 1,200/种子）

| 策略种子 | n | 池化均值 | 中位数 | Q1 | Q3 | min | max | survived |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1200 | 85.1925 | 48.0 | 41.0 | 124.0 | 29.0 | 300.0 | 18 |
| 1 | 1200 | 51.33 | 43.0 | 36.0 | 60.25 | 28.0 | 197.0 | 0 |
| 2 | 1200 | 88.7842 | 41.0 | 32.0 | 97.0 | 29.0 | 300.0 | 127 |
| **合并** | 3600 | **75.1022** | 43.0 | 36.0 | 83.0 | 28.0 | 300.0 | **145** |

每 dev 窗口（3 个策略种子合并，每窗 900 条）：

| dev 窗口 | n | 均值 | 中位数 | survived | distinct return |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 900 | 69.8744 | 44.0 | 14 | 133 |
| 12 | 900 | 68.4511 | 34.0 | 31 | 143 |
| 17 | 900 | 97.9333 | 59.5 | 85 | 146 |
| 18 | 900 | 64.15 | 38.0 | 15 | 124 |

---

## 8. D1 —— 塌缩计数（§3 D1，纯计数）

| policy_seed | dev 窗口 | n | distinct `return_decisions` | 取值分布前 5 | distinct 三元组 | 只有 1 个取值？ |
| ---: | ---: | ---: | ---: | --- | ---: | --- |
| 0 | 11 | 300 | 101 | 43×16, 40×15, 44×13, 42×10, 45×10 | 142 | 否 |
| 0 | 12 | 300 | 79 | 29×69, 30×23, 31×23, 33×11, 32×9 | 107 | 否 |
| 0 | 17 | 300 | 48 | 41×81, 42×78, 43×34, 40×17, 44×13 | 64 | 否 |
| 0 | 18 | 300 | 98 | 300×12, 42×12, 45×10, 139×9, 43×7 | 146 | 否 |
| 1 | 11 | 300 | 46 | 42×27, 44×25, 46×25, 41×19, 43×18 | 73 | 否 |
| 1 | 12 | 300 | 69 | 30×38, 31×28, 29×15, 32×11, 33×10 | 107 | 否 |
| 1 | 17 | 300 | 94 | 39×17, 36×15, 40×14, 38×13, 34×12 | 133 | 否 |
| 1 | 18 | 300 | 45 | 29×30, 30×27, 36×25, 34×19, 33×17 | 72 | 否 |
| 2 | 11 | 300 | 44 | 40×53, 41×49, 42×37, 43×30, 44×15 | 62 | 否 |
| 2 | 12 | 300 | 53 | 31×122, 32×46, 300×29, 33×22, 30×12 | 64 | 否 |
| 2 | 17 | 300 | 79 | 300×85, 63×9, 62×9, 120×8, 121×8 | 111 | 否 |
| 2 | 18 | 300 | 36 | 30×137, 37×30, 36×23, 38×21, 31×13 | 52 | 否 |

**0/12 个格子只有 1 个取值（0.0%），阈值 75% ⇒ NOT triggered**。只有 1 个取值的格子：`[]`。

---

## 9. D2 —— 恒定动作指纹（§3 D2，纯计数）

| policy_seed | n | 最匹配候选 | 命中数 | 命中率 | 无匹配候选的条数 | 每窗最匹配 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 1200 | **cand 2** | 51 | 4.25% | 1078 | w11:c2(3/300), w12:c2(48/300), w17:c17(20/300), w18:c10(4/300) |
| 1 | 1200 | **cand 11** | 36 | 3.00% | 1077 | w11:c0(3/300), w12:c11(19/300), w17:c7(10/300), w18:c11(17/300) |
| 2 | 1200 | **cand 12** | 128 | 10.67% | 1029 | w11:c0(1/300), w12:c11(7/300), w17:c8(3/300), w18:c12(127/300) |

* seed 0 的候选排名前 5：cand 2 51、cand 17 23、cand 16 17、cand 11 9、cand 10 7（共 1,200 条）
* seed 1 的候选排名前 5：cand 11 36、cand 7 21、cand 1 14、cand 10 13、cand 12 12（共 1,200 条）
* seed 2 的候选排名前 5：cand 12 128、cand 11 13、cand 1 6、cand 3 6、cand 7 6（共 1,200 条）

（≥95% 单候选命中即「等价于该恒定动作」；本次最高命中率为 10.67%。）

---

## 10. runner 改动（`tools/rl/v432_fork_arm.py`）

该文件是**未跟踪的新文件**（`git status` → `?? tools/rl/v432_fork_arm.py`），
所以没有 `git diff` 基线；用改动前后的副本做 `git diff --no-index`：

| 项 | 值 |
| --- | --- |
| 改动前 sha256 | `44b1fad24720479e51c0c90bb2bb1d1400ba684ddea4455e2ae6fc46b73d195a` |
| 改动后 sha256 | `d68bfb103b1579d1a8efbefad20873fe9b8b8aa7721d27bef12e8a82e916bd40` |
| 副本（可审计） | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/v432_fork_arm.before.py`、`/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/v432_fork_arm.after.py` |
| 完整 diff | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/v432_fork_arm.diff`（15,512 B） |
| diffstat | **185 insertions(+), 11 deletions(-)** |

改动内容（全部围绕唯一新开关；功能改动 5 处，另有模块文档字符串、`import math`、
一行日志与 `arm` 字典里两个自描述字段）：

1. `argparse` 新增 `--learner {frozen,repair}`，**默认 `frozen`**；
2. 新常量 `LEARNERS / GAMMA=0.99 / ENTROPY_BETA=0.01 / GNORM_EPS=1e-8 /
   GNORM_STD_UNBIASED=True`；
3. 新增 `returns_to_go()` / `normalise_returns()` / `learner_config()` 三个纯函数
   （只被 repair 使用）；
4. `make_arm()` 里把原来的 `learn` **原样重命名为 `learn_frozen`**（函数体逐字未改，
   只多了一个被忽略的 `rewards` 形参），新增 `learn_repair()`，按 `--learner` 选择；
   `decide()` 里加了一个 `if learner == "repair"` 分支（存 `entropy()`，
   **不消耗 RNG**，已由离线自检证明）；
5. `run_episode()` 把 `rewards` 传给 `learn`（frozen 侧忽略它），
   `summary.arm` 里多记 `learner / learner_config`。

**没有改动**：观测 `build_features`、模型 `Policy(106,64)`、18 候选、每决策 2 帧、
300 决策上限、窗口切分、保真门、奖励、Adam/clip、`lr`。frozen 的等价性由三件事
共同证明：§4 的 A/B（60/60 条逐位相同）、§5 的离线权重比对（5 个 episode 逐位相同）、
§3 的 D4（144 格逐位相同）。

---

## 11. 音频与进程合规（AGENTS.md §9.3）

| 项 | 值 |
| --- | --- |
| 私有 data 目录的 `th08.cfg` | 每次启动引擎前由 `v400_make_cfg.py --out` 重新生成、`--inspect` 四字段全 0（runner 内 fail-closed，不静音就拒绝启动） |
| 启动环境 | `SDL_AUDIODRIVER=dummy`；`DISPLAY` / `WAYLAND_DISPLAY` 未设（`exec.sh` 与 runner 双重处理） |
| 本轮自己的 cfg 审计 | `th08.cfg` **39 个**：muted **39** / audible **0** |
| 审计脚本 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/audit_audio_self.py`（复用 `v431_audio_cfg_audit.py::decode` 的同一套字节偏移与规则，**不调用其 `main()`**，因此 `v4.3.1/evidence/R14/audio_cfg_audit.json` 未被覆盖） |
| `/root/v400-data/game` | 只读、未写（runner 只从它 symlink `th08.dat`/`thbgm.dat`，`th08.cfg` 一律新生成） |
| 收尾进程 | `pgrep -c th08-modern` = 0（`exec.sh` 在**每个命令结束后**都打印一次，见 `.tmp_v433_repair/logs/*.log` 末尾；训练/评测的三个并行进程全部返回后又一次 = 0） |

---

## 12. 落盘文件与 sha256

`Document/Update/Alpha/v4.3.3/evidence/REPAIR/` 下的正式证据：

| 文件 | 来源 | sha256 |
| --- | --- | --- |
| `train_seed0.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/train_seed0.jsonl` | 66b9696e99d5b45863db1f62b2e5f65bedaf1e28c472cb3a0d2c6e11953302e1 |
| `train_seed1.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/train_seed1.jsonl` | 614985b44d43459c29b016fdc722bed38c2d2ad6159d5a09ac0e11a543c2f2a4 |
| `train_seed2.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/train_seed2.jsonl` | d8967c5c4f9cf5a1f9b59718f285fb0157b3b2fd9b912a047177f930068157de |
| `eval_armA_seed0.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/eval_armA_seed0.jsonl` | 17f1bf857bec8c153c429cea3808746564785b2b12e62e67acb0d57b15df732a |
| `eval_armA_seed1.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/eval_armA_seed1.jsonl` | 74bda6ee7528df5a13a7eda5e51ae28108cd696e6efbc3a7784b73d4b5ecb4df |
| `eval_armA_seed2.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/eval_armA_seed2.jsonl` | 0e403dca6a7e558da52b27b90688fb515d6cd49ec26eacf0baa2edd0a64a110e |
| `diagnostics.json` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/diagnostics.json` | 2e1bff74f434e4ce4584204823151c0493ceea6d1dd2cbac63192cfcbd3c6f97 |
| `raw_summary.json` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/raw_summary.json` | 7a8220ea56cea6287620cbc7c7dd2006a85ebb13ebb5114996c0642eb5270114 |
| `fidelity_v433.json` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/fidelity_v433.json` | e9653dbaad18f23da1d187aad511b22bde04289971902f2d3df77a4d8daf7690 |
| `ab_frozen.json` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/ab_frozen.json` | ef254b7d1735239083a6f8d24eddfd1c6fac955298735352a4c23a693c902729 |
| `learner_math_selfcheck.json` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/learner_math_selfcheck.json` | 7c9d1f4fa5abd43e07ff6427bea6a03451c5ab056397da2368c1f3ef1644917c |
| `audio_cfg_audit_self.json` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/audio_cfg_audit_self.json` | 85e2652e48632e576f6df6fe44ff0de883661f918d96d5b29ba4b8f1f73e87b2 |
| `v432_fork_arm.before.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/v432_fork_arm.before.py` | 44b1fad24720479e51c0c90bb2bb1d1400ba684ddea4455e2ae6fc46b73d195a |
| `v432_fork_arm.after.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/v432_fork_arm.after.py` | d68bfb103b1579d1a8efbefad20873fe9b8b8aa7721d27bef12e8a82e916bd40 |
| `v432_fork_arm.diff` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/v432_fork_arm.diff` | 14d48bbf217e689a8176eb41861cc416f1af4cbdec93db5d793d8a55c15a551d |
| `d4_constants_train.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/d4_constants_train.jsonl` | f1ef3b42f623cd7e29355ac3059d176953ec12943a6e3ca27c132eaca7798c8e |
| `d4_constants_dev.jsonl` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/d4_constants_dev.jsonl` | f062c5766dc0a4e5b2895fd7d0d3b298def3f9269acb1d46c41f163247a7d2d6 |
| `commands.tsv` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/commands.tsv` | 2cbd07e8cea036bc908c7e7bf8a729e9146d173794d819b1babd60cc8eb8f7d3 |
| `diagnostics.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/diagnostics.py` | 63b6d367a6968531a9e84cd9cdf2064eb2c8bde90ed52419cbb85f6be8b7306c |
| `make_run_md.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/make_run_md.py` | e7964cbaae02f70a6c8abe62d291eca4ed69217660b5aacec72a77ad3abe8f1d |
| `test_learner_math.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/test_learner_math.py` | c9717b10dd2f84b93526864ec71d3b2892aabd90fc9294434f3e70791bac8707 |
| `compare_ab_frozen.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/compare_ab_frozen.py` | adc7a4937665526624cb3639cd51dbd3c990ecef22c1e57d34ebddd81dd3639b |
| `audit_audio_self.py` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/audit_audio_self.py` | 546305162f6feda3d83aef089ae92a97c83d89bfacde10ff82a65c585282ad89 |
| `exec.sh` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/exec.sh` | b89e0c2ab564476afca89d2e17a4eec1829e9f0b7728c41ea7fba4cab5d38d70 |
| `run_train_all.sh` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/run_train_all.sh` | 569e4f0f89dda0b36fad9992cf6fa94ec79ed19d524cf0d25c6062642553efe3 |
| `run_eval_all.sh` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/run_eval_all.sh` | fb12dbdea4d42e4e02a32c945bb1d7ea63d8a7970d6f34b10653cb2347510e8e |
| `run_ab_frozen.sh` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/run_ab_frozen.sh` | 6b619f10ea543f219ee00169f2ed1e5f806e0a7b74930f3f7e59fccada6c9b5e |

checkpoint（**留在 `.tmp_v433_repair/`，不进 `Document/`**，登记 sha256 备查）：

| 路径 | sha256 |
| --- | --- |
| `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/armA_repair_seed0.pt` | deaacfc690e972f6e34b496b4beac09cda8eaeb0625ac56a550b8005e63d0817 |
| `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/armA_repair_seed1.pt` | 3d8551b49903d697f615f8fca638d3793b51a3cab51d35480fe9751693e7d856 |
| `/mnt/d/WorkShop/Touhou_RL/.tmp_v433_repair/armA_repair_seed2.pt` | 7677b47b987906f4a8a55bd6ac170ad32e10a445d239b6a32f221ea06d8e16e6 |

---

## 13. 偏差清单（判据的一部分）

1. **`--work-dir` 指到 `.tmp_v433_repair/work`**（默认值是 `.tmp_v432_arm`）。
   原因：本轮允许写的目录是 `.tmp_v433_repair/**`，把日志/私有 data 目录/`gate.json`
   全部收在自己的目录里，避免污染 v4.3.2 的产物。**不影响**任何 episode 数值
   （data 目录内容与以前逐字节相同：`th08.cfg` 每次重新生成，其余从同一个
   `/root/v400-data/game` 复制/symlink）。
2. **D4 跑的是完整 18 候选 sweep，不是只跑 cand 12/15。** 预注册 §3 D4 只要求
   8 窗 × 2 候选；`--sweep-constants` 一次 PARK 就能顺带跑满 18×8=144 格，
   成本 ~17 s/批。主表仍按预注册报 16 格，完整 144 格作为更强的附赠结论列出。
3. **训练/评测的三个种子是并行进程**（各 4 个 parked 父进程，机器上最多 12 个引擎
   进程）。v4.3.2 是串行跑的。实测：训练串行和 2532 s
   （42.2 min）→ 并行墙钟
   955 s
   （15.9 min）；
   dev 评测 546 s → 208 s。
   每个种子是独立进程、独立 `--tag`、独立私有 data 目录、独立 RNG 种子，彼此不共享状态。
   副作用只体现在墙钟上（并行负载更高），不影响任何 episode 数值；**确定性**
   由 D4（144 格逐位相同，且是在 4 父子进程并发下重跑的）与 §4 A/B 单独钉住。
4. **多了一个 `--learner` 开关**（任务要求）。默认 `frozen`，所以所有 v4.3.2 命令行
   原样就跑出原来的行为；本轮 D3/D4/A-B 都在**显式**或**默认** frozen 下跑过。
5. **`summary.json` / `RUN.md` 多了 `learner` / `learner_config` 字段**
   （自描述，避免结果文件被对着错误的学习器读）。不改变任何 episode 数值。
6. **本轮没有做的事**：`analysis.json` / `ANALYSIS.md` / P1/P2/P3 / §4.4 三条判定
   ——按任务书「不做统计推断」，留给独立分析代理。本轮只产出 D1/D2/D4 的**原始计数**。

---

## 14. 合规自检

* 未改 `Document/Update/Alpha/v4.3.1/**`、`v4.3.2/**`、预注册文件、`touhou_rl/**`、
  `third_party/**`；未 `git add` / `commit`；
* 未删除/移动/覆盖 `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、
  `/root/v400-data`、既有 checkpoint、引擎二进制；
* 引擎 sha256 由 runner 每次启动前校验 = `691bfd77…`（`check_engine_binary`，不符即拒跑）；
* 未 `pkill -f`；每个命令只由 runner 自己 SPAWN/QUIT 子进程，收尾
  `pgrep -c th08-modern` = 0；
* 没有编造/补数：所有表格来自 `commands.tsv`、`work/runs/*/summary.json`、
  `*.jsonl`、`diagnostics.json`。
