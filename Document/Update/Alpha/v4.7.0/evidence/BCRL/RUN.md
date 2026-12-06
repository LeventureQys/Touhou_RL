# v4.7.0 BCRL-001 — 执行记录（RUN）

预注册（冻结）：[`PREREGISTRATION_BCRL_001.md`](../../PREREGISTRATION_BCRL_001.md)。
本轮**只改一件事**：初始化——RL 种子 k 载入 v4.5.0 监督 ckpt `seed<k>/round2.pt`，其余（`--learner terminal` 的全部算术、lr 3e-3、观测/模型/动作/窗口/起点/样本量）与 v4.4.0 逐项一致。

本文件的每个数字都由 `.tmp_v470_bcrl/make_run_md.py` 从原始产物生成，**没有手抄数字**；`diagnostics.json` 是这些数字的机器可读版本。
按任务书「**不做统计推断**」：本文件**不含** Fisher/置换/置信区间，也不含 P1–P4 / S-* 的判定——只给原始计数与描述性统计。

生成时刻：2026-11-21T20:34:52+0800　·　运行器 sha256 `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b`（**本轮未改动运行器**，与 v4.4.0 收尾时的 sha256 相同）。

---

## 0. 一句话状态

**D3 保真门 PASS（5/5，R24 18/18）**；**init 载入断言 3/3 通过**（3 个 ckpt 的 `max|Δparam|` 全为 `0.0`），另有 3 个 `--episodes 0` 端到端复核（3/3 通过）与 3 个 S-init 负对照（全部 rc=1）。

**原始计数（无检验）**：dev 池化成功 **1/3600**（0.028%），池化均值 **124.5231**，中位数 131.0。
训练 3×4,000 条全部 valid：success 890/12000（7.417%），invalid=0。

**两项有效性控制（不是判定臂）**：(i) 同一套 runner 直接评测 v4.5.0 的监督 ckpt（零步 RL）得 **436/3600（12.111%）**、均值 107.9189——与 v4.5.0 自己报的 13.44% 同量级，说明评测口径能复现父臂；(ii) dev 窗口 17 的 300 条重算 **300/300 逐条相同**（仅排除墙钟与引擎 pid），说明这种近似确定性的 dev 行为是**策略自身的性质**。

> 读法提示（属于分析代理）：池化 dev 成功 **1/3600** 同时低于两条父路线（v4.4.0 161/3,600、v4.5.0 stochastic 484/3,600），也低于预注册 §3.3 的 S-degrade 阈值 4.472%。本文件**只给出计数与阈值**，判定不在此处。

---

## 1. 命令 / 退出码 / 墙钟

（每条都是 `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py …`，由 `.tmp_v470_bcrl/exec.sh` 记录进 `commands.tsv`。`SDL_AUDIODRIVER=dummy`、`DISPLAY`/`WAYLAND_DISPLAY` 未设。训练/评测的 3 个种子是**并行**三个进程，各自 4 个 parked 父进程、各自的 `--tag` 与私有 data 目录。）

| 标签 | 退出码 | 墙钟 (s) | 命令 |
| --- | --- | --- | --- |
| `d3-fidelity` | 0 | 4.518 | `--mode fidelity --seeds 12 --learner frozen --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/fidelity_v470.json --tag v470-fidelity` |
| `e2e-init-seed0` | 0 | 14.734 | `--learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 0 --episodes 0 --decisions 300 --load-policy .tmp_v450_cf/ckpt/seed0/round2.pt --ckpt .tmp_v470_bcrl/e2e_init/ep0_seed0.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/e2e_init/ep0_seed0.jsonl --tag v470-e2e-init` |
| `e2e-init-seed1` | 0 | 14.423 | `--learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 1 --episodes 0 --decisions 300 --load-policy .tmp_v450_cf/ckpt/seed1/round2.pt --ckpt .tmp_v470_bcrl/e2e_init/ep0_seed1.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/e2e_init/ep0_seed1.jsonl --tag v470-e2e-init` |
| `e2e-init-seed2` | 0 | 14.281 | `--learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 2 --episodes 0 --decisions 300 --load-policy .tmp_v450_cf/ckpt/seed2/round2.pt --ckpt .tmp_v470_bcrl/e2e_init/ep0_seed2.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/e2e_init/ep0_seed2.jsonl --tag v470-e2e-init` |
| `negctl-missing-ckpt` | 1 | 5.325 | `--learner terminal --mode eval --seeds 11 --policy-seed 0 --episodes 0 --decisions 300 --load-policy .tmp_v470_bcrl/negctl/does_not_exist.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/negctl/missing.jsonl --tag v470-negctl` |
| `negctl-bad-shape` | 1 | 5.244 | `--learner terminal --mode eval --seeds 11 --policy-seed 0 --episodes 0 --decisions 300 --load-policy .tmp_v470_bcrl/negctl/bad_shape.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/negctl/bad_shape.jsonl --tag v470-negctl` |
| `negctl-extra-key` | 1 | 5.186 | `--learner terminal --mode eval --seeds 11 --policy-seed 0 --episodes 0 --decisions 300 --load-policy .tmp_v470_bcrl/negctl/extra_key.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/negctl/extra_key.jsonl --tag v470-negctl` |
| `train-seed1` | 0 | 1468.375 | `--learner terminal --mode train --seeds 13,14,15,16 --policy-seed 1 --episodes 4000 --decisions 300 --load-policy .tmp_v450_cf/ckpt/seed1/round2.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/train_seed1.jsonl --ckpt .tmp_v470_bcrl/bcrl_seed1.pt --tag v470-train-seed1` |
| `train-seed2` | 0 | 1546.677 | `--learner terminal --mode train --seeds 13,14,15,16 --policy-seed 2 --episodes 4000 --decisions 300 --load-policy .tmp_v450_cf/ckpt/seed2/round2.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/train_seed2.jsonl --ckpt .tmp_v470_bcrl/bcrl_seed2.pt --tag v470-train-seed2` |
| `train-seed0` | 0 | 1949.911 | `--learner terminal --mode train --seeds 13,14,15,16 --policy-seed 0 --episodes 4000 --decisions 300 --load-policy .tmp_v450_cf/ckpt/seed0/round2.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/train_seed0.jsonl --ckpt .tmp_v470_bcrl/bcrl_seed0.pt --tag v470-train-seed0` |
| `eval-armA-seed1` | 0 | 304.612 | `--learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 1 --episodes 1200 --decisions 300 --load-policy .tmp_v470_bcrl/bcrl_seed1.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/eval_armA_seed1.jsonl --tag v470-eval-armA-seed1` |
| `eval-armA-seed0` | 0 | 352.465 | `--learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 0 --episodes 1200 --decisions 300 --load-policy .tmp_v470_bcrl/bcrl_seed0.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/eval_armA_seed0.jsonl --tag v470-eval-armA-seed0` |
| `eval-armA-seed2` | 0 | 572.594 | `--learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 2 --episodes 1200 --decisions 300 --load-policy .tmp_v470_bcrl/bcrl_seed2.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/eval_armA_seed2.jsonl --tag v470-eval-armA-seed2` |
| `detcheck-seed1-w17` | 0 | 50.536 | `--learner terminal --mode eval --seeds 17 --policy-seed 1 --episodes 300 --decisions 300 --load-policy .tmp_v470_bcrl/bcrl_seed1.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/detcheck_seed1_w17.jsonl --tag v470-detcheck-seed1w17` |
| `zerostep-seed1` | 0 | 379.100 | `--learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 1 --episodes 1200 --decisions 300 --load-policy .tmp_v450_cf/ckpt/seed1/round2.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/zerostep_eval_seed1.jsonl --tag v470-zerostep-seed1` |
| `zerostep-seed2` | 0 | 408.807 | `--learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 2 --episodes 1200 --decisions 300 --load-policy .tmp_v450_cf/ckpt/seed2/round2.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/zerostep_eval_seed2.jsonl --tag v470-zerostep-seed2` |
| `zerostep-seed0` | 0 | 427.106 | `--learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 0 --episodes 1200 --decisions 300 --load-policy .tmp_v450_cf/ckpt/seed0/round2.pt --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/zerostep_eval_seed0.jsonl --tag v470-zerostep-seed0` |

负对照（`negctl-*`）的 rc=1 是**预期结果**：预注册 §2 与 S-init 要求「ckpt 缺失/形状不符 ⇒ 停止，不得退回随机初始化」，这三条正是它的直接证据。

合计墙钟（`commands.tsv` 全部命令之和，含并行重复计）：**7523.894 s**。

### 1.1 真实端到端墙钟

| 段 | 墙钟 (s) |
| --- | --- |
| D3 保真门（单次） | 4.518 |
| init 端到端复核（`--episodes 0`，3 种子串行） | 43.438 |
| S-init 负对照（3 条） | 15.755 |
| 训练 3 种子（并行） | 1949.911 |
| dev 评测 3 种子（并行） | 572.594 |

---

## 2. D3 保真门（§1 五条，`--mode fidelity --seeds 12 --learner frozen`）

`gate all_pass=True`，`error=None`，PARK 原文 `OK park=1 template=1 pid=502 frame=8663`，前缀校验点 `2165` / 不符 `0`。

| 断言 | passed | 要求 |
| --- | --- | --- |
| `1_hello_role_shadow` | True | §2.1 HELLO replies role=shadow |
| `2_debug_threads_1` | True | §2.2 DEBUG replies threads=1, before and after PARK |
| `3_prefix_2165_checkpoints` | True | §2.3 walking to frame 8663 matches the S1c recording at all 2165 checkpoints |
| `4_r24_18_constants` | True | §2.4 the 18 constant candidates reproduce R24's first_death_offset 18/18 |
| `5_park_frame_8663` | True | §2.5 PARK replies OK park=1 … frame=8663 |

R24 的 18 个恒定动作 `first_death_offset`：

`[195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520, 391, 304]`

= 参考 `[195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520, 391, 304]` ⇒ **18/18**。

完整 JSON：`.tmp_v470_bcrl/fidelity_v470.json`（sha256 `6ed7a7109fd57d9922d8c2fabe434e5b4d46a405634731a9f01e6105e195ec0c`），发布副本 `fidelity_v470.json`。

---

## 3. init 载入断言（§2 的唯一改动，S-init 门）

实现：**没有改运行器**。新增独立脚本 `.tmp_v470_bcrl/v470_init_assert.py`，它按路径 import `tools/rl/v432_fork_arm.py`（未修改）并调用它自己的 `make_arm()`——也就是 `--load-policy` 真正走的那条代码路径（`torch.manual_seed(policy_seed)` → `arm_a.Policy(106, 64)` → `policy.load_state_dict(torch.load(...))`）。因此断言测的不是「我重写了一份载入」，而是**运行器自己的载入分支**。

逐张量 sha256 的定义：`sha256(dtype_str ‖ shape_str ‖ 小端原始字节)`，CPU contiguous，float32。

| 策略种子 | bytes | ckpt sha256 | sha256==v4.5.0 index | max&#124;Δparam&#124; | 被改变的张量数 | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 34387 | `4abee069d087872e0a2d726cc975850d760e90a705ddcbee60ea91268e5e61dc` | True | `0.0` | 4 | PASS |
| 1 | 34387 | `a93746bb5d123165e77e0271edfc1efcdb21931e9e2d706e5a22d613c5476ca4` | True | `0.0` | 4 | PASS |
| 2 | 34387 | `c69960fcbbd888e9b252d3fa685c22a6730f8dd637dcfc9edab45491d218fa01` | True | `0.0` | 4 | PASS |

8 条逐项断言（3 个 ckpt 全部 True）：

| 断言 | seed0 | seed1 | seed2 |
| --- | --- | --- | --- |
| `A1_checkpoint_present` | True | True | True |
| `A2_ckpt_sha256_matches_v450_index` | True | True | True |
| `A3_key_sets_identical` | True | True | True |
| `A4_shapes_identical` | True | True | True |
| `A5_per_tensor_sha256_identical` | True | True | True |
| `A6_max_abs_delta_param_is_zero` | True | True | True |
| `A7_load_changed_weights` | True | True | True |
| `A8_runner_recorded_sha256_matches_file` | True | True | True |

三种状态的 `state_dict` 合并 sha256（`fresh` = 运行器原本会用的随机初始化，`after_load` = 载入后，`ckpt` = 直接从文件读）：

| 种子 | fresh（随机 init） | after_load | ckpt | 后两者相同 |
| --- | --- | --- | --- | --- |
| 0 | `3a4b99213a3bad045fb66d9c28300acde0ce514a27634fd9666c214cb57e4177` | `512f903b8c9447a6616e0a157d6a76f10ad83c692c6684bc821f9298177f92c5` | `512f903b8c9447a6616e0a157d6a76f10ad83c692c6684bc821f9298177f92c5` | True |
| 1 | `29b1ea3c0857478adbd4bbc4d714eefc91a1e7875cec2f36246c1c7a6bf87258` | `5da1654c0490c8475a3d05afa8836c0626282cca86df5492f6a48b5a4315e566` | `5da1654c0490c8475a3d05afa8836c0626282cca86df5492f6a48b5a4315e566` | True |
| 2 | `e21ad26d128488bdcd4941264eb8961380273f6ae586e5fd0afb9ed37d3bf44b` | `56aed128a35d0ea816c7a82ac9299a9c34effb35b9b3e4a4681cfeff634b2b34` | `56aed128a35d0ea816c7a82ac9299a9c34effb35b9b3e4a4681cfeff634b2b34` | True |

模型与超参（未改动，断言记录里也有）：`feature_dim=106`、`hidden=64`、`lr=0.003`、`Policy(106, 64) -> 18`。

### 3.1 端到端复核（真实 CLI，`--episodes 0 --ckpt`）

同一断言换成**命令行真跑一次**：`--learner terminal --mode eval --seeds 11,12,17,18 --policy-seed <k> --episodes 0 --load-policy .tmp_v450_cf/ckpt/seed<k>/round2.pt --ckpt .../ep0_seed<k>.pt`。0 条 episode ⇒ 不更新 ⇒ 存下来的 `state_dict` 就是运行器的初始策略。

| 种子 | bytes（.pt 容器） | 容器 sha256 | max&#124;Δparam&#124; vs 源 ckpt | 逐张量 sha256 相同 | 判定 |
| --- | --- | --- | --- | --- | --- |
| 0 | 34609 | `4feef8a2bb06b3ee8c72a260a206216d6848ffaea74963bae50079445ab9432b` | `0.0` | True | PASS |
| 1 | 34609 | `254836f04db82b584883f2af397ea71a94293728f835a9113a7657122db3e7ec` | `0.0` | True | PASS |
| 2 | 34609 | `4bf6172482acaacbe514ebfac95189f74dcfaa66b6e348f26ece5dc0e6c61e75` | `0.0` | True | PASS |

> `.pt` 容器的 sha256 与源 ckpt 不同是**容器层**差异（`torch.save` 把输出文件名写进 zip 条目名），权重内容由「逐张量 sha256 + `max|Δ|=0`」这一列判定；这一列在三个 seed 上都是 0 个不匹配。

### 3.2 S-init 负对照（fail-closed）

| 负对照 | rc | 结果 | `--load-policy` |
| --- | --- | --- | --- |
| `negctl-missing-ckpt` | 1 | 停止（rc≠0） | `.tmp_v470_bcrl/negctl/does_not_exist.pt` |
| `negctl-bad-shape` | 1 | 停止（rc≠0） | `.tmp_v470_bcrl/negctl/bad_shape.pt` |
| `negctl-extra-key` | 1 | 停止（rc≠0） | `.tmp_v470_bcrl/negctl/extra_key.pt` |

三条都在 `make_arm()` 里停止：缺失文件由运行器自己的 `raise ForkError(f"--load-policy not found: {path}")` 拦下；形状不符与多余键由 `load_state_dict` 的 strict 校验拦下。**没有任何一条退回随机初始化继续跑**。

---

## 4. 训练（`--learner terminal`，3 策略种子 × 4,000 episode × 300 决策）

| 策略种子 | n | invalid | success | 成功率 | 均值 | 中位数 | Q1 | Q3 | min | max | distinct return | 最频 return |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 4000 | 0 | **553** | 13.825% | 177.4910 | 176.0 | 122.0 | 235.0 | 32.0 | 300.0 | 268 | 300.0×553 |
| 1 | 4000 | 0 | **58** | 1.450% | 128.6043 | 137.0 | 120.0 | 144.0 | 29.0 | 300.0 | 186 | 144.0×818 |
| 2 | 4000 | 0 | **279** | 6.975% | 135.1530 | 135.5 | 60.0 | 176.0 | 29.0 | 300.0 | 269 | 30.0×355 |

三种子池化：n=12000，success=890（7.417%），均值 147.0828，中位数 140.0，distinct 272。

`success` 与 `return_decisions == 300` 是同一个集合（自检字段 `success_equals_full_300` = [True, True, True]）。

### 4.1 训练曲线（每 500 episode）

| 策略种子 | episodes | n | success | 成功率 | 均值 | 中位数 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1-500 | 500 | 128 | 25.600% | 191.2900 | 184.0 |
| 0 | 501-1000 | 500 | 78 | 15.600% | 165.0360 | 159.0 |
| 0 | 1001-1500 | 500 | 36 | 7.200% | 167.6420 | 167.0 |
| 0 | 1501-2000 | 500 | 97 | 19.400% | 193.1700 | 196.0 |
| 0 | 2001-2500 | 500 | 32 | 6.400% | 166.0800 | 176.0 |
| 0 | 2501-3000 | 500 | 96 | 19.200% | 190.8940 | 188.0 |
| 0 | 3001-3500 | 500 | 71 | 14.200% | 180.8700 | 177.0 |
| 0 | 3501-4000 | 500 | 15 | 3.000% | 164.9460 | 176.0 |
| 1 | 1-500 | 500 | 57 | 11.400% | 169.5360 | 146.0 |
| 1 | 501-1000 | 500 | 0 | 0.000% | 135.2520 | 137.0 |
| 1 | 1001-1500 | 500 | 0 | 0.000% | 135.1940 | 137.0 |
| 1 | 1501-2000 | 500 | 0 | 0.000% | 135.2620 | 139.0 |
| 1 | 2001-2500 | 500 | 0 | 0.000% | 135.2080 | 137.5 |
| 1 | 2501-3000 | 500 | 0 | 0.000% | 135.2220 | 137.0 |
| 1 | 3001-3500 | 500 | 1 | 0.200% | 98.6280 | 131.0 |
| 1 | 3501-4000 | 500 | 0 | 0.000% | 84.5320 | 35.0 |
| 2 | 1-500 | 500 | 17 | 3.400% | 128.9440 | 128.5 |
| 2 | 501-1000 | 500 | 23 | 4.600% | 123.6840 | 120.0 |
| 2 | 1001-1500 | 500 | 53 | 10.600% | 167.9960 | 161.0 |
| 2 | 1501-2000 | 500 | 10 | 2.000% | 136.7900 | 146.0 |
| 2 | 2001-2500 | 500 | 44 | 8.800% | 156.5840 | 151.5 |
| 2 | 2501-3000 | 500 | 73 | 14.600% | 165.2960 | 165.0 |
| 2 | 3001-3500 | 500 | 59 | 11.800% | 134.6920 | 146.0 |
| 2 | 3501-4000 | 500 | 0 | 0.000% | 67.2380 | 34.5 |

三种子按块汇总（每块 1,500 条）：

| episodes | n | success | 成功率 | 均值（三种子块均值） | 各种子 success |
| --- | --- | --- | --- | --- | --- |
| 1-500 | 1500 | 202 | 13.467% | 163.2567 | [128, 57, 17] |
| 501-1000 | 1500 | 101 | 6.733% | 141.3240 | [78, 0, 23] |
| 1001-1500 | 1500 | 89 | 5.933% | 156.9440 | [36, 0, 53] |
| 1501-2000 | 1500 | 107 | 7.133% | 155.0740 | [97, 0, 10] |
| 2001-2500 | 1500 | 76 | 5.067% | 152.6240 | [32, 0, 44] |
| 2501-3000 | 1500 | 169 | 11.267% | 163.8040 | [96, 0, 73] |
| 3001-3500 | 1500 | 131 | 8.733% | 138.0633 | [71, 1, 59] |
| 3501-4000 | 1500 | 15 | 1.000% | 105.5720 | [15, 0, 0] |

### 4.2 每 train 窗口（每窗 1,000 条）

| 策略种子 | 窗口 | n | success | 成功率 | 均值 | 中位数 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 13 | 1000 | 77 | 7.700% | 122.9030 | 69.0 |
| 0 | 14 | 1000 | 147 | 14.700% | 194.2370 | 176.0 |
| 0 | 15 | 1000 | 126 | 12.600% | 168.1130 | 126.0 |
| 0 | 16 | 1000 | 203 | 20.300% | 224.7110 | 224.0 |
| 1 | 13 | 1000 | 8 | 0.800% | 115.9890 | 137.0 |
| 1 | 14 | 1000 | 19 | 1.900% | 148.8350 | 144.0 |
| 1 | 15 | 1000 | 13 | 1.300% | 116.6910 | 140.0 |
| 1 | 16 | 1000 | 18 | 1.800% | 132.9020 | 120.0 |
| 2 | 13 | 1000 | 56 | 5.600% | 88.9970 | 50.0 |
| 2 | 14 | 1000 | 65 | 6.500% | 141.6650 | 146.0 |
| 2 | 15 | 1000 | 66 | 6.600% | 121.0490 | 115.0 |
| 2 | 16 | 1000 | 92 | 9.200% | 188.9010 | 176.0 |

---

## 5. dev 评测（`--learner terminal`，3 种子 × 4 dev 窗口 × 300 = 1,200/种子）

### 5.1 每 (种子, 窗口)：300 条的成功数 / 均值 / 中位数 / distinct

| 种子 | 窗口 | n | success | 成功率 | 均值 | 中位数 | Q1 | Q3 | min | max | distinct | 最频 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 11 | 300 | **0** | 0.000% | 86.1067 | 50.0 | 36.0 | 162.2 | 33.0 | 226.0 | 44 | 36.0×63 |
| 0 | 12 | 300 | **0** | 0.000% | 147.8467 | 143.0 | 143.0 | 151.0 | 31.0 | 208.0 | 23 | 143.0×155 |
| 0 | 17 | 300 | **1** | 0.333% | 125.6200 | 188.0 | 37.0 | 192.0 | 35.0 | 300.0 | 31 | 192.0×57 |
| 0 | 18 | 300 | **0** | 0.000% | 51.1867 | 31.0 | 31.0 | 32.0 | 30.0 | 272.0 | 34 | 31.0×200 |
| 1 | 11 | 300 | **0** | 0.000% | 125.0100 | 125.0 | 125.0 | 125.0 | 125.0 | 126.0 | 2 | 125.0×297 |
| 1 | 12 | 300 | **0** | 0.000% | 155.0400 | 155.0 | 155.0 | 155.0 | 155.0 | 160.0 | 3 | 155.0×296 |
| 1 | 17 | 300 | **0** | 0.000% | 36.0000 | 36.0 | 36.0 | 36.0 | 36.0 | 36.0 | 1 | 36.0×300 |
| 1 | 18 | 300 | **0** | 0.000% | 31.0000 | 31.0 | 31.0 | 31.0 | 31.0 | 31.0 | 1 | 31.0×300 |
| 2 | 11 | 300 | **0** | 0.000% | 130.9933 | 131.0 | 131.0 | 131.0 | 130.0 | 131.0 | 2 | 131.0×298 |
| 2 | 12 | 300 | **0** | 0.000% | 157.3033 | 157.0 | 157.0 | 157.0 | 157.0 | 166.0 | 4 | 157.0×285 |
| 2 | 17 | 300 | **0** | 0.000% | 217.3167 | 218.0 | 218.0 | 218.0 | 41.0 | 218.0 | 3 | 218.0×295 |
| 2 | 18 | 300 | **0** | 0.000% | 230.8533 | 231.0 | 231.0 | 231.0 | 223.0 | 231.0 | 3 | 231.0×294 |

### 5.2 每策略种子（1,200 条）

| 策略种子 | n | invalid | success | 成功率 | 均值 | 中位数 | Q1 | Q3 | min | max | distinct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1200 | 0 | **1** | 0.083% | 102.6900 | 81.0 | 36.0 | 155.0 | 30.0 | 300.0 | 103 |
| 1 | 1200 | 0 | **0** | 0.000% | 86.7625 | 80.5 | 34.8 | 133.2 | 31.0 | 160.0 | 7 |
| 2 | 1200 | 0 | **0** | 0.000% | 184.1167 | 166.0 | 131.0 | 219.2 | 41.0 | 231.0 | 12 |

### 5.3 每 dev 窗口（3 种子合并，900 条）

| dev 窗口 | n | success | 成功率 | 均值 | 中位数 | distinct |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | 900 | **0** | 0.000% | 114.0367 | 125.0 | 48 |
| 12 | 900 | **0** | 0.000% | 153.3967 | 155.0 | 26 |
| 17 | 900 | **1** | 0.111% | 126.3122 | 188.0 | 34 |
| 18 | 900 | **0** | 0.000% | 104.3467 | 31.0 | 35 |

### 5.4 池化（3,600 条）

| n | invalid | success | 成功率 | 均值 | 中位数 | Q1 | Q3 | min | max | distinct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3600 | 0 | **1** | 0.028% | 124.5231 | 131.0 | 36.0 | 157.0 | 30.0 | 300.0 | 110 |

### 5.5 纯计数并排（**不做检验**）

* 有成功的 dev 窗口：**1/4** → `[(11, 0), (12, 0), (17, 1), (18, 0)]`
* 有成功的策略种子：**1/3** → `[(0, 1), (1, 0), (2, 0)]`

> 以上两行只是两个计数的并排；P1 的稳健性判定属于独立分析代理。

### 5.6 有效性控制（**不是判定臂**）

**(i) 零步控制**：把 v4.5.0 的监督 ckpt 交给**同一套 runner**、不学习（`--episodes 1200`、`mode eval`）在 dev 上评测。它回答的是「评测口径有没有问题」，不是本轮任何一条判据。

| 种子 | n | success | 成功率 | 均值 | 中位数 | distinct |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1200 | 192 | 16.000% | 115.3558 | 56.5 | 170 |
| 1 | 1200 | 135 | 11.250% | 99.0767 | 51.0 | 175 |
| 2 | 1200 | 109 | 9.083% | 109.3242 | 64.5 | 207 |
| **池化** | 3600 | **436** | **12.111%** | **107.9189** | 54.0 | 246 |

→ 零步 **436/3600**（12.111%）与 v4.5.0 自己报的 484/3,600（13.44%）同量级；同一评测口径下，本轮的微调权重是 1/3600。

**(ii) 确定性复算**：把 dev 窗口 17 的 300 条（RL 种子 1）重跑一遍，逐条比较（只排除 `wall_s`/`spawn_ms`/`spawn_reply` 里的引擎 pid 与排程序号 `episode`）。

| 项 | 值 |
| --- | --- |
| 比较条数 | 300 |
| 逐条相同 | **300** |
| 有差异的条数 | 0 |
| 差异字段统计 | `{}` |
| 两次的 `return_decisions` 分布 | distinct 1 vs 1；min/max 36.0/36.0 vs 36.0/36.0 |

→ 300/300 逐条相同：dev 上这种「几乎每个窗口都落到同一个存活长度」的行为是**策略自身的性质**，可以逐位复现，不是运行时噪声。

---

## 6. 与父路线的原始计数并排（**不做检验**）

| 臂 | n | success | 成功率 | 均值 | 中位数 |
| --- | --- | --- | --- | --- | --- |
| `C-fair`（v4.3.2，均匀随机） | 1200 | 14 | 1.167% | 72.2875 | 53.0 |
| v4.3.3 `repair`（dev 3,600） | 3600 | 145 | 4.028% | 75.1022 | 43.0 |
| v4.4.0 `terminal`（随机初始化，dev 3,600） | 3600 | 161 | 4.472% | 89.3356 | 46.0 |
| v4.5.0 CF 监督（greedy，dev 3,600） | 3600 | 900 | 25.000% | 163.2500 | 162.0 |
| v4.5.0 CF 监督（stochastic，dev 3,600） | 3600 | 484 | 13.444% | 108.2825 | 53.0 |
| **v4.7.0 BCRL（监督初始化 + terminal，dev 3,600）** | 3600 | **1** | **0.028%** | **124.5231** | 131.0 |

> 上表每一行都是从**各自 evidence 里的原始 JSONL** 重算的（见 `diagnostics.json` 的 `reference_arms[*].sources[*].sha256`），**没有**沿用 RUN.md 里的转述数字。预注册 §1 冻结引用的是 `C-fair` 1.167%、v4.4.0 4.472%/均 89.34、v4.5.0 stochastic 13.44%；本轮重算值与之一致（差异只在小数末位）。

### 6.1 三种子的并排（纯计数）

| RL 种子 | 本轮训练 success | 本轮 dev success | 本轮 dev 均值 |
| --- | --- | --- | --- |
| 0 | 553/4000（train） | 1/1200 | 102.6900 |
| 1 | 58/4000（train） | 0/1200 | 86.7625 |
| 2 | 279/4000（train） | 0/1200 | 184.1167 |

v4.4.0 / v4.5.0 的逐种子计数见 `diagnostics.json` 的 `reference_arms.*`（两者都是 3×1,200 条）。

### 6.2 与预注册阈值并排（裸计数 + 冻结阈值，**不判定**）

阈值全部**照抄**预注册原文 §3；观测值来自 §5/§6 的原始计数。判定（P1–P4、S-*）属于独立分析代理。

| 预注册判据（原文阈值） | 本轮观测（裸计数） |
| --- | --- |
| P1(a) 有成功的 dev 窗口 ≥ 3/4 | 1/4（[17]） |
| P1(b) 有成功的 RL 种子 ≥ 2/3 | 1/3（[0]） |
| P1(c) 池化成功率 > 1.167%（`C-fair` 14/1,200） | 1/3600 = 0.028% |
| P3(i) 池化成功率 ≥ v4.5.0 stochastic 的 13.44%（484/3,600） | 1/3600 |
| P3(ii) 覆盖 ≥ 3/4 dev 窗口 | 1/4 |
| P4 池化成功率 ≥ v4.4.0 的 4.472% 且均值 ≥ 89.34 | success 1/3600；均值 124.5231 |
| S-degrade 阈值：池化成功率 < 4.472% | 1/3600 = 0.028% |

---

## 7. 音频与进程合规（AGENTS.md §9.3）

| 项 | 值 |
| --- | --- |
| 私有 data 目录的 `th08.cfg` | 每次启动引擎前由 `tools/rl/v400_make_cfg.py --out` 重新生成；运行器内 `build_private_data_dir` 是 fail-closed（不静音就拒绝启动） |
| 启动环境 | `SDL_AUDIODRIVER=dummy`；`DISPLAY`/`WAYLAND_DISPLAY` 未设（`exec.sh` 与运行器双重处理） |
| 本轮自己的 cfg 审计 | `th08.cfg` **43 个**：muted **43** / audible **0**；四字段全 0：**43/43**；尺寸错误 0 个 |
| 审计脚本 | `.tmp_v470_bcrl/audit_audio_self.py`（import 并调用 `v431_audio_cfg_audit.py::decode` 的同一套字节偏移，**不调用其 `main()`**，因此 `v4.3.1/evidence/R14/audio_cfg_audit.json` 未被覆盖） |
| 审计范围 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v470_bcrl`（只审本轮自己的目录，不写任何既有 audit JSON） |
| `/root/v400-data/game` | 只读、未写（运行器只从它复制/symlink `th08.dat`/`thbgm.dat`，`th08.cfg` 一律新生成） |

### 7.1 进程收尾

本轮**没有** `pkill -f`；每个命令只由运行器自己 SPAWN/QUIT 子进程，并在 `finally` 里关闭全部 parked 父进程。可验证断言：

```
pgrep -af th08-modern | grep -c '\.tmp_v470_bcrl'   # 必须为 0
```

生成本文件时的快照见 §9 的 `final_status`。

---

## 8. 运行器与 `touhou_rl/**`：**未改动**

| 项 | 值 |
| --- | --- |
| `tools/rl/v432_fork_arm.py` sha256（改动前 = 改动后） | `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b` |
| 改动前 / 改动后 | 同一个值；`git diff --stat -- tools/rl/v432_fork_arm.py` 与 `git status --porcelain tools/rl/v432_fork_arm.py` 见 §9 |
| 为什么不需要改 | `--learner terminal` 与 `--load-policy` 在 v4.4.0 收尾时**已经存在**；本轮要的载入断言用一个独立脚本调用运行器自己的 `make_arm()` 完成，所以**一行都没动**（连新增可选开关都没有，属最小改动） |
| `--lr` | 未传；运行器默认 `LR=3e-3`（= 预注册 §2 冻结值） |

---

## 9. 落盘文件与 sha256

正式证据在 `Document/Update/Alpha/v4.7.0/evidence/BCRL/`（源文件在 `.tmp_v470_bcrl/`）：

| 文件 | sha256 | bytes |
| --- | --- | --- |
| `audio_cfg_audit_self.json` | 749652e35d244b5d67fd528d5ec919c81bc8060baccf9bdddb288d181aa393ec | 13845 |
| `audit_audio_self.py` | 50fe3b635e0015c4a0d4ff234086d65244a5864434c8ad8c359f0a9c5827d17a | 4757 |
| `check_ckpt_chain.sh` | f9e7dfd593b99674b41fff33a392a67fe09dfbfbb0f332476cbc7735662a1805 | 1232 |
| `commands.tsv` | 6a949baed36848e38c5b75208079a5bf4fcd014a628bbdb8f70421353956122c | 4651 |
| `compare_det.py` | d474b1e05b86e30558eb1e1d400304abdd4c7ebf43c4ada809badedc222df459 | 4616 |
| `detcheck_compare.json` | 5340e5f8465ecf041483d80722d2558174c82442ea0fe15ff9443281b7087bde | 772 |
| `detcheck_seed1_w17.jsonl` | 48b4fa1417bdc7478932fde9afca5fd9247593fd02633fdb1aa64a1e4b800af0 | 260010 |
| `diagnostics.json` | 8bca5314e635e70e09a4ef40d160c3f6fe1326708c767da39d7441938db5d802 | 31210 |
| `diagnostics.py` | 3242728d64d3cc19033c74007b629368b3c31d8a17565f4df2e76106942474d0 | 12384 |
| `eval_armA_seed0.jsonl` | 1b31e1b077eacfe8f498961e85462df5839df2fb11c4d4ff7dbc82714ecb4b35 | 1042278 |
| `eval_armA_seed1.jsonl` | ae67a4f7552ec527f8c1fa24c3d5098feab34962827e861d5ecc8ebb03cfea04 | 1041428 |
| `eval_armA_seed2.jsonl` | cc4daea9e14fd081f82774ba969695f9de9b1de36894b8e7f050b3d055272574 | 1043646 |
| `exec.sh` | fc5a60427febb719b3a5c32862a00d27bfffbcd147b6e51d0bcf3d7b50822982 | 1446 |
| `fidelity_v470.json` | 6ed7a7109fd57d9922d8c2fabe434e5b4d46a405634731a9f01e6105e195ec0c | 26403 |
| `final_status.txt` | 67402fe6da7b9b9221092650da3e73d0252389bb07ec262365beb07addae4ce3 | 14089 |
| `init_assertions.json` | 95009c496268afafe0eb5da057e41703900b6b45a860e7c918c36894f0f728ee | 18815 |
| `make_negctl.py` | e815f51884a5970b810519705cf736299d47fe5f97c551bf619b1e353a3a60d6 | 1499 |
| `make_run_md.py` | 4a8e7451ac5d55004baf5b4f10fe83c3f12d9d5418160bf51640484afb352339 | 37611 |
| `negctl_logs.txt` | a677610ffb61594b03a315f22e5b38d403df3bd4b5cb5f44001670df05822861 | 10934 |
| `progress.sh` | 342695a76292aa607b360863ba1726452145b8de73266d33ebd6e0ceda5dbee3 | 832 |
| `publish.py` | 142ea943eaf3c5fb0f5122efb7efef1c1ef1906a590d51a0653d2b7033c19377 | 6612 |
| `run_controls.sh` | 749bf26ae2ed46efe43bee5aa2a56400cabc66c77689195c233c6f92800535ba | 2212 |
| `run_e2e_init.sh` | d002f168ef19cd3a69c1d88d24379e275a62bf0cafa80d50b66ae59fc7a4c86e | 975 |
| `run_eval_all.sh` | 7532c5dc31bd3e32d197225792f643999b1c18dc454ebf70dd239af904aa9187 | 1573 |
| `run_negctl.sh` | 16c420e562d13efca5081a230917d7838579cf3401a77a0c7f4982a4fda8454d | 1268 |
| `run_train_all.sh` | f8b27516462c13785cbb797595da85ab9965b0fb0e158333a207ef2660353a48 | 1823 |
| `train_seed0.jsonl` | 0db9fb480a8d35a07a303881b5976a75d3da404a8fd6405af91a4851420d3390 | 3342500 |
| `train_seed1.jsonl` | 91776bb80d48280da90af1b2d283ddfdce01820354cdbb21fcaf329831fd5dca | 3474543 |
| `train_seed2.jsonl` | 81234a8dc113651aad8422c942e3bd8b60a58abb47bb1eb03d446820921574a7 | 3413399 |
| `v470_init_assert.py` | 61614278a3bfdf8438d885d0ecdf1fc3cab573bf962d507dc5ed296bbd59c59b | 16953 |
| `verify_run_md.py` | ac4a1eda74f5c52301707df38061e3ac3d139fb9a0c5ae6e3b6c3895860f78b4 | 5900 |
| `zerostep_eval_seed0.jsonl` | 99e60f7d42be5ffbbc0a2c4817072547a8431f4a72ec9fbec2ab37e027b3ff8c | 991027 |
| `zerostep_eval_seed1.jsonl` | 5d5c71ccb187625314d520165d50f6239ab183494ba3abd78442bca83fbdcf12 | 1006152 |
| `zerostep_eval_seed2.jsonl` | 6f2b0e589f156dcabf0da590f7eb1a2545115ed6456892fbdbe1b438eb757d08 | 1013660 |

`manifest.json` 登记全部发布文件的 sha256（含 `RUN.md` 自身；`manifest.json` 自己的 sha256 按惯例不写入自身）。

checkpoint（**留在 `.tmp_v470_bcrl/`，不进 `Document/`**，登记 sha256 备查）：

| 路径 | sha256 | bytes |
| --- | --- | --- |
| `.tmp_v470_bcrl/bcrl_seed0.pt` | 3313b912fc16374ce1022445d9fb43293250e1936d60358c4169205de2e01cbe | 34619 |
| `.tmp_v470_bcrl/bcrl_seed1.pt` | 7c0c522ceb2826c48b934dc00e4015b61df8b6330150f0977e092dccbe6bae11 | 34619 |
| `.tmp_v470_bcrl/bcrl_seed2.pt` | 1f605e0b1ad68b3f87bf66d0440d50d5106e875ec900793781f0d5087e4a9087 | 34619 |
| `.tmp_v470_bcrl/e2e_init/ep0_seed0.pt` | 4feef8a2bb06b3ee8c72a260a206216d6848ffaea74963bae50079445ab9432b | 34609 |
| `.tmp_v470_bcrl/e2e_init/ep0_seed1.pt` | 254836f04db82b584883f2af397ea71a94293728f835a9113a7657122db3e7ec | 34609 |
| `.tmp_v470_bcrl/e2e_init/ep0_seed2.pt` | 4bf6172482acaacbe514ebfac95189f74dcfaa66b6e348f26ece5dc0e6c61e75 | 34609 |

载入的监督 ckpt（只读，来自 v4.5.0）：

| 路径 | sha256 | bytes |
| --- | --- | --- |
| `.tmp_v450_cf/ckpt/seed0/round2.pt` | `4abee069d087872e0a2d726cc975850d760e90a705ddcbee60ea91268e5e61dc` | 34387 |
| `.tmp_v450_cf/ckpt/seed1/round2.pt` | `a93746bb5d123165e77e0271edfc1efcdb21931e9e2d706e5a22d613c5476ca4` | 34387 |
| `.tmp_v450_cf/ckpt/seed2/round2.pt` | `c69960fcbbd888e9b252d3fa685c22a6730f8dd637dcfc9edab45491d218fa01` | 34387 |

---

## 10. 偏差清单（判据的一部分）

1. **`--work-dir` 指到 `.tmp_v470_bcrl/work`**（默认 `.tmp_v432_arm`）。原因：本轮允许写的目录是 `.tmp_v470_bcrl/**`，把日志/私有 data 目录/`gate.json` 全收在自己的目录里，不污染 v4.3.x/v4.4.0/v4.5.0 的产物。**不影响**任何 episode 数值。
2. **运行器一行未改，也没有新增 `--init-assert` 开关**：载入断言改成独立脚本 `.tmp_v470_bcrl/v470_init_assert.py`（import 运行器并调用它的 `make_arm()`）。这比给运行器加开关更保守——`tools/rl/v432_fork_arm.py` 的 sha256 与 v4.4.0 收尾时**完全相同**，所以不存在「改前/改后 diff」。
3. **多加了一步预注册没要求的复核**：`--episodes 0` 的端到端载入检查（§3.1）与 3 条 S-init 负对照（§3.2）。零 episode 不产生任何实验数值，只是把同一断言换成真实 CLI 走一遍，不改变判据。
4. **训练/评测的 3 个种子并行**（与 v4.4.0 同口径），各自独立 `--tag`，所以 `runs/<tag>/summary.json` 不互相覆盖。
5. **`--mode eval --episodes 1200` 是总条数**（4 窗 × 300），不是每窗 1,200；每 (种子, 窗口) 恰好 300 条（§5.1 的 n 列可核）。
6. **`negctl-*` 的 rc=1 不是失败**，是 S-init 要求的 fail-closed 行为（§3.2）。三条负对照用的坏 ckpt 生成在 `.tmp_v470_bcrl/negctl/`（`bad_shape.pt` 32→16→18、`extra_key.pt` 多个 `net.9.weight`），不碰任何既有资产。
7. **本轮没有做的事**：Fisher / 置换 / 置信区间 / P1–P4 / S-* 的**判定**。按任务书「不做统计推断」，留给独立分析代理。
8. **`pgrep -c th08-modern` 的全局口径**：本机上可能有别的代理的引擎进程；本轮可验证的断言是「属于 `.tmp_v470_bcrl/` 的引擎进程数 = 0」，并对归属做了快照（§7.1、§9 的 `final_status`）。**没有**对别人的进程做任何操作。
9. **别的代理同时在写它们自己的目录**：`final_status.txt` §3 里 `v4.4.0` / `v4.5.0` / `v4.6.0` 的最新 mtime 晚于本轮开始时刻，是因为 (a) v4.4.0/v4.5.0 的**分析代理**在 19:49 发布了 `evidence/TERM/analysis.json`、`evidence/CF/CROSS_ROUND.md`，(b) v4.6.0 的 MA 轮仍在写（`.tmp_v480_hz` 的采集进程在跑）。`final_status.txt` §3b 把「晚于本轮开始时刻」的文件逐个列出来了，**其中的路径没有一个属于本轮**；本轮自己的写入只落在 `.tmp_v470_bcrl/**` 与 `Document/Update/Alpha/v4.7.0/**`（§11.1）。

---

## 11. 合规自检

* 未改 `Document/Update/Alpha/v4.3.x|v4.4.0|v4.5.0|v4.6.0/**`、任何预注册、`touhou_rl/**`、`/root/Touhou_RL/third_party/**`（这些树里晚于本轮开始时刻的mtime 属于**别的代理**，见 §10 第 9 条与 `final_status.txt` §3b 的逐文件清单）；
* 未改 `tools/rl/v432_fork_arm.py`（sha256 与 v4.4.0 收尾相同）；
* 未 `git add` / `commit`；未删除/移动/覆盖 `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、`.tmp_v450_cf/**`、`/root/v400-data`、既有 checkpoint、引擎二进制、既有 evidence JSON；
* 新增的全部路径只有：`Document/Update/Alpha/v4.7.0/**`、`.tmp_v470_bcrl/**`；
* 未 `pkill -f`；每个命令只由运行器自己 SPAWN/QUIT 子进程；
* 没有编造/补数：所有表格来自 `commands.tsv`、`fidelity_v470.json`、`init_assertions.json`、`diagnostics.json`、`*.jsonl` 与 `audio_cfg_audit_self.json`。

### 11.1 本轮**实际写过**的全部路径（可复核）

```
.tmp_v470_bcrl/**                                  （本轮全部运行产物、日志、脚本、私有 data 目录）
Document/Update/Alpha/v4.7.0/evidence/BCRL/**      （本轮正式证据）
```

引擎 sha256 由运行器每次启动前校验 = `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`（`check_engine_binary`，不符即拒跑）。

### 11.2 `git status` 侧的核对（只读）

`git status --porcelain tools/rl/v432_fork_arm.py` 见 §9 的 `final_status.txt`；`tools/rl/v432_fork_arm.py` 的 sha256 是本文件最直接的证据。

