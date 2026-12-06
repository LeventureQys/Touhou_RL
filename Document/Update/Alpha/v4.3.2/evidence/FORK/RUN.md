# v432-FORK-001 正式执行记录（RUN.md）

> 本文件由**执行代理**在实验跑完后立即写入，内容全部来自落盘的原始产物（JSONL / JSON / run.log /
> commands.tsv），不含手抄数字。**本文件不做假设检验**：H1/H2、Holm、置换检验、`S2` 判定属于独立
> 分析轮次；这里只给样本量、描述性统计（均值/中位数/四分位/survived 计数）、门结果、命令与退出码。

| 项 | 值 |
| --- | --- |
| 预注册 | `Document/Update/Alpha/v4.3.2/PREREGISTRATION_FORK_001.md`（FROZEN；本次执行时的文件 sha256 见 §1.3） |
| 执行窗口（本地 +0800） | 2026-11-21T13:29:12 → 14:44:36（记录到的墙钟合计 **4,227.848 s = 70.46 min / 26 条命令**） |
| 执行环境 | WSL2，`/root/v400-venv/bin/python`（Python 3.10.12，torch 2.14.1），引擎 `rl_v3/th08-modern` sha256 `691bfd77…` |
| 运行器 | `tools/rl/v432_fork_arm.py`，sha256 `44b1fad24720479e51c0c90bb2bb1d1400ba684ddea4455e2ae6fc46b73d195a`（**未改动**，见 §12 N-9） |
| 退出码 | 26/26 `rc=0`（逐条见 §3）；无任何 chunk 失败 |
| invalid | 训练 12,000 条 + dev 3,600 条 + cfair 1,200 条 + 常量 144 格 = **16,944 条记录，`invalid` 0 条** |
| 引擎残留 | 全部结束后 `pgrep -c th08-modern` = **0**（见 §10.4） |

---

## 1. 输入与完整性

### 1.1 冻结参数（照抄预注册 §3，未被本次执行改动）

| 项 | 值 |
| --- | --- |
| 训练窗口 `--seeds` | `13,14,15,16` |
| dev 窗口 `--seeds` | `11,12,17,18`（与训练窗口不交） |
| 决策上限 / 每决策帧 | `--decisions 300` / 2 帧（runner 常量 `DECISION_FRAMES=2`） |
| PARK 帧 | 引擎 frame **8663**（runner 常量 `PREFIX_FRAMES=8663`，`TARGET_FRAME=8664`） |
| 臂 A | `--mode train`，`--policy-seed 0/1/2`，每种子 **4,000** episode |
| dev 评测 | `--mode eval`，3 个策略种子 × 4 个 dev 窗口 × 300 episode/窗口 = **3,600** |
| `C-fair` | `--mode cfair`，4 个 dev 窗口 × 300 = **1,200** |
| 恒定动作 | 18 候选 × 8 窗口 = **144** 格，确定性、每格 1 次 |

### 1.2 观测/模型/更新的来源（未被本次执行改动）

`tools/rl/v431_arm_a.py::build_features`（106 维）与 `::Policy` 由 runner 直接 `import`；
REINFORCE 更新块 `adv=(ret−baseline)/300`、baseline EMA 0.95/0.05、`loss=−(mean(logp)·adv)`、
Adam `lr=3e-3`、梯度裁剪 1.0 —— runner 文件内注明逐字复制自 `v431_arm_a.main:290-302`，
本次执行**没有**任何 `--lr` 覆盖（见 §3 的 argv：12 条 runner 命令均未传 `--lr`）。

### 1.3 预注册文件哈希不一致（必须登记）

| 项 | 值 |
| --- | --- |
| 当前文件 | 12,689 字节，sha256 `8b4b698e9fbc815c3540ee385d71330323231128187d13f1edafbe2dc2475594` |
| 文件 mtime | **2026-11-21 13:28:00 +0800** |
| `evidence/FORK/FIDELITY.json` / `FIDELITY.md` 记录的哈希 | `80bb52f9c95dc9614682e47ad85d019c3e7d873a24b19d178aca81028bf87c95`（该证据包生成于 **13:24:21**） |
| 是否行尾/BOM 造成的假差异 | **否**：CRLF→LF、UTF-8 重编码、加 BOM 三种归一化后哈希均不等于该记录值（`.tmp_v432_arm/prereg_sha_check.json`） |
| git 基线 | 无：整个 `Document/Update/Alpha/v4.3.2/` 在 `git status` 里是 `??`（未跟踪），`git show HEAD:…` 报 pathspec 不存在，因此**无法取 diff** |

**结论（只陈述事实，不下判断）**：预注册文件的 mtime 比 FIDELITY 证据包晚 3 分 39 秒，
其当前 sha256 与证据包记录的 sha256 不同；磁盘上找不到旧版本副本（已检索 `.tmp_v432_evidence/`、
`.tmp_v432_arm/`）。本次执行针对的是 **13:29 读到、mtime 13:28:00、sha256 `8b4b698e…` 的那一版**，
§3 的窗口/样本量/决策上限与 §2 的门判据均按该版本原文执行，原文摘录见 §2/§4。
若分析轮次需要判定"判据是否被改过"，需要预注册作者提供旧版或版本记录；执行轮次无法从现有产物推出。

---

## 2. `--episodes` 的真实语义与实跑数量

**语义 = 总 episode 数（不是每窗口数）。** 证据在 runner 的 schedule 构造：

```python
# tools/rl/v432_fork_arm.py:1309-1313
schedule = [(episode, windows[episode % len(windows)], ...)
            for episode in range(int(args.episodes))]
```

即 episode `i` 落在 `windows[i % len(windows)]`，总数恰好是 `--episodes`。因此按预注册的
目标数换算如下（**实际入参写在第三列**）：

| 组 | 预注册目标 | 换算 | 实跑 `--episodes` | 实际每窗口 | 实际总数 |
| --- | --- | --- | ---: | ---: | ---: |
| 臂 A 训练（每策略种子） | 4,000（4 窗轮转，每窗 1,000） | 4,000 就是总数 | **4000** | 1,000 | **4,000** × 3 种子 = 12,000 |
| dev 评测（每策略种子） | 300 × 4 窗 = 1,200 | 300×4 | **1200** | 300 | **1,200** × 3 种子 = **3,600** |
| `C-fair` | 300 × 4 窗 = 1,200 | 300×4 | **1200** | 300 | **1,200** |
| 恒定动作 | 18 候选 × 8 窗 × 1 | `--sweep-constants` 一次调用 = 18×窗口数 | **1**（runner 强制） | 18 候选各 1 | 72（train 4 窗）+ 72（dev 4 窗）= **144** |

**与预注册目标数的核对（按 JSONL 实际行数，不按入参）**：

| 文件 | 行数 | 每窗口行数 | 期望 |
| --- | ---: | --- | --- |
| `train_seed0/1/2.jsonl` | 4,000 / 4,000 / 4,000 | 13/14/15/16 各 1,000 | 4,000 ✓ |
| `eval_armA_seed0/1/2.jsonl` | 1,200 / 1,200 / 1,200 | 11/12/17/18 各 300 | 300×4 ✓ |
| `eval_cfair.jsonl` | 1,200 | 11/12/17/18 各 300 | 300×4 ✓ |
| `constants_train.jsonl` + `constants_dev.jsonl` | 72 + 72 | 每窗 18 个候选各 1 | 18×8 = 144 ✓ |

> 结论：**样本量与预注册 §3.2/§3.3 完全一致**；`--episodes` 的"总数"语义没有造成任何样本量偏差。
> 唯一需要写明的是：文档里的 `--episodes 1200`（评估）与 `--episodes 4000`（训练）**不是**同一口径的
> "每窗口数"，见上表换算。

---

## 3. 命令、退出码、墙钟（26/26 `rc=0`）

每条命令都由 `.tmp_v432_arm/step.py` 启动：它 `cd` 到仓库根、设
`PYTHONPATH=/mnt/d/WorkShop/Touhou_RL`、`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、
`SDL_AUDIODRIVER=dummy`、`unset DISPLAY WAYLAND_DISPLAY`，把 stdout+stderr **追加**到
`.tmp_v432_arm/run.log`，并把 `ts_local / label / argv / cwd / rc / wall_s / log / env` 追加到
`.tmp_v432_arm/commands.tsv`（机读原件，26 行）。

| # | 开始（+0800） | label | rc | wall (s) |
| ---: | --- | --- | ---: | ---: |
| 1 | 13:29:12 | `chunk0_cfg_preflight` | 0 | 1.247 |
| 2 | 13:29:16 | `chunk0_fidelity` | 0 | 4.398 |
| 3 | 13:29:24 | `chunk0_train` | 0 | **1,128.940** |
| 4 | 13:48:37 | `chunk0_eval` | 0 | 206.158 |
| 5 | 13:52:14 | `chunk1_cfg_preflight` | 0 | 1.732 |
| 6 | 13:52:15 | `chunk1_fidelity` | 0 | 4.211 |
| 7 | 13:52:23 | `chunk1_train` | 0 | **1,206.749** |
| 8 | 14:12:53 | `chunk1_eval` | 0 | 340.577 |
| 9 | 14:18:44 | `chunk2_cfg_preflight` | 0 | 1.981 |
| 10 | 14:18:46 | `chunk2_fidelity` | 0 | 4.077 |
| 11 | 14:18:52 | `chunk2_train` | 0 | **931.876** |
| 12 | 14:34:46 | `chunk2_eval` | 0 | 275.794 |
| 13 | 14:39:31 | `chunkD_cfair` | 0 | 69.179 |
| 14 | 14:40:47 | `chunkC_constants_train` | 0 | 16.858 |
| 15 | 14:41:03 | `chunkC_constants_dev` | 0 | 17.741 |
| 16 | 14:41:25 | `chunkE_constants_json` | 0 | 0.048 |
| 17 | 14:41:27 | `chunkF_descriptives` | 0 | 0.274 |
| 18 | 14:41:33 | `chunkF_distinct` | 0 | 0.263 |
| 19 | 14:41:59 | `chunkF_collapse` | 0 | 0.241 |
| 20 | 14:42:18 | `chunkF_collapse_fingerprint` | 0 | 0.255 |
| 21 | 14:42:31 | `chunkG_audio_audit` | 0 | 14.844 |
| 22 | 14:43:11 | `prereg_sha_check` | 0 | 0.034 |
| 23 | 14:43:35 | `chunkH_gate_facts` | 0 | 0.025 |
| 24 | 14:43:50 | `chunkI_pooled` | 0 | 0.136 |
| 25 | 14:44:36 | `chunkJ_verify_gate_logs` | 0 | 0.171 |
| 26 | 14:44:36 | `chunkJ_verify_park_frames` | 0 | 0.039 |

### 3.1 12 条 runner 调用的完整 argv（逐字来自 `commands.tsv`）

```text
--mode fidelity --out .tmp_v432_arm/fidelity_seed0.json --tag chunk0-fidelity
--mode train    --seeds 13,14,15,16 --policy-seed 0 --episodes 4000 --decisions 300 --out .tmp_v432_arm/train_seed0.jsonl --ckpt .tmp_v432_arm/armA_seed0.pt --tag chunk0-train
--mode eval     --seeds 11,12,17,18 --policy-seed 0 --episodes 1200 --decisions 300 --load-policy .tmp_v432_arm/armA_seed0.pt --out .tmp_v432_arm/eval_armA_seed0.jsonl --tag chunk0-eval
--mode fidelity --out .tmp_v432_arm/fidelity_seed1.json --tag chunk1-fidelity
--mode train    --seeds 13,14,15,16 --policy-seed 1 --episodes 4000 --decisions 300 --out .tmp_v432_arm/train_seed1.jsonl --ckpt .tmp_v432_arm/armA_seed1.pt --tag chunk1-train
--mode eval     --seeds 11,12,17,18 --policy-seed 1 --episodes 1200 --decisions 300 --load-policy .tmp_v432_arm/armA_seed1.pt --out .tmp_v432_arm/eval_armA_seed1.jsonl --tag chunk1-eval
--mode fidelity --out .tmp_v432_arm/fidelity_seed2.json --tag chunk2-fidelity
--mode train    --seeds 13,14,15,16 --policy-seed 2 --episodes 4000 --decisions 300 --out .tmp_v432_arm/train_seed2.jsonl --ckpt .tmp_v432_arm/armA_seed2.pt --tag chunk2-train
--mode eval     --seeds 11,12,17,18 --policy-seed 2 --episodes 1200 --decisions 300 --load-policy .tmp_v432_arm/armA_seed2.pt --out .tmp_v432_arm/eval_armA_seed2.jsonl --tag chunk2-eval
--mode cfair    --seeds 11,12,17,18 --policy-seed 0 --episodes 1200 --decisions 300 --out .tmp_v432_arm/eval_cfair.jsonl --tag chunkD-cfair
--mode constant --sweep-constants --episodes 1 --seeds 13,14,15,16 --out .tmp_v432_arm/constants_train.jsonl --tag chunkC-constants-train
--mode constant --sweep-constants --episodes 1 --seeds 11,12,17,18 --out .tmp_v432_arm/constants_dev.jsonl --tag chunkC-constants-dev
```

（每条前面都是 `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py`。）

### 3.2 runner 自报的成本（`runs/<tag>/summary.json`）

| tag | run_wall (s) | mean_episode (s) | mean_frames | gate_wall (s) |
| --- | ---: | ---: | ---: | ---: |
| `chunk0-train` | 1,128.132 | 0.2761 | 318.39 | 3.640 |
| `chunk0-eval` | 205.760 | 0.1578 | 185.50 | 3.561 |
| `chunk1-train` | 1,206.273 | 0.2958 | 348.28 | 3.661 |
| `chunk1-eval` | 340.197 | 0.2693 | 345.03 | 3.515 |
| `chunk2-train` | 931.440 | 0.2273 | 271.49 | 3.611 |
| `chunk2-eval` | 275.413 | 0.2158 | 270.28 | 3.600 |
| `chunkD-cfair` | 69.057 | 0.0454 | 146.03 | 3.605 |
| `chunkC-constants-train` | 16.778 | 0.0613 | 203.61 | 3.577 |
| `chunkC-constants-dev` | 17.608 | 0.0694 | 224.38 | 3.528 |

> 预注册 §5 估 0.15 s/episode、训练 30 min；实测训练均值 0.227–0.296 s/episode（策略变长后
> episode 更久），三次训练合计 **54.4 min**。**未改样本量，只延长墙钟**（预注册 §3.2 允许）。

---

## 4. 保真门（预注册 §2）—— 每个 chunk 开头各跑一次，全部 PASS

`--mode fidelity` 只接受 seed 12（R24 唯一有真值的窗口，runner `assert_windows` 强制），
每次落到 `.tmp_v432_arm/fidelity_seed<k>.json`（**未覆盖** §6 的 `evidence/FORK/FIDELITY.json`）。

### 4.1 五条断言（三次运行逐条相同，原文引用）

| # | 断言 | 原文回执 / 实测值 | 结果 |
| --- | --- | --- | --- |
| 1 | `HELLO` 回 `role=shadow` | `OK hello proto=1 harness=1 role=shadow frames=0` | **PASS ×3** |
| 2 | `DEBUG` 回 `threads=1`（PARK 前后各一次） | 前：`OK curState=2 setupState=0 subthread=0 globals=1 stage=0 difficulty=1 shot=0 isReplay=0 isDemo=0 threads=1 frames=8663`<br>后：同串，`threads=1 frames=8663`<br>末：`threads=1 frames=8664` | **PASS ×3** |
| 3 | 走完 frame=8663 时逐帧 hash 与 S1c 录制值相等 | `hash_checks=2165`、`hash_mismatches=0`、`first_mismatch=null`、`final_frame=8663`、RESET hash `83d953750afaea5a` = 录制帧 0（`reset_hash_expected` 同值） | **PASS ×3**（2,165/2,165，0 不符） |
| 4 | 18 个恒定动作 `first_death_offset` = R24 的 18/18 | `[195,124,58,306,286,201,315,310,176,256,118,60,361,286,269,520,391,304]`，`matched=18/18` | **PASS ×3** |
| 5 | `PARK` 回 `OK park=1 … frame=8663` | seed0 `OK park=1 template=1 pid=426 frame=8663`；seed1 `… pid=6022 frame=8663`；seed2 `… pid=11979 frame=8663` | **PASS ×3** |

三次运行的 `created_at` / `wall_s` / `all_pass`：

| 文件 | created_at | wall_s | all_pass | error | deviations |
| --- | --- | ---: | --- | --- | --- |
| `.tmp_v432_arm/fidelity_seed0.json` | 2026-11-21T13:29:17+0800 | 3.732 | **true** | null | `[]` |
| `.tmp_v432_arm/fidelity_seed1.json` | 2026-11-21T13:52:16+0800 | 3.610 | **true** | null | `[]` |
| `.tmp_v432_arm/fidelity_seed2.json` | 2026-11-21T14:18:47+0800 | 3.558 | **true** | null | `[]` |

### 4.2 额外（不属于 §2、但同一路径上重证）的两项

| 项 | 三次运行的实测值 |
| --- | --- |
| 同 mask 两次 SPAWN 逐位一致 | cand0（mask 1）：`frames_compared=196`、`hash_mismatches=0`、`offsets_equal=true`；cand15（mask 101）：`521` 帧、`0` 不符、`offsets_equal=true` |
| 父进程未被 PARK/SPAWN 扰动 | PARK+18 子运行之后 `OK advanced=1 frame=8664 hash=3ee412312d87c336`，与录制帧 8664 的 hash 相同（`match=true`） |
| 引擎二进制 | `sha256=691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`，`match=true` |
| 启动环境 | `SDL_AUDIODRIVER=dummy`、`DISPLAY=None`、`WAYLAND_DISPLAY=None`；私有 `th08.cfg` 60 字节、`musicMode/playSounds/musicVolume/sfxVolume` 全 0、sha256 `cc062cfb…f9fd2c14` |

### 4.3 9 次非 fidelity 调用里的逐窗口复检（36 个父进程）

`--mode train/eval/cfair/constant` 对**每个窗口**都重做前缀/PARK/线程检查（runner 主循环）。
从 `runs/<tag>/run.log` 逐行核对（`.tmp_v432_arm/verify_gate_logs.sh`、`verify_park_frames.sh`）：

| 检查 | 结果 |
| --- | --- |
| `prefix 2165 checkpoints, 0 mismatches, final frame 8663` | **36/36** 窗口全部如此（`bad_prefix=0`） |
| `PARK -> OK park=1 template=1 pid=… frame=8663` | **36/36** 条 PARK 回执 frame=8663（`VERDICT: all 36 PARK replies are frame=8663`） |
| `HELLO role != shadow` / `DEBUG threads != 1` | **0** 次（`bad_role=0`、`bad_threads=0`） |

---

## 5. 训练曲线（`train_seed{0,1,2}.jsonl`，每组 4,000 条，全部 valid）

| 策略种子 | n | invalid | survived | 均值 | 中位数 | Q1 | Q3 | min | max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4,000 | 0 | **593**（14.82%） | 158.4917 | 146.0 | 102.0 | 205.0 | 32.0 | 300.0 |
| 1 | 4,000 | 0 | **58**（1.45%） | 173.3135 | 216.0 | 84.0 | 218.0 | 29.0 | 300.0 |
| 2 | 4,000 | 0 | **0**（0.00%） | 134.9863 | 137.0 | 122.0 | 144.0 | 33.0 | 293.0 |

前 1/3 / 后 1/3 / 末 100 条 / 最末一条（`n_per_third = 1,333`）：

| 种子 | 前 1/3 均值 | 后 1/3 均值 | 后−前 | 末 100 均值 | 最后一条 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 185.425 | 120.778 | **−64.647** | 120.50 | 176.0 |
| 1 | 152.355 | 186.049 | **+33.694** | 186.25 | 216.0 |
| 2 | 134.583 | 135.196 | **+0.613** | 135.25 | 120.0 |

每窗口（各 1,000 条；括号内为该窗口 survived 次数）：

| 种子 | window 13 | window 14 | window 15 | window 16 |
| ---: | --- | --- | --- | --- |
| 0 | 110.014 (164) | 172.906 (136) | 153.188 (156) | 197.859 (137) |
| 1 | 59.876 (5) | 200.019 (18) | 222.307 (9) | 211.052 (26) |
| 2 | 135.416 (0) | 144.371 (0) | 138.280 (0) | 121.878 (0) |

> 说明：seed 0 的曲线是**下降**的（前 1/3 185 → 后 1/3 121），seed 1 上升，seed 2 平台。
> 这条差异的来源见 §9.1：三个策略都塌成了**单一恒定动作**，而那个动作在不同窗口的存活长度不同，
> 所以"训练曲线"反映的是窗口轮转顺序，不是学习改进。该判断属于事实描述，是否构成"训练失败"
> 由分析轮次界定。

---

## 6. dev 评测（`eval_armA_seed{0,1,2}.jsonl`，各 1,200 条，300/窗口）

### 6.1 每策略种子

| 种子 | n | invalid | survived | 均值 | 中位数 | Q1 | Q3 | min | max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,200 | 0 | **0** | 92.0000 | 97.0 | 68.5 | 120.5 | 31.0 | 143.0 |
| 1 | 1,200 | 0 | **0** | 171.8875 | 180.5 | 63.75 | 222.0 | 30.0 | 258.0 |
| 2 | 1,200 | 0 | **0** | 134.5150 | 153.0 | 43.5 | 172.5 | 31.0 | 190.0 |

每窗口均值（各 300 条，survived 全为 0）：

| 种子 | window 11 | window 12 | window 17 | window 18 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 31.0000 | 143.0000 | 81.0000 | 113.0000 |
| 1 | 257.4833 | 180.0400 | 220.0267 | 30.0000 |
| 2 | 164.9433 | 153.0067 | 189.0067 | 31.1033 |

### 6.2 池化（三个种子合并，n = 3,600；仅描述性）

| n | invalid | survived | 均值 | 中位数 | Q1 | Q3 | min | max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,600 | 0 | **0**（0.0%） | **132.8008** | 143.0 | 43.5 | 180.25 | 30.0 | 258.0 |

---

## 7. `C-fair`（`eval_cfair.jsonl`，1,200 条，300/窗口，`random.Random(0)` 逐决策 18 路均匀）

| n | invalid | survived | 均值 | 中位数 | Q1 | Q3 | min | max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,200 | 0 | **14**（1.1667%） | 72.2875 | 53.0 | 39.0 | 83.0 | 28.0 | 300.0 |

| window 11 | window 12 | window 17 | window 18 |
| --- | --- | --- | --- |
| 66.4667（survived 3） | 73.8633（0） | 93.6800（survived 9） | 55.1400（survived 2） |

---

## 8. 恒定动作 18×8 确定性 sweep（`constants.json`，144 格，每格 1 次）

| 项 | 值 |
| --- | --- |
| 网格 | 18 候选 × 8 窗口 = **144 格**，`cells=144`、`expected_cells=144`、`invalid_cells=0` |
| 每格 | 确定性、1 次、300 决策上限（`--sweep-constants --episodes 1`） |
| 全局 | 最小值 **28**（cand 2 / w18）、最大值 **275**（cand 12 / w15）；`survived_cells = 0`（144 格无一步走满 300 决策） |
| 两次 sweep 的均值 | train 4 窗 72 格：101.0417；dev 4 窗 72 格：111.4722 |

### 8.1 全部 18 个候选（train 4 窗 / dev 4 窗，均为 `return_decisions`）

| cand | mask | w13 | w14 | w15 | w16 | train 均值 | w11 | w12 | w17 | w18 | dev 均值 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 85 | 100 | 83 | 67 | 83.75 | 49 | 97 | 205 | 63 | 103.50 |
| 1 | 17 | 47 | 39 | 42 | 42 | 42.50 | 49 | 62 | 56 | 35 | 50.50 |
| 2 | 145 | 138 | 78 | 50 | 103 | 92.25 | 32 | 29 | 85 | 28 | 43.50 |
| 3 | 129 | 137 | 144 | 140 | 120 | 135.25 | 166 | 153 | 189 | 31 | 134.75 |
| 4 | 161 | 34 | 146 | 126 | 176 | 120.50 | 31 | 143 | 81 | 113 | 92.00 |
| 5 | 33 | 89 | 102 | 84 | 72 | 86.75 | 57 | 100 | 209 | 71 | 109.25 |
| 6 | 97 | 45 | 30 | 30 | 164 | 67.25 | 131 | 157 | 218 | 231 | 184.25 |
| 7 | 65 | 35 | 144 | 29 | 131 | 84.75 | 125 | 155 | 36 | 31 | 86.75 |
| 8 | 81 | 29 | 31 | 122 | 88 | 67.50 | 71 | 88 | 44 | 108 | 77.75 |
| 9 | 5 | 85 | 105 | 83 | 67 | 85.00 | 49 | 128 | 219 | 63 | 114.75 |
| 10 | 21 | 53 | 51 | 60 | 49 | 53.25 | 88 | 59 | 80 | 40 | 66.75 |
| 11 | 149 | 100 | 247 | 83 | 134 | 141.00 | 57 | 30 | 245 | 29 | 90.25 |
| **12** | **133** | 37 | 217 | 275 | 216 | **186.25** | 258 | 180 | 221 | 30 | **172.25** |
| 13 | 165 | 44 | 176 | 126 | 224 | 142.50 | 113 | 143 | 55 | 113 | 106.00 |
| 14 | 37 | 89 | 109 | 84 | 72 | 88.50 | 57 | 134 | 225 | 71 | 121.75 |
| 15 | 101 | 52 | 242 | 33 | 204 | 132.75 | 272 | 260 | 45 | 257 | 208.50 |
| 16 | 69 | 259 | 36 | 32 | 196 | 130.75 | 266 | 195 | 40 | 126 | 156.75 |
| 17 | 85 | 31 | 32 | 37 | 213 | 78.25 | 31 | 152 | 43 | 123 | 87.25 |

### 8.2 可部署基线（预注册 §3.4 第 2 条，规则原文：train 4 窗均值最大，并列取候选编号最小）

| 项 | 值 |
| --- | --- |
| **train 上最优候选** | **cand 12（mask 133）**，train 4 窗均值 **186.25**（37 / 217 / 275 / 216） |
| 其 dev 侧均值（= 可部署基线） | **172.25**（w11 258 / w12 180 / w17 221 / w18 30） |
| 次优 | cand 13（142.50）、cand 11（141.00）、cand 3（135.25）—— 186.25 是唯一最大，**无并列** |

### 8.3 神谕恒定动作（§3.4 第 3 条，仅描述、不可部署）

| dev 窗口 | 最优候选 | return_decisions |
| --- | ---: | ---: |
| 11 | 15 | 272 |
| 12 | 15 | 260 |
| 17 | 11 | 245 |
| 18 | 15 | 257 |
| **dev 侧均值** | — | **258.5** |

### 8.4 与臂 A 并排（同一路径、同一样本量口径；**不做检验**）

| 组 | n | 均值 | 中位数 | Q1 | survived |
| --- | ---: | ---: | ---: | ---: | ---: |
| 臂 A-v2 池化（3 种子） | 3,600 | 132.8008 | 143.0 | 43.5 | 0 |
| `C-fair` | 1,200 | 72.2875 | 53.0 | 39.0 | 14 |
| 可部署恒定动作（cand 12） | 144 格中 4 格（dev） | 172.25 | — | — | 0 |
| 神谕恒定动作（仅描述） | 4 格 | 258.5 | — | — | 0 |

> 算术事实：池化均值 132.80 **低于**可部署基线 172.25；是否触发 `S2`（"状态臂不优于可部署恒定动作"）
> 由分析轮次按预注册 §4.3 判定。**本文件不下这个结论。**
> 另请注意 §8.4 的两组样本量不同（3,600 vs 1,200 vs 4 格），预注册 §4.4 明令不得混用而不标注。

---

## 9. `invalid` 计数与异常

### 9.1 主要异常：三个训练出的策略都塌成了**单一恒定动作**

现象与证据（全部来自落盘 JSONL，不额外跑引擎）：

1. 每个 dev 窗口内，300 条 episode 的 `return_decisions` 几乎只有一个取值（见下表“distinct”）；
2. 把每个文件的“逐窗口众数 (return, frames, first_death_offset)”与 §8 的恒定动作格逐一比对，
   三个策略分别**精确等于** cand 4 / cand 12 / cand 3（三项指纹全等，不只是 return 相等）：

| 文件 | split | 众数指纹命中的候选 | 命中 episode 数 / 总数 | 该候选的 dev（或 train）均值 | 文件实测均值 |
| --- | --- | --- | ---: | ---: | ---: |
| `eval_armA_seed0.jsonl` | dev | **cand 4**（mask 161） | **1,200 / 1,200（100.00%）** | 92.00 | 92.0000 |
| `eval_armA_seed1.jsonl` | dev | **cand 12**（mask 133） | 1,177 / 1,200（98.08%） | 172.25 | 171.8875 |
| `eval_armA_seed2.jsonl` | dev | **cand 3**（mask 129） | 1,189 / 1,200（99.08%） | 134.75 | 134.5150 |
| `train_seed0.jsonl` | train | cand 4 | 1,928 / 4,000（48.20%） | 120.50 | 158.4917 |
| `train_seed1.jsonl` | train | cand 12 | 2,426 / 4,000（60.65%） | 186.25 | 173.3135 |
| `train_seed2.jsonl` | train | cand 3 | 3,404 / 4,000（85.10%） | 135.25 | 134.9863 |

3. 每个 (文件, 窗口) 的不同 return 取值个数：

| 文件 | 总体 distinct | w11 | w12 | w13 | w14 | w15 | w16 | w17 | w18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_seed0` | 213 | — | — | 79 | 101 | 100 | 92 | — | — |
| `train_seed1` | 251 | — | — | 108 | 122 | 139 | 119 | — | — |
| `train_seed2` | 90 | — | — | 28 | 27 | 31 | 27 | — | — |
| `eval_armA_seed0` | **4** | 1 | 1 | — | — | — | — | 1 | 1 |
| `eval_armA_seed1` | **12** | 3 | 3 | — | — | — | — | 5 | 1 |
| `eval_armA_seed2` | **12** | 6 | 2 | — | — | — | — | 2 | 2 |
| `eval_cfair` | 178 | 92 | 108 | — | — | — | — | 117 | 79 |

**对下游分析的含义（事实，不是判断）**：`eval_armA_seed0` 的 1,200 条记录里只有 **4 个不同的
return 值（每个 dev 窗口 1 个）**，且与 cand 4 的 dev 四格完全一致；seed1/seed2 分别只有 12 个。
因此这 1,200 条**不是 1,200 条独立轨迹**，而基本是同一轨迹的重复；它们方差几乎为 0，
任何按 episode 做置换/方差检验的统计量都会退化。`C-fair` 则确有 178 个不同取值（正常随机性）。
这不是本执行轮次引入的偏差（命令与 runner 未改），而是冻结更新（无熵项、`loss=−mean(logp)·adv`）
在 4,000 episode 后的行为；**是否需要另行处理属于分析/预注册层的问题**。

### 9.2 `invalid` 逐文件计数

| 文件 | 记录数 | `invalid: true` |
| --- | ---: | ---: |
| `train_seed0.jsonl` | 4,000 | **0** |
| `train_seed1.jsonl` | 4,000 | **0** |
| `train_seed2.jsonl` | 4,000 | **0** |
| `eval_armA_seed0.jsonl` | 1,200 | **0** |
| `eval_armA_seed1.jsonl` | 1,200 | **0** |
| `eval_armA_seed2.jsonl` | 1,200 | **0** |
| `eval_cfair.jsonl` | 1,200 | **0** |
| `constants_train.jsonl` + `constants_dev.jsonl` | 144 | **0** |
| **合计** | **16,944** | **0** |

> 没有任何 `invalid: true` 记录需要保留/计数——16,944 条全部有效。也就没有"删除丢弃"发生。
> 与 JSONL 独立的第二重核对：9 个 runner 日志里 `ep … : INVALID` 行为 **0** 条、`ABORT` 行 **0** 条、
> `RUN VOID` 行 **0** 条，9 条 `DONE` 汇总行全部是 `valid=<requested> invalid=0`。

### 9.3 其他观察

* **`C-fair` 有 14 次走满 300 决策**（w17 最多，9 次），与臂 A 的 0 次形成对比；这 14 条保留在
  `eval_cfair.jsonl` 里（`survived: true`、`return_decisions: 300`）。
* **`mean_frames` 与 return 一致**：train 318.39 / eval 185.5–345.03 / cfair 146.03 帧，符合
  "每决策 2 帧 + 死亡帧"的语义（`frames ≈ 2 × decisions_executed`）。
* 三次 `--mode fidelity` 的 `deviations` 均为 `[]`；runner 也认为没有覆盖冻结超参
  （未传 `--lr`、`--decisions 300` 就是默认值）。

---

## 10. 音频（AGENTS.md §9.3）

### 10.1 每个 chunk 前的 `--inspect` 抽检（记录在 `.tmp_v432_arm/cfg_inspect_chunk*_pre.json`）

抽检方式：对 `.tmp_v432_arm/data/**/th08.cfg` 逐个调用**原工具**
`tools/rl/v400_make_cfg.py --inspect <cfg> --json`（子进程，rc 与 JSON 原文落盘）。

| 抽检 | 时间 | 扫到 `th08.cfg` | muted | audible | errors | 判定 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| chunk0 前（`chunk0_pre`） | 13:29:12 | 21 | 21 | **0** | 0 | 全静音 |
| chunk1 前（`chunk1_pre`） | 13:52:14 | 30 | 30 | **0** | 0 | 全静音 |
| chunk2 前（`chunk2_pre`） | 14:18:44 | 39 | 39 | **0** | 0 | 全静音 |

### 10.2 全部跑完后的 `v431_audio_cfg_audit.py`

`.tmp_v432_arm/audit_audio_final.py` 用 `importlib` 加载原工具，**调用其未改动的 `main()`**，
只把模块级 `OUT` 重定向到 `.tmp_v432_arm/audio_audit_own/`，因此
`Document/…/v4.3.1/evidence/R14/audio_cfg_audit.json` **未被写**：

| 项 | 值 |
| --- | --- |
| R14 JSON sha256（调用前 / 调用后） | `2e433b6e9aea1ba4a6956c6258eaafae5d1d480ad31c40ddddbc2a769fab37c6` / 同值 → `untouched = true` |
| 该工具固定 ROOTS 的扫描（重定向输出） | `cfg_files=105, muted=0, audible=105`（`.tmp_v420_data` 71、`.tmp_v430_o2` 2、`.tmp_v410_wp05_round1` 32）——**全部是本次执行之前就存在的旧目录**，本次未写入其中之一 |
| 本次执行自己的范围 `.tmp_v432_arm/**` | `th08_cfg=60, decoded=60, errors=0, muted=60, audible=0` → `verdict: every th08.cfg under .tmp_v432_arm is muted` |
| 每个私有 cfg | 60 字节、`musicMode=0 playSounds=0 musicVolume=0 sfxVolume=0` |
| 启动环境 | `SDL_AUDIODRIVER=dummy`、`DISPLAY`/`WAYLAND_DISPLAY` 已 unset（`step.py` 与 runner 双重设置） |

> 即：本次执行 **audible 增量为 0**；105 个可出声 cfg 是 AGENTS.md §9.2 已登记的既存缺口，
> 不属于本轮新增，也没有被本轮触碰（§8.2 禁止改动 `/root/v400-data`，因此没有去改它们的源）。

### 10.3 runner 内置的第三重保证

`build_private_data_dir()` 在**每次**启引擎前重新生成 `th08.cfg` 并 `--inspect`，
`muted_four_zero` 为假就 `raise ForkError("refusing to start the engine…")`。
9 次调用的日志都打出 `cfg_muted=True`（每窗口一次）。

### 10.4 引擎进程残留

```text
$ pgrep -c th08-modern        → 0
$ pgrep -af th08-modern       → 只有执行 pgrep 的那个 bash 自身（self-match），无引擎进程
```

（`.tmp_v432_arm/run.log` 末尾、14:44 之后核对；没有使用 `pkill -f`。）

---

## 11. 落盘文件与 sha256

### 11.1 新增到 `Document/Update/Alpha/v4.3.2/evidence/FORK/`（与 `.tmp_v432_arm/` 源文件逐字节相同）

| 文件 | 字节 | sha256 |
| --- | ---: | --- |
| `train_seed0.jsonl` | 3,326,630 | `1b05c7e19a08648649eb898de3101b250c2482f38d6af70949378028ad466988` |
| `train_seed1.jsonl` | 3,473,638 | `8a2840bd8dd8bb08fa3c0ee957b808fec48c5f5832dd2981b8c0073d019d3f98` |
| `train_seed2.jsonl` | 3,492,669 | `f36ae3a68314f5ce925a2ae1a99239aad13952ba5147cd0cc4d1460b9992c7cb` |
| `eval_armA_seed0.jsonl` | 1,041,724 | `c43926e067bef48ccc3b077ea8bb3aba771e5f85e29fe014e2f09b0165fcc961` |
| `eval_armA_seed1.jsonl` | 1,043,259 | `2c90be5f556d108ac6b2ea1c6506b2e14307a03a456c01ac10814bc3f2992fa1` |
| `eval_armA_seed2.jsonl` | 1,043,866 | `9af59ea5a56484cffa723ed11614023ea26e4f895b5268508f47b1944044df20` |
| `eval_cfair.jsonl` | 1,039,718 | `1330fb1074622d435e048112e91d200163915c058e5f0a428698487cf84601fe` |
| `constants.json` | 60,979 | `3313129d942ca199c6d5ba5abde76210230ab0f83c061d2a252346feac1a2890` |
| `RUN.md`（本文件） | — | 不内嵌自身哈希（会自指）；最终值写在 `.tmp_v432_arm/RUN.md.sha256`，并在执行代理的回报中给出 |

### 11.2 保留在 `.tmp_v432_arm/` 的支撑产物（未复制进 evidence，避免越界新增）

| 文件 | sha256 |
| --- | --- |
| `fidelity_seed0.json` | `992cd7c7e16cb81efc80cd9b01e3bbf8e734299c82b63e90681035aaa3c1c286` |
| `fidelity_seed1.json` | `c910e8e3a6c75f343bb78e0b15443377f1278a70757af87930252130630dd95f` |
| `fidelity_seed2.json` | `d9822914c1daa558fc37f232a887c82b83665e20e9afa416f9d581e3ecb9e866` |
| `constants_train.jsonl` | `c9517563fcbfec659c6ef8eaff61bf93dded1f511b87fad0d8496bd0db572c35` |
| `constants_dev.jsonl` | `850fde32a714dec2e6bf926e868b6f08b97838026edc067e6526edec0b7c5e2d` |
| `armA_seed0.pt` | `dc301338673506fd1b729060263c18cf2972bf91c78f18fee9903afbaf85856d` |
| `armA_seed1.pt` | `93064cf36e991c94238b24d16ecb2b55f31d3bb35b421b5c940b3a56b16306fe` |
| `armA_seed2.pt` | `4abe8348f9cced5ceab0ae44b519219b6f50de9e1761d5200e54e4947c0f5aa9` |
| `commands.tsv` | 26 行命令的机读原件（rc / wall / argv / env） |
| `run.log` | 全部命令的 stdout+stderr（`step.py` 追加写） |
| `descriptives_self.json`、`descriptives_chunk0/1.json`、`distinct_returns.json`、`collapse_check.json`、`pooled_stats.json`、`fidelity_gate_facts.json`、`prereg_sha_check.json`、`audio_cfg_audit_final.json`、`audio_audit_own/audio_cfg_audit.json`、`cfg_inspect_chunk{0,1,2}_pre.json` | §5–§10 的机读依据 |
| `runs/<tag>/{run.log,gate.json,summary.json}` | 每个 runner 调用自带的日志/门/汇总 |
| `data/<tag>/w<idx>/` | 本次执行的私有 data 目录（含静音 `th08.cfg`；`th08.dat`/`thbgm.dat` 是指向 `/root/v400-data/game/` 的软链，未复制、未改动） |

### 11.3 本次新增的辅助脚本（全部在 `.tmp_v432_arm/`，**不改任何 tracked 文件**）

`step.py`（启动+记录 rc/墙钟）、`inspect_cfg.py`（§9.3 抽检）、`descriptives_self.py`、
`distinct_check.py`、`collapse_check.py`、`constants_to_json.py`、`pooled_stats.py`、
`fidelity_facts.py`、`check_prereg_sha.py`、`audit_audio_final.py`、
`verify_gate_logs.sh`、`verify_park_frames.sh`。

---

## 12. 偏差清单（deviation log）

预注册 §6 要求：任何与 §3/§4 不一致的实操都必须写在这里。**判据、窗口、样本量、终点、停止条件
没有任何改动**；下列条目全部是命名/语义/工具用法层面的差异。

| id | 类型 | 内容 | 影响 |
| --- | --- | --- | --- |
| **N-1** | 语义澄清 | `--episodes` 是**总数**，不是每窗口数（runner 用 `episode % len(windows)` 轮转）。因此评估传 `--episodes 1200`（=300×4）、训练传 `4000`（=1000×4）。 | 实跑样本量与 §3.2/§3.3 目标一致（已按 JSONL 行数核对，§2） |
| **N-2** | 文件命名 | §6 只列 `evidence/FORK/eval_armA.jsonl` 一个文件；本次按执行任务的文件清单产出 `eval_armA_seed{0,1,2}.jsonl` 三个文件。 | 三文件并集 = §6 的 3,600 条；分析轮次需自行合并（每行都带 `policy_seed`） |
| **N-3** | 实现口径 | §3.4 第 1 条写「`C-fair` 与臂 A 使用同一套 episode RNG 种子」。runner 里**不存在**逐 episode 种子：`C-fair` 用 `random.Random(policy_seed)` 逐决策取动作，臂 A 用 `torch.manual_seed(policy_seed)` 后按 `Categorical.sample()` 取动作。 | "同一套种子"仅在**初始种子值**层面成立；没有 episode 级配对。未改 runner（冻结），登记供分析轮次判断 |
| **N-4** | 工具用法 | 18×8 恒定动作用 runner 的 `--sweep-constants`（一次挂起会话内 18 候选 × 每窗 1 次），分 train/dev 两次调用；该模式强制 `--episodes 1`。 | 144 格 = 预期的 18×8；每格仍是确定性 1 次 |
| **N-5** | 门覆盖 | §2 的 §2.1–§2.5 由 `--mode fidelity`（只接受 seed 12）验证 3 次；其余 7 个窗口不跑 R24 的 18 臂（R24 只在 seed 12 有真值），但在每次 train/eval/cfair/constant 调用里都重跑了前缀 2,165 校验点 + PARK frame=8663 + `threads=1` | 36/36 窗口通过（§4.3）；18/18 offset 的窗口级覆盖仅 seed 12，这是 §2.4 的定义决定的 |
| **N-6** | 命令模板 | 评估额外传了 `--policy-seed <k>`（任务模板要求），runner 用它给 eval 的采样 RNG 播种；`--mode eval` 强制 `eval_only` | 权重不更新（`updates` 见 summary）；eval 的采样 RNG 与策略种子耦合，已登记 |
| **N-7** | 异常（非偏差） | 三个策略塌成单一恒定动作（§9.1） | 不改变样本量；但 dev 的 1,200 条/种子不是独立轨迹，分析轮次必须知道 |
| **N-8** | 完整性（非偏差） | 预注册当前 sha256 `8b4b698e…` ≠ FIDELITY 证据包记录的 `80bb52f9…`；文件 mtime 晚于证据包 3 分 39 秒；无 git 基线可 diff（§1.3） | 执行按 13:29 读到的版本；若需判定判据是否被改，需预注册作者提供旧版 |
| **N-9** | 范围 | 未改 `tools/rl/v432_fork_arm.py`（sha256 见首表）、未改任何 tracked 文件（`git diff` 里最晚的 tracked 修改时间是 2026-11-15）、未 `git add/commit`、未删除/移动/覆盖 `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、`/root/v400-data`、checkpoint、引擎二进制；未改 `Document/Update/Alpha/v4.3.1/**`；未覆盖 §6 的 `FIDELITY.json`/`FIDELITY.md` 与 R14 的 `audio_cfg_audit.json` | 无 |
| **N-10** | 输出位置 | 三次门的 JSON 落在 `.tmp_v432_arm/fidelity_seed<k>.json`（任务指定），§6 的 `evidence/FORK/FIDELITY.json` 是更早的离线重算记录，**未覆盖** | 三份门的原文可在 `.tmp_v432_arm/` 复核；§6 的 FIDELITY 文件仍是旧内容 |

**预注册 §6 要求的 `deviations: []` 写法**：本次**不是**空集，上面 10 条即偏差/差异记录；
判据层面（§2/§3/§4）本身无改动。

---

## 13. 复算命令（不需要引擎）

```bash
cd /mnt/d/WorkShop/Touhou_RL
PY=/root/v400-venv/bin/python
export PYTHONPATH=/mnt/d/WorkShop/Touhou_RL

# §2/§3 的描述性统计（本文件 §5–§7 的每个数）
$PY .tmp_v432_arm/descriptives_self.py \
    .tmp_v432_arm/train_seed{0,1,2}.jsonl .tmp_v432_arm/eval_armA_seed{0,1,2}.jsonl \
    .tmp_v432_arm/eval_cfair.jsonl --out .tmp_v432_arm/descriptives_self.json

# 每窗口不同取值个数（§9.1 表 3）
$PY .tmp_v432_arm/distinct_check.py .tmp_v432_arm/{train,eval_armA}_seed0.jsonl \
    .tmp_v432_arm/{train,eval_armA}_seed1.jsonl .tmp_v432_arm/{train,eval_armA}_seed2.jsonl \
    .tmp_v432_arm/eval_cfair.jsonl --out .tmp_v432_arm/distinct_returns.json

# 塌缩交叉核对（§9.1 表 1–2）
$PY .tmp_v432_arm/collapse_check.py .tmp_v432_arm/eval_armA_seed{0,1,2}.jsonl \
    .tmp_v432_arm/train_seed{0,1,2}.jsonl

# 池化（§6.2）+ 可部署/神谕基线（§8）
$PY .tmp_v432_arm/pooled_stats.py

# 18×8 网格重建（若想从两个 sweep 文件重算 constants.json）
$PY .tmp_v432_arm/constants_to_json.py

# 门的事实表（§4）
$PY .tmp_v432_arm/fidelity_facts.py

# 音频（§10）
$PY .tmp_v432_arm/audit_audio_final.py
```

---

*执行记录结束。本文件只报告原始数据与描述性统计；H1/H2/Holm/`S2` 的统计判定不在本文件内。*
