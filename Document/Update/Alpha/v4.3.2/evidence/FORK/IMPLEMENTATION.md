# v4.3.2 FORK-001 — fork 池 runner 的实现与 smoke 证据

状态：**工具已实现并通过保真门 + 小规模 smoke**。本轮**没有跑正式实验**（正式实验 = 下一轮）：
没有 12,000 训练 episode、没有 dev 评测、没有 H1/H2 统计。本轮的产物在
`.tmp_v432_arm/`（被 `.gitignore` 的 `.tmp_*/` 忽略），**不用 smoke 数字去填 §6 的正式结果**。

> 关于同目录里已有的 `FIDELITY.json` / `FIDELITY.md` / `EVIDENCE_INDEX.md` /
> `phase_a_checks.jsonl` / `phase_b_traces.jsonl` / `smoke.json`：那是**另一个生成器**
> （`.tmp_v432_evidence/recompute_fork_evidence.py`，2026-11-21T13:24:21）从上一轮的
> `.tmp_v432_fork/` 原始产物**重算**出来的证据包，不启动引擎，**不是本轮 runner 的产物，
> 也不是本轮改写的**（不在本轮允许新增的清单内，我一个字都没动）。
> 本轮的活体保真记录在 `.tmp_v432_arm/fidelity.json`（schema `v432-fork-fidelity-live/1`），
> 两者在五条断言上一致，见 §3 的说明。

新增文件（本轮只新增这三处，未改动任何既有 tracked 文件）：

| 路径 | 作用 |
| --- | --- |
| `D:\WorkShop\Touhou_RL\tools\rl\v432_fork_arm.py` | runner（fidelity / train / eval / cfair / constant） |
| `D:\WorkShop\Touhou_RL\.tmp_v432_arm\**` | 日志、smoke 输出、临时 checkpoint、自审 JSON |
| `D:\WorkShop\Touhou_RL\Document\Update\Alpha\v4.3.2\evidence\FORK\IMPLEMENTATION.md` | 本文 |

---

## 0. 结论摘要

| 门 | 结果 | 证据 |
| --- | --- | --- |
| §2.1 `HELLO` → `role=shadow` | **PASS** | `OK hello proto=1 harness=1 role=shadow frames=0` |
| §2.2 `DEBUG` → `threads=1`（PARK 前后各一次） | **PASS**（4/4 次探测） | 见 §3.2 |
| §2.3 前缀 2,165 个录制校验点逐帧相等 | **PASS**：2,165 / 0 不符，走到引擎 frame 8663 | `.tmp_v432_arm/fidelity.json` |
| §2.4 R24 18 个恒定动作 `first_death_offset` **18/18** | **PASS 18/18**，delta 全 0，`frames_executed = offset+1` 全成立 | 见 §4 表 |
| §2.5 `PARK` → `OK park=1 … frame=8663` | **PASS** | `OK park=1 template=1 pid=693 frame=8663` |
| 额外：同模板重复 `SPAWN` 逐位相同 | **PASS**：cand 0（196 帧）/ cand 15（521 帧）0 处 hash 差异 | `.tmp_v432_arm/fidelity.json::duplicates` |
| 额外：PARK/SPAWN 不动父进程 | **PASS**：父进程下一帧 hash = `3ee412312d87c336`（录制值） | `post_park_parent` |
| 额外：episode 代码路径在 window 12 上复现 R24 | **PASS 18/18**（与 §2.4 是两条独立路径） | 见 §5 |
| 额外：§2.3 在**全部 8 个窗口**上成立 | **PASS**：14 次父进程前缀走查，每次 2,165 点 / 0 不符 / 停在 8663 | 见 §10.2 第 11 条 |
| fidelity wall clock | **3.621 s**（runner 内计）/ **4.169 s**（整进程） | 见 §11 |

**本轮最重要的一条：保真门五条全过，且 18/18 是在真实 WSL 引擎上第一次跑就成立**，
不是靠引用上一轮结论。

---

## 1. 复现命令（全部在本机 WSL 内、`/root/v400-venv/bin/python`）

```bash
cd /mnt/d/WorkShop/Touhou_RL

# §2 保真门（单次 ~4.2 s）
/root/v400-venv/bin/python tools/rl/v432_fork_arm.py \
  --mode fidelity --out .tmp_v432_arm/fidelity.json

# 臂 A-v2 训练 smoke（100 episode, window 13, policy seed 0）
/root/v400-venv/bin/python tools/rl/v432_fork_arm.py \
  --mode train --seeds 13 --policy-seed 0 --episodes 100 \
  --out .tmp_v432_arm/smoke_train_seed13.jsonl \
  --ckpt .tmp_v432_arm/ckpt/smoke_train_seed13.pt

# C-fair smoke
/root/v400-venv/bin/python tools/rl/v432_fork_arm.py \
  --mode cfair --seeds 11 --policy-seed 0 --episodes 30 \
  --out .tmp_v432_arm/smoke_cfair_seed11.jsonl

# 恒定动作（固定 cand 15）
/root/v400-venv/bin/python tools/rl/v432_fork_arm.py \
  --mode constant --seeds 11 --deterministic-constant 15 --episodes 1 \
  --out .tmp_v432_arm/smoke_constant_c15_seed11.jsonl

# 18 候选 sweep（§3.3 的 18×1，一次 PARK 内完成）
/root/v400-venv/bin/python tools/rl/v432_fork_arm.py \
  --mode constant --seeds 11,12 --sweep-constants --episodes 1 \
  --out .tmp_v432_arm/smoke_constant_sweep_11_12.jsonl
```

CLI 覆盖任务书要求的全部开关：`--mode {fidelity,train,eval,cfair,constant}`、`--seeds`（逗号多窗）、
`--policy-seed`、`--episodes`、`--decisions`、`--out`、`--ckpt`、`--load-policy`、
`--deterministic-constant`；另有 `--sweep-constants`、`--lr`、`--engine`、`--data-source`、
`--work-dir`、`--tag`。**没有** `--frame`：锚点 8664 / PARK 8663 是冻结常量，不开放。

---

## 2. runner 结构

### 2.1 直接 import 的冻结件（不重写）

| 件 | 用途 |
| --- | --- |
| `tools/rl/v431_arm_a.py::build_features` | 106 维观测（`importlib` 按路径加载，`feature_dim()` 实测 = 106） |
| `tools/rl/v431_arm_a.py::Policy` | `Linear(106,64)→Tanh→Linear(64,18)` |
| `v431_arm_a.main` 的 REINFORCE 更新块（290–302 行） | **逐字复制**：`adv=(ret-baseline)/300`；`baseline = ret if ep==0 else 0.95*baseline+0.05*ret`；`loss = -(stack(logps).mean()*adv)`；`Adam(lr)`；`clip_grad_norm_(1.0)` |
| `tools/rl/v431_dense_driver.py::build_masks` | 逐帧 mask + 录制 hash（每个窗口 2,165 个校验点在 1..8663） |
| `touhou_rl/v400/gym/protocol.py::HarnessClient` | `role="shadow"`（`--rl-role shadow`），**不用** `v400_student_eval.py` 的 `EnvHarnessClient` |
| `protocol.py::parse_hazards_reply` | `CHILD <h> HAZARDS`（12.8 KB，`nb/nl/ne` 与行） |
| `touhou_rl/v400/labels/state.py::state_from_reply` + `counterfactual._require_state` | `STATE` 25 字段解码，缺字段即报错 |
| `counterfactual._terminal_of` | 死亡/通关判定：`globals.deaths` 增量的那一帧是死亡帧，**offset 不含该帧** |
| `touhou_rl/v420/contracts.py::cand_to_mask` / `N_MOVE_FOCUS` / `assert_seed_allowed` | 18 候选与种子分区 |
| `touhou_rl/v420/rl.py::check_data_dir` | 拒绝把只读资产树当 data dir |
| `touhou_rl/v400/teacher/engine.py::check_engine_binary` | 引擎 sha256 = `691bfd77…`，不符即拒跑 |

### 2.2 父/子生命周期（与 `fork.cpp` 对齐）

一个窗口 = 一个父进程（`role=shadow`）：

```
start → HELLO(role=shadow) → RESET 0 1 0 <seed> 0 → 8663 × STEP(masks[i]) 1   ← §2.3 逐帧校验
      → DEBUG(threads=1) → PARK → DEBUG(threads=1)                            ← §2.2/§2.5
      → 每个 episode: SPAWN <template> → 驱动 → CHILD <h> QUIT
```

* 父进程**只走一次前缀、只 PARK 一次**，之后所有 episode 都从同一个 parked 模板 fork；
* 每个 episode 结束**必须** `CHILD <h> QUIT`（模板只有 32 个 child 槽位，`fork.cpp::TemplateLoop`）；
* 同时最多 **4 个父进程**（每窗口一个；`--seeds` 超过 4 个直接报错，不截断）；
* episode 在窗口间**轮转**：`window = windows[ep % len(windows)]`；
* 每个父进程启动前都重新生成并 inspect 一次静音 `th08.cfg`（见 §9）。

### 2.3 失败即作废 / 失败即记录

* §2 任一条失败 → `FidelityError` → **整个运行作废**，不产出任何臂结果，`summary.json` 里
  `aborted: true` + `gate_error`，退出码 2；
* episode 内的协议错误（`ERR …`、子进程被杀、`STATE` 缺字段、`advanced != 1`、无法归因的
  `exit=1`）→ 该条写成 `{"invalid": true, "error": "..."}` 落盘，**不丢弃、不重试**；父进程还活着
  就继续下一条，父进程死了就 `ABORT`（退出码 3）；
* 有 invalid 记录时总退出码 4 —— 不会「看起来正常」。

---

## 3. §2 五条断言的实现与落盘原文

`--mode fidelity` 的 JSON：`D:\WorkShop\Touhou_RL\.tmp_v432_arm\fidelity.json`
（schema `v432-fork-fidelity-live/1`，`producer` 字段写明是**真启动引擎**的活体运行；
同一份也写在 `...\.tmp_v432_arm\runs\fidelity-final3\gate.json`）。
训练/评测每次运行都会用同一个函数再跑一遍这五条（见 §7.1 日志里的 `gate all_pass=True`）。

> **与同目录 `evidence/FORK/FIDELITY.json` 的关系（请注意区分，两者不是同一件产物）**：
> `evidence/FORK/FIDELITY.{json,md}` 是**另一个生成器**
> （`.tmp_v432_evidence/recompute_fork_evidence.py`，schema `v432-fork-fidelity/1`）在
> 2026-11-21T13:24:21 从上一轮的 `.tmp_v432_fork/` 原始产物**重算**出来的，**不启动引擎**；
> 本文件说的 `fidelity.json` 是本轮 runner **真启动引擎跑出来**的活体记录。两者在五条断言上
> 一致（重算版 `gates_all_pass=true`、其 18 个 offset 向量与本轮 §4 表逐项相同），
> 但只有后者带有本轮的真实进程 pid、真实往返毫秒与 `post_park_parent` 等活体字段。
> 我没有改写那三个文件（不在本轮允许新增的清单内）。

### 3.1 §2.1 — `HELLO` 回 `role=shadow`

原文：`OK hello proto=1 harness=1 role=shadow frames=0`

### 3.2 §2.2 — `DEBUG` → `threads=1`（PARK 前后各一次）

| 时机 | 原文 |
| --- | --- |
| 启进程后、RESET 前 | `OK curState=-1 setupState=0 subthread=0 globals=0 stage=0 difficulty=0 shot=0 isReplay=0 isDemo=0 threads=1 frames=0` |
| 前缀走完后 | `OK curState=2 setupState=0 subthread=0 globals=1 stage=0 difficulty=1 shot=0 isReplay=0 isDemo=0 threads=1 frames=8663` |
| PARK 前 | 同上（`threads=1 frames=8663`） |
| PARK 后 | 同上（`threads=1 frames=8663`） |
| 收尾（18 子运行 + 重复 spawn + 父进程再走 1 帧之后） | `threads=1 frames=8664` |

> 只在 RESET 前那一次 `globals=0`（还没有 stage）；`threads=1` 四次全为 1。

### 3.3 §2.3 — 前缀 2,165 点逐帧相等

```
RESET 0 1 0 12 0
→ OK reset=1 ready=1 setup_frames=384 frames=0 stage=0 difficulty=1 team=0 seed=12 \
  setup_state=0 hash=83d953750afaea5a mode=cold state_published=1
```

* reset hash `83d953750afaea5a` = 录制 `hash_pre`(decision_frame 0)；
* `for i in range(8663): STEP masks[i] 1`，在 `hashes` 命中的每一帧比较：
  **compared 2165 / mismatches 0**；第一处不符 `None`；
* 走到 `frame=8663`（`FRAME` 复核），最后一帧 STEP hash `478b642e00d85eda`；
* 前缀耗时 **1.760 s** → **0.2032 ms/帧**；
* 2,165 = R24 的 `restore_hash_checks`。上一轮 REPORT 的 2,166 是把帧 8664 也算进去了
  （它多走一帧来比 `hash_post`）；本 runner 停在 8663 做 PARK，所以是 2,165 这一组。

### 3.4 §2.5 — `PARK` → frame=8663

原文：`OK park=1 template=1 pid=693 frame=8663`（PARK 往返 **0.858 ms**）。

### 3.5 额外（不属于 §2，但用来堵住「fork 路径等于串行路径」的旁证）

| 检查 | 结果 |
| --- | --- |
| 同模板 + 同 mask 再 spawn 一次，逐帧 hash 比 | cand 0：196 帧 / **0 差异**；cand 15：521 帧 / **0 差异**，两次 offset 相同 |
| PARK/SPAWN 之后父进程自己再走一帧 | `OK advanced=1 frame=8664 hash=3ee412312d87c336` = 录制 `hash_post` **相同** |
| 观测可用性 | child `STATE` 249 B / 25 字段全解码；`HAZARDS` 12,778 B（`nb=183 nl=0 ne=4`，与 R26 的 env-role 记录一致） |

---

## 4. §2.4 — R24 18/18（fidelity 路径，window 12）

参考真值：`[195,124,58,306,286,201,315,310,176,256,118,60,361,286,269,520,391,304]`

| cand | mask | R24 offset | shadow offset | delta | frames_executed | death frame | = 8664+off | match |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 0 | 1 | 195 | 195 | 0 | 196 | 8859 | True | yes |
| 1 | 17 | 124 | 124 | 0 | 125 | 8788 | True | yes |
| 2 | 145 | 58 | 58 | 0 | 59 | 8722 | True | yes |
| 3 | 129 | 306 | 306 | 0 | 307 | 8970 | True | yes |
| 4 | 161 | 286 | 286 | 0 | 287 | 8950 | True | yes |
| 5 | 33 | 201 | 201 | 0 | 202 | 8865 | True | yes |
| 6 | 97 | 315 | 315 | 0 | 316 | 8979 | True | yes |
| 7 | 65 | 310 | 310 | 0 | 311 | 8974 | True | yes |
| 8 | 81 | 176 | 176 | 0 | 177 | 8840 | True | yes |
| 9 | 5 | 256 | 256 | 0 | 257 | 8920 | True | yes |
| 10 | 21 | 118 | 118 | 0 | 119 | 8782 | True | yes |
| 11 | 149 | 60 | 60 | 0 | 61 | 8724 | True | yes |
| 12 | 133 | 361 | 361 | 0 | 362 | 9025 | True | yes |
| 13 | 165 | 286 | 286 | 0 | 287 | 8950 | True | yes |
| 14 | 37 | 269 | 269 | 0 | 270 | 8933 | True | yes |
| 15 | 101 | 520 | 520 | 0 | 521 | 9184 | True | yes |
| 16 | 69 | 391 | 391 | 0 | 392 | 9055 | True | yes |
| 17 | 85 | 304 | 304 | 0 | 305 | 8968 | True | yes |

**18/18**，且 `frames_executed == offset+1` 与 `death_frame == 8664+offset` 都对每个候选成立
（所以不是 offset 的巧合）。

---

## 5. 独立交叉验证：episode 代码路径在 window 12 上也是 18/18

§4 用的是 `child_trace()`（与 fidelity 共用的 per-frame child 循环）。为了让「真正跑臂的那条
episode 路径」也被 R24 钉住，本轮用 `--mode constant --sweep-constants --seeds 11,12`
（一次 PARK、36 条 episode）把 18 个候选各跑一遍，结果 window 12：

```
offsets      [195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520, 391, 304]
R24          [195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520, 391, 304]
matches      18/18 True
frames == offset+1 : True
death_frame == 8664+offset : True
```

同一个文件里 window 11 的 18 个 offset 是
`[99,99,65,332,63,114,262,250,142,99,177,115,516,226,114,544,532,63]`
—— 与 window 12 明显不同，说明这套数字确实是**逐窗口**的，不是某处串了常量。

---

## 6. 两处实现选择及其测量依据

这两处是为了省往返，但会改变「读观测的时机」，所以单独实测（`.tmp_v432_arm/idle_stability.json`，
在真引擎上跑，非 mock）：

| 检查 | 结果 |
| --- | --- |
| 无 STEP 时连续读 `CHILD STATE` 5 次 | 25 字段**全同**（frame=8663） |
| 连读 3 次 `CHILD HAZARDS` | `nb/ne/nl` 与行数据全同（frame=8663），且**读取前后 STATE 不变** |
| 同一帧连续两次 `STATE` | 完全相同；`2 × STEP` 后 frame 8663 → 8665（每帧 +1） |

由此：

1. **决策起点观测**用「上一决策最后一帧的 `STATE`」而不是再发一次 `STATE`：两者在同一帧，
   中间没有任何 frame 前进，值相同（v431_arm_a 是在决策开始读 STATE，内容等价，少一次往返
   ≈ 0.107 ms/决策）；
2. `cfair` / `constant` 不读 `HAZARDS`（不需要观测）。`HAZARDS` 不推进帧，所以这不可能改变轨迹。

---

## 7. smoke 结果（全部真实引擎、真实 WSL 进程）

### 7.1 `--mode train --seeds 13 --policy-seed 0 --episodes 100`

输出：`.tmp_v432_arm/smoke_train_seed13.jsonl`（100 行）、
`.tmp_v432_arm/runs/smoke-train-13/summary.json`、ckpt
`.tmp_v432_arm/ckpt/smoke_train_seed13.pt`（sha256 `94880a1d…`）。

| 项 | 值 |
| --- | --- |
| 墙钟（runner 内） | **27.87 s**（进程级 `real 28.71 s`） |
| 其中 §2 门 | 3.718 s |
| 其中该窗口前缀（1,788 ms，0 不符）+ PARK | 1.788 s |
| 其中 100 条 episode 净耗时 | **18.496 s** |
| valid / invalid | **100 / 0** |
| 平均 return（决策数） | **108.09** |
| 中位数 / Q1 / Q3 / min / max | 74.5 / 44 / 166.25 / 30 / 300 |
| survived（走满 300 决策） | **2 / 100** |
| 每 episode 平均墙钟 | **0.185 s**（平均 217.54 帧） |
| 每 episode 平均 STEP 帧 | 217.54 |
| 趋势 | 前 1/3 均值 97.82 → 后 1/3 均值 139.33 |
| 更新次数 / baseline | 100 / 135.12（最后） |
| 冻结超参自检 | `feature_dim=106`、`hidden=64`、`lr=0.003`、`Policy` |

**关于「未训练策略应在 70–110 决策」的核查**：实测 108.09，落在该区间；min 30、max 300，
**不是恒 0 也不是恒 300**，2 条走满 300 → 观测/死亡判据接对了。
（中位数 74.5、Q1 44 说明分布是右偏的：大多数早死，少数活到 200–300，这也解释了均值 > 中位数。）

### 7.2 `--mode cfair --seeds 11 --policy-seed 0 --episodes 30`

| 项 | 值 |
| --- | --- |
| 墙钟 | **7.756 s**（`real 7.839 s`），其中门 3.687 s、前缀 1.774 s |
| valid / invalid | 30 / 0 |
| 平均 return / 中位数 / Q1 / Q3 | **66.03** / 51.0 / 43.5 / 61.0 |
| survived | 1 |
| 每 episode | **0.0438 s**（平均 133.43 帧；不读 HAZARDS，故比臂 A 便宜） |

### 7.3 `--mode constant --seeds 11 --deterministic-constant 15 --episodes 1`

| 项 | 值 |
| --- | --- |
| return / frames / `first_death_offset` | 272 / 545 / **544** |
| 死亡帧 | 9208 |
| 该 episode 墙钟 | 0.1772 s；整次运行 6.642 s（`real 6.767 s`） |

> 任务书里「cand 15 的 R24 offset 是 520」是 **window 12** 的值；window 11 是 544（更长，
> 同样验证了长存活路径）。为了让「520」这个数被自动钉住，额外跑了下面这条：

### 7.4 `--mode constant --seeds 11,12,17,18 --deterministic-constant 15 --episodes 4`
（同时验证 4 父进程并行 + episode 轮转）

| window | return | frames | offset | death frame |
| ---: | ---: | ---: | ---: | ---: |
| 11 | 272 | 545 | 544 | 9208 |
| **12** | 260 | 521 | **520** | **9184** |
| 17 | 45 | 91 | 90 | 8754 |
| 18 | 257 | 516 | 515 | 9179 |

window 12 的 `offset=520`、`death_frame=9184` 与 R24 **逐位相同**。整次运行 13.358 s
（`real 13.45 s`），4 个父进程同时存活，每个各自走完 2,165 点前缀（全 0 不符）并 PARK。

### 7.5 其他两条（用于覆盖 CLI 的其余路径）

| 运行 | 结果 |
| --- | --- |
| `--mode train --seeds 13,14,15,16 --policy-seed 1 --episodes 8` | 8/8 valid，墙钟 15.65 s（`real 16.10 s`），轮转 13→14→15→16→…，`updates=8` |
| `--mode eval --seeds 11 --load-policy <上面的 ckpt> --episodes 2` | 2/2 valid，墙钟 9.014 s，`mean_return=43.5`，`mean_episode=0.0994 s`；`summary.arm.loaded_policy` 记录了 ckpt 路径与 sha256 → `--load-policy` 通路可用 |
| `--mode constant --seeds 11,12 --sweep-constants` | 36/36 valid，墙钟 11.116 s（`real 11.20 s`），见 §5 |

---

## 8. 失败路径的真实证据（不是 mock）

`.tmp_v432_arm/invalid_path_test.json`（脚本 `.tmp_v432_arm/test_invalid_path.py`）：
在一条 episode 正常跑着的时候，用 `SIGKILL` 杀掉**真正在驱动它的那个 child 进程**
（用 `pgrep -P <template pid>` 找到，因为 `fork.cpp` 的 child 是从模板进程 fork 出来的）：

```json
{"step": "episode_after_kill",
 "record": {"invalid": true,
            "error": "HarnessError: 'CHILD 1 STEP 101 1' -> ERR child-read",
            "wall_s": 0.0336,
            "quit_reply": "ERR HarnessError: 'CHILD 1 QUIT' -> ERR child-write',
            "parent_alive": true}}
{"step": "episode_after_failure",
 "record": {"return_decisions": 272.0, "frames": 545, "first_death_offset": 544,
            "survived": false, "invalid": false, "error": null}}
DEBUG_end: ... threads=1 frames=8663
```

结论：**协议错误 → 落盘 `invalid` + 原始 error 文本**，且 parked 模板不受影响、下一条 episode
照常有效（544 offset 与 §7.3 完全一致，说明父进程状态没有被污染）。

> 顺带发现引擎侧的一条限制（不属本轮修复范围，已记入 §10）：`fork.cpp::TemplateLoop` 只在
> `CHILD <h> QUIT` **成功转发并收到回复**时才 `waitpid` 回收槽位；一个崩溃/被杀掉的 child 会
> 永久占住 32 个槽位中的 1 个。runner 的对策是：把它记成 invalid 并继续；若槽位耗尽，
> 后续 `SPAWN` 会收到 `ERR spawn-capacity`，同样落成 invalid 而不是静默。

---

## 9. 音频（AGENTS.md §9.3）

每一次引擎启动前都对本窗口的私有 data dir 重新执行：

```
/root/v400-venv/bin/python tools/rl/v400_make_cfg.py --out   <dir>/th08.cfg
/root/v400-venv/bin/python tools/rl/v400_make_cfg.py --inspect <dir>/th08.cfg --json
```

inspect 结果必须 `musicMode=playSounds=musicVolume=sfxVolume=0`、`problems=[]`、60 字节，
否则 runner **拒绝启动引擎**（`build_private_data_dir` 里 fail-closed）。
启动环境：`SDL_AUDIODRIVER=dummy`、`DISPLAY` / `WAYLAND_DISPLAY` 未设（runner 自己 unset）。

跑完用 `tools/rl/v431_audio_cfg_audit.py::decode` 的**同一套字节偏移与 muted 规则**审计
自己的目录（脚本 `.tmp_v432_arm/audit_audio_self.py`，**不调用它的 `main()`**，
因此 `Document/.../R14/audio_cfg_audit.json` 未被覆盖）：

| 项 | 值 |
| --- | --- |
| `.tmp_v432_arm` 下 `th08.cfg` | 19 个全部解码成功（60 B）：**muted 19 / audible 0** |
| 生成的 cfg sha256 | `cc062cfbf9fd2c14a1225376e182beffc52f964c342c187b409045f495d5f0fa`（每次运行都相同 → 确定性） |
| `/root/v400-data/game` | **只读、未写**：`th08.cfg` mtime 仍是 `2026-11-15T11:00:44`（解码 `playSounds=1`，与我们无关，本轮从未改它）；`score.dat`/`modern-files.txt` mtime `2026-11-15T11:00:50`；两个 `.dat` mtime `2026-11-07` |
| 收尾进程 | `pgrep -x th08-modern` → **空** |

审计原文：`.tmp_v432_arm/audio_cfg_audit_self.json`。

---

## 10. 与预注册的一致性 + deviations

### 10.1 一致（逐条对照）

| 预注册条款 | 实现 |
| --- | --- |
| §2.1–§2.5 五条断言 | 全部实现，fidelity 与每次 train/eval 运行都跑（§2.3/§2.2/§2.5 是**每个父进程**各跑一次） |
| §2 fail-closed「整个运行作废」 | `FidelityError` → 不产出臂结果，`aborted: true`，退出码 2 |
| §3.1 窗口 13–16 / 11,12,17,18，锚点 8664、段长 300 决策 | 硬编码并拒绝越界（`assert_windows`，`--mode train` 拒绝 dev 窗口） |
| §3.2 观测 / 模型 / 动作 / 决策 2 帧 / 奖励 +1 / 优化式 / lr 3e-3 / clip 1.0 / hidden 64 | 全部按 §3.2；`build_features`/`Policy`/更新块从 `v431_arm_a.py` import/逐字复制 |
| §3.2 每 episode 起点 = RESET→8663→PARK→SPAWN | 每个父进程一次，episode 之间复用 parked 模板（等价，且是成本前提） |
| §3.2 policy seed 0,1,2 / 每种子 4,000 episode | 通过 `--policy-seed` / `--episodes` 支持，本轮只跑 smoke |
| §3.3 eval_only 不更新、单 episode 上限 300 决策 | `--mode eval/cfair/constant` 强制 `eval_only=True` |
| §3.4 C-fair = 逐决策 18 路均匀随机 | `random.Random(policy_seed).randrange(18)` 每决策一次 |
| §3.4 恒定动作 = 确定性 | `--mode constant`，`--sweep-constants` 一次跑满 18 个 |
| §4.4 dev 窗口不得用于训练 | `--mode train` 传 dev 窗口直接报错 |
| §6 结果文件命名 | 正式文件留给下一轮（本轮产物在 `.tmp_v432_arm/`，见开头说明） |

### 10.2 deviations / 实现层面的差异（全部在此声明）

1. **`survived` 的边界定义比 `v431_arm_a` 更严。** `v431_arm_a` 用
   `survived = len(rewards) >= decisions`，当「最后一条决策的第 2 帧死亡」时会得到
   `survived=True` 但 `return=299`（自相矛盾）。本 runner 用
   `survived = (died_at is None) and decisions_executed == decisions`，即 H2 的「走满 300 决策」。
   **奖励/return 的算法一字未改。**
2. **`lr` 取 §3.2 的 3e-3**，而 `v431_arm_a.py` 的 `--lr` 默认是 `1e-2`。按预注册取 3e-3
   （`--lr` 默认即 3e-3；若显式改动会写进 `deviations`）。
3. **决策起点观测的读取时机**：见 §6，少一次 `STATE` 往返，内容等价（有实测证据）。
4. **`cfair` / `constant` 不读 `HAZARDS`**（不需要观测；HAZARDS 不推进帧，轨迹不可能改变）。
5. **episode 串行执行**（父进程并行 ≤4，episode 不并行）。原因：REINFORCE 的更新顺序与
   `torch.distributions.Categorical` 的抽样顺序必须与 episode 编号一一对应，否则同一条命令
   两次运行不可复现。代价：墙钟按串行计（预注册 §5 的估算本来就是串行的）。
6. **§2.4 的 R24 复现是「每次运行一次」**，跑在专用的 seed-12 父进程上；该父进程在窗口父进程
   启动**之前**就关闭，所以并发父进程数始终 ≤4。为保证 §2.4 的「同一个二进制、同一 data 目录」，
   seed-12 门父进程使用的 data dir 就是 **window 0 的那个目录**（同一路径，先后使用）。
7. **`--sweep-constants`（新增开关）**：§3.3 要求「18 个恒定动作 × 每窗 1 次」。若按
   `--deterministic-constant` 一次一个候选跑，会有 36 次进程启动、每次都要重跑 §2 门 + 4 次前缀
   （≈6.5 min 开销，而 episode 本身只有 ~15 s）。sweep 在**一次 PARK** 内跑完 18 个候选 × N 窗口，
   产出与 18 次单跑完全相同（§5 已用 window 12 的 18/18 交叉验证）。这是实现方式，不是设计改动。
8. **`--out` 的 JSONL 在每次运行开始时清空**（一次运行一个文件），不跨运行追加。
9. **`exit=1` 但既无死亡也无通关的帧**：`counterfactual._terminal_of` 会抛
   `CounterfactualError`，runner 把它记成该 episode invalid（不猜）。本轮 0 例。
10. **stage_clear**：若某段 episode 中途通关，会以 `terminal="stage_clear"` 结束、
    `survived=False`（不走满 300 决策）。本轮 0 例。
11. **`--mode fidelity` 只接受 seed 12**（`--seeds 12`，默认值）：§2.4 的 18 个
    `first_death_offset` 只有 window 12 有真值（R24），对别的窗口跑「fidelity」只能验证
    §2.1/2.2/2.3/2.5 而无法验证最关键的 §2.4，因此 runner 直接拒绝，而不是产出一份看起来
    完整的报告。其余窗口的 §2.3/§2.2/§2.5 由 train/eval/cfair/constant 每次运行时的
    逐父进程断言覆盖：本轮共 **14 次父进程前缀走查、覆盖全部 8 个窗口（11–18）**，
    每次都是 2,165 点 / 0 不符 / 停在 frame 8663（聚合自 9 份 `runs/*/run.log`）。

> 字段约定：`terminal` 为 `null` 表示这 300 决策内**没有**终止事件（`survived=true`）。
> 本轮 181 条 episode 的 `terminal` 只有两种取值：`first_death`（178 条）与 `null`
> （3 条，正好等于 3 条 `survived=true`）。

---

## 11. 正式实验预算（基于本轮实测换算）

实测单价（同一引擎、同一 data dir 来源、静音）：

| 分量 | 实测 |
| --- | --- |
| §2 门（含 18 候选 + 2 次重复 spawn） | **3.55–3.82 s**（11 次运行实测 3.552 / 3.589 / 3.620 / 3.621 / 3.644 / 3.672 / 3.687 / 3.715 / 3.718 / 3.719 / 3.816 s） |
| 每父进程前缀 8,663 帧 + `FRAME` | **1.72–1.86 s**（0.207 ms/帧；上一轮 1.43 s，本轮机器更忙） |
| `PARK` | 0.78–0.87 ms |
| `SPAWN` | 0.6–2.4 ms |
| 每决策（臂 A：HAZARDS + 2×(STEP+STATE)） | ≈ **1.52 ms** |
| 每决策（C-fair / constant：2×(STEP+STATE)） | ≈ **0.68 ms** |
| 每 episode（臂 A） | 0.02 s 固定开销 + 1.52 ms × 决策数；实测均值 0.185 s（108 决策） |
| 每 episode（C-fair） | 0.044 s（66 决策） |

正式实验推算（§3.2 / §3.3 的样本量）：

| 项 | 数量 | 预计 |
| --- | ---: | ---: |
| 训练 3 种子 × 4,000 | 12,000 ep | 每种子 4,000 × 0.185 s ≈ 740 s；**3 种子 ≈ 37 min**（若训练后均值涨到 150–200 决策，则升到 **49–64 min**） |
| dev 臂 A 评测 3 种子 × 4 窗 × 300 | 3,600 ep | 0.185–0.28 s/ep → **11–17 min** |
| C-fair 1,200 ep | 1,200 ep | **≈ 1.1 min** |
| 常量 18 × 8 = 144 ep | 144 ep | sweep 2 次（每次 4 窗口）：2 × (3.7 + 4×1.8) + 144×0.10 ≈ **0.6 min**（若不用 sweep 则 ≈6.5 min） |
| 每次运行的门 + 前缀 | 约 12 次进程 | **≈ 2.2 min** |
| **合计** | | **≈ 52–86 min**（预注册 §5 估 43 min，实测单价偏高 1.2–2.0×） |

即：**一次完整正式实验预计 ≈1 小时（52–86 min，取决于训练后 episode 变长多少）**，
瓶颈是训练 episode 数 × 决策长度，与预注册的量级判断一致。

---

## 12. 本轮**没有**做（留给下一轮）

* 不跑正式实验：没有 12,000 训练 episode、没有 dev 评测、没有 H1/H2 统计；
* 不产出 §6 的正式结果：`train_seed{0,1,2}.jsonl`、`eval_armA.jsonl`、`eval_cfair.jsonl`、
  `constants.json`、`analysis.json`、`RUN.md` 一个都没有；`evidence/FORK/FIDELITY.{json,md}`
  已存在但**是重算版**（见开头说明），本轮没有覆盖它，也没有把 smoke 数字写进去。
  下一轮必须决定正式运行的门记录落到哪里（建议：`--out` 指向新文件名，例如
  `evidence/FORK/FIDELITY_live.json`，或让 `RUN.md` 明确标注哪个是重算、哪个是活体），
  因为 §6 预命名的那个路径已经被重算版占用；
* 像素臂 B/C 仍不可运行（obs-v3 需要 GL 路径 → `threads=5` → `PARK` `ERR park-unsafe`）；
* 未对 `fork.cpp` 的 32 槽位泄漏做任何 `third_party` 改动（禁止项）。

---

## 13. 文件清单（绝对路径）

| 文件 | 内容 |
| --- | --- |
| `D:\WorkShop\Touhou_RL\tools\rl\v432_fork_arm.py` | runner（1,439 行，唯一新增的代码文件） |
| `D:\WorkShop\Touhou_RL\.tmp_v432_arm\fidelity.json` | §2 五条断言的完整 JSON（含全部原文、18 行表、重复 spawn、父进程未被污染） |
| `D:\WorkShop\Touhou_RL\.tmp_v432_arm\smoke_train_seed13.jsonl` | 100 条训练 episode 记录 |
| `D:\WorkShop\Touhou_RL\.tmp_v432_arm\smoke_cfair_seed11.jsonl` | 30 条 C-fair |
| `D:\WorkShop\Touhou_RL\.tmp_v432_arm\smoke_constant_c15_seed11.jsonl` | 1 条 cand 15（window 11） |
| `D:\WorkShop\Touhou_RL\.tmp_v432_arm\smoke_constant_c15_4win.jsonl` | 4 窗 × cand 15（含 window 12 = R24 520） |
| `D:\WorkShop\Touhou_RL\.tmp_v432_arm\smoke_constant_sweep_11_12.jsonl` | 36 条 18 候选 sweep（window 12 18/18 交叉验证） |
| `D:\WorkShop\Touhou_RL\.tmp_v432_arm\smoke_train_4win.jsonl` | 4 窗训练轮转（8 条） |
| `D:\WorkShop\Touhou_RL\.tmp_v432_arm\smoke_eval_seed11.jsonl` | `--load-policy` 评测通路（2 条） |
| `D:\WorkShop\Touhou_RL\.tmp_v432_arm\invalid_path_test.json` | 真实杀子进程 → invalid 证据 |
| `D:\WorkShop\Touhou_RL\.tmp_v432_arm\idle_stability.json` | 观测读取时机等价的实测证据 |
| `D:\WorkShop\Touhou_RL\.tmp_v432_arm\audio_cfg_audit_self.json` | §9.3 自审（muted 全过、只读源未被写） |
| `D:\WorkShop\Touhou_RL\.tmp_v432_arm\runs\<tag>\` | 每次运行的 `run.log` / `gate.json` / `summary.json` / 引擎 stderr |
| `D:\WorkShop\Touhou_RL\.tmp_v432_arm\ckpt\smoke_train_seed13.pt` | smoke 训练出的临时 checkpoint |
| `D:\WorkShop\Touhou_RL\Document\Update\Alpha\v4.3.2\evidence\FORK\IMPLEMENTATION.md` | 本文 |
