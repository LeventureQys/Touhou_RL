# v4.3.2 `evidence/FORK` — fork 保真证据包（FIDELITY）

> **本文件由脚本生成，不含手抄数字。** 生成器：`.tmp_v432_evidence/recompute_fork_evidence.py`（纯 stdlib，只读 `.tmp_v432_fork/` 与 `.tmp_v432_park/` 的原始 JSON/JSONL，**不启动引擎**）。
> 运行日志：`.tmp_v432_evidence/recompute.log`；机读版：`FIDELITY.json`（同目录，schema `v432-fork-fidelity/1`）。判据来源：`Document/Update/Alpha/v4.3.2/PREREGISTRATION_FORK_001.md` §2（sha256 `80bb52f9c95dc9614682e47ad85d019c3e7d873a24b19d178aca81028bf87c95`，FROZEN）。

引用的原始产物（仓库相对路径）：

| 文件 | 角色 |
| --- | --- |
| `.tmp_v432_fork/phase_a.json` / `phase_a_checks.jsonl` / `phase_a_frame_ms.json` | 阶段 A：shadow 前缀 8,664 帧逐帧校验 |
| `.tmp_v432_fork/phase_b.json` / `phase_b_traces.jsonl`（+ `phase_b_run1.*` 第一次同命令运行） | 阶段 B：PARK → 18 次 SPAWN → 逐帧 CHILD |
| `.tmp_v432_fork/smoke.json` | 步 0 冒烟：PARK/SPAWN/CHILD 基本语义 |
| `.tmp_v432_fork/branch_crosscheck.json` | 独立 `BRANCH` 路径交叉核对 |
| `.tmp_v432_fork/report.json` / `REPORT.md` | 既有汇总（**只用于对比差异，不作为本文件数字来源**） |
| `.tmp_v432_park/park_diag.json` / `shadow_multipark.json` / `mode_summary.json` / `proc_*.txt` / `gdb_shadow_nodisplay.txt` / `client_identity.py` | 角色/线程/PARK 诊断 |
| `Document/Update/Alpha/v4.3.1/evidence/R24/c4_dense.json` | 参考真值：18 个 `first_death_offset` |
| `Document/Update/Alpha/v4.3.1/evidence/R26/hazards_available.json` / `hazard_probe.json` | 参考真值：`engine_frame=8663`、`STATE`/`HAZARDS` 240 字符 head、`nb/nl/ne` |
| `Document/Update/Alpha/v4.3.1/evidence/R28/screen_split.json` | 参考真值：9 窗口筛选与 4/4 切分 |

## 1. 五条保真门总表

| # | §2 判据（摘要） | 结论 | 重算值 | 证据（相对路径） |
| --- | --- | --- | --- | --- |
| 1 | `HELLO` 回 `role=shadow` | **PASS** | 3/3 条记录 `role=shadow`（A/B/smoke 三次独立启动） | `phase_a.json`（`raw.HELLO`）、`phase_b.json`（`raw.HELLO`）、`smoke.json` |
| 2 | `DEBUG` 回 `threads=1`（PARK 前后各一次） | **PASS** | 14 条 `DEBUG` 全部 `threads=1`；PARK 前 `frames=8663`，PARK 后（20 次 SPAWN + 18 次子运行之后，`frames=8664`）仍 `threads=1` | `phase_b.json`（`raw.DEBUG_before_park`/`raw.DEBUG_end`）、`smoke.json`、`shadow_multipark.json`、`park_diag.json` |
| 3 | 走完 frame=8663 时逐帧 hash 与 S1c 录制值相等（§2 写 2,165 个校验点） | **PASS** | 从 `phase_a_checks.jsonl` 重数：**2166 个校验点 / 0 不符**；其中帧 ≤ 8660 的 **2165 个 / 0 不符**（数量与 R24 `restore_hash_checks=2165` 相同），第 2166 个是帧 8664 | `phase_a_checks.jsonl`、`phase_a.json`、`phase_b.json`（`prefix`） |
| 4 | 18 个恒定动作 `first_death_offset` 与 R24 **18/18** 相等 | **PASS** | **18/18**；每个候选同时满足 `offset` 与 `frames_executed` 都与 R24 相同（18/18），且 offset 的三种独立定义互合 | `phase_b.json`（`children[]`）+ `R24/c4_dense.json` |
| 5 | `PARK` 回 `OK park=1 … frame=8663` | **PASS** | `OK park=1 template=1 pid=547 frame=8663`；PARK 前 `FRAME`/`DEBUG` 均为 8663；8 条 PARK 回执的 `frame` 全部等于停机时引擎帧 | `phase_b.json`、`smoke.json`、`shadow_multipark.json`、`branch_crosscheck.json` |

**`gates_all_pass = true`**（任一不成立即 `S-fork`：本次运行作废）。

## 2. 门 1 — `HELLO` 回 `role=shadow`

| 运行 | 回执 |
| --- | --- |
| `phase_a.json:raw.HELLO` | `OK hello proto=1 harness=1 role=shadow frames=0` |
| `phase_b.json:raw.HELLO` | `OK hello proto=1 harness=1 role=shadow frames=0` |
| `smoke.json:HELLO` | `OK hello proto=1 harness=1 role=shadow frames=0` |

重算依据：对三条回执做 `role=(\w+)` 提取，三条均为 `shadow`。引擎同一性：

| 记录 | engine sha256 |
| --- | --- |
| `phase_a.json` | `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6` |
| `phase_b.json` | `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6` |
| `fork_verify.py:ENGINE_SHA` | `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6` |

三次运行的 `engine` 路径字符串也完全相同（`/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern`）。二进制本体在 WSL（`/root/...`），本包未重新 hash，见 §13 L4。

## 3. 门 2 — `DEBUG` 回 `threads=1`（PARK 前后各一次）

| 采样点 | threads | frames | 回执（节选） |
| --- | ---: | ---: | --- |
| `phase_a:DEBUG_before_reset` | 1 | 0 | `OK curState=-1 setupState=0 subthread=0 globals=0 stage=0 difficulty=0 shot=0 isReplay=0 isDemo=` |
| `phase_a:DEBUG_after_reset` | 1 | 0 | `OK curState=2 setupState=0 subthread=0 globals=1 stage=0 difficulty=1 shot=0 isReplay=0 isDemo=0` |
| `phase_a:DEBUG_after_walk` | 1 | 8664 | `OK curState=2 setupState=0 subthread=0 globals=1 stage=0 difficulty=1 shot=0 isReplay=0 isDemo=0` |
| `phase_b:DEBUG_before_reset` | 1 | 0 | `OK curState=-1 setupState=0 subthread=0 globals=0 stage=0 difficulty=0 shot=0 isReplay=0 isDemo=` |
| `phase_b:DEBUG_after_reset` | 1 | 0 | `OK curState=2 setupState=0 subthread=0 globals=1 stage=0 difficulty=1 shot=0 isReplay=0 isDemo=0` |
| `phase_b:DEBUG_before_park` | 1 | 8663 | `OK curState=2 setupState=0 subthread=0 globals=1 stage=0 difficulty=1 shot=0 isReplay=0 isDemo=0` |
| `phase_b:DEBUG_end(after PARK+20 spawns+18 child runs)` | 1 | 8664 | `OK curState=2 setupState=0 subthread=0 globals=1 stage=0 difficulty=1 shot=0 isReplay=0 isDemo=0` |
| `smoke:DEBUG(before PARK)` | 1 | 0 | `OK curState=-1 setupState=0 subthread=0 globals=0 stage=0 difficulty=0 shot=0 isReplay=0 isDemo=` |
| `smoke:DEBUG_after(after child quit + PARK2)` | 1 | 0 | `OK curState=2 setupState=0 subthread=0 globals=1 stage=0 difficulty=1 shot=0 isReplay=0 isDemo=0` |
| `park_diag:debug_before_park` | 1 | 400 | `OK curState=2 setupState=0 subthread=0 globals=1 stage=0 difficulty=1 shot=0 isReplay=0 isDemo=0` |
| `shadow_multipark:f400:debug_before_park` | 1 | 400 | `OK curState=2 setupState=0 subthread=0 globals=1 stage=0 difficulty=1 shot=0 isReplay=0 isDemo=0` |
| `shadow_multipark:f1200:debug_before_park` | 1 | 1200 | `OK curState=2 setupState=0 subthread=0 globals=1 stage=0 difficulty=1 shot=0 isReplay=0 isDemo=0` |
| `shadow_multipark:f2400:debug_before_park` | 1 | 2400 | `OK curState=2 setupState=0 subthread=0 globals=1 stage=0 difficulty=1 shot=0 isReplay=0 isDemo=0` |
| `shadow_multipark:f4800:debug_before_park` | 1 | 4800 | `OK curState=2 setupState=0 subthread=0 globals=1 stage=0 difficulty=1 shot=0 isReplay=0 isDemo=0` |

全部 14 条采样 `threads=1`。作为对照，`env` 角色（有/无 `DISPLAY`）都是 `threads=5` 并得到 `ERR park-unsafe role=shadow-required threads=5 setup=0 null_device=0`（§12）。这一门的意义是：PARK 的前置条件是**单线程**，而 `threads=1` 只有在 shadow 角色下成立。

## 4. 门 3 — 前缀 8,664 帧逐帧 hash（校验点总数与不符数都是自己数的）

从 `phase_a_checks.jsonl` 逐行重算（不是抄 `phase_a.json` 的 `checks`/`mismatches`）：

| 项 | 值 |
| --- | --- |
| 校验点总数 | **2166** |
| 不符数（`match=false` 或 `expected≠got`） | **0** |
| 首个不符 | `None` |
| 覆盖帧 | 4 … 8664，步长 4，帧号无重复 = True |
| 其中帧 ≤ 8660（数量与 R24 的 2,165 个 restore 校验相同） | 2165 个 / 0 不符 |
| 第 2166 个（帧 8664，R24 未走到） | `expected=3ee412312d87c336` `got=3ee412312d87c336` |
| 末帧 hash | `3ee412312d87c336` |
| RESET 后 hash（= 录制帧 0） | `83d953750afaea5a` |

交叉核对：`phase_a.json` 记录 `checks=2166 / mismatches=0 / checkpoints_r24_comparable=2165 / checkpoint_frames_total=2166`，与重算一致；`phase_b.json` 的 `prefix` 段记录 `checks=2165 / mismatches=0`；其逐条记录未落盘，但 `prefix_frames=8663` 与 A 阶段同一次行走一致，所以这 2165 个校验点应当就是上面重算出的帧 ≤ 8660 子集（同数 2165）——这是**同数 + 同构造**的推断，不是逐条比对（§13 L2）。

`expected` 列本身是 S1c tape 的录制值（由 `fork_verify.py` 用 `tools.rl.v431_dense_driver.build_masks` 从 tape 构造）。本门重算的是 **`expected == got` 在全部 2,166 个校验点上成立**；重算 `expected` 需要 tape（§13 L3）。

**为什么 §2 写 2,165 而 §1 写 2,166**：两次行走的帧数不同——门 3 描述的是“父进程走到 frame=8663”（B 阶段/R24 的前缀，8663 帧 → 2165 个校验点）；A 阶段实际多走一帧到 8664，于是多出帧 8664 这一个校验点（2166 = 2165 + 1）。两个数都对，指的是不同的行走。

**锚点同一性（新增的离线可验证项）**：停在 8663 后，父进程用录制 mask 走一步就得到帧 8664，其 hash 与`phase_a_checks.jsonl` 里帧 8664 的录制值相同（`3ee412312d87c336`）；而在 8663 上 `BRANCH` 得到的 hash 是 `478b642e00d85eda`，两者不同——说明 8663 与 8664 确实是两个不同的帧，PARK 的帧号不是可有可无的标签。

## 5. 门 4 — R24 的 18 个 `first_death_offset`，18/18

对齐方式（**不照抄 `phase_b.json` 的 `r24_offset`/`delta` 列**）：

1. 从 `R24/c4_dense.json` 的 `rows[]` 按 `cand` 取出 `first_death_offset` 与 `frames_executed`（18 行，cand 0…17）；
2. 从 `phase_b.json` 的 `children[]` 按 `cand` 取出子进程侧数据，并用**三种互相独立的定义**从原始字段重算 shadow 侧 offset：
   * `deaths_seen[0].j - 1`（第一次 `deaths` 增加的那次 CHILD STEP 的序号减 1）；
   * `frames_executed - 1`；
   * `deaths_seen[0].frame - 8664`（绝对死亡帧减 R24 锚点帧）；
3. 三者与产物里的 `first_death_offset` 字段在 18/18 上全部一致（`three_definitions_agree_all = true`），且 `len(trace) == frames_executed` 也在 18/18 上成立；
4. `delta = shadow − r24`，并要求 `frames_executed` 也等于 R24 的 `frames_executed`（否则 offset 相等可能是巧合）。

| cand | mask | r24_offset | shadow_offset | delta | frames_executed（shadow / R24） | first_death_frame | match |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 0 | 1 | 195 | 195 | +0 | 196 / 196 | 8859 | yes |
| 1 | 17 | 124 | 124 | +0 | 125 / 125 | 8788 | yes |
| 2 | 145 | 58 | 58 | +0 | 59 / 59 | 8722 | yes |
| 3 | 129 | 306 | 306 | +0 | 307 / 307 | 8970 | yes |
| 4 | 161 | 286 | 286 | +0 | 287 / 287 | 8950 | yes |
| 5 | 33 | 201 | 201 | +0 | 202 / 202 | 8865 | yes |
| 6 | 97 | 315 | 315 | +0 | 316 / 316 | 8979 | yes |
| 7 | 65 | 310 | 310 | +0 | 311 / 311 | 8974 | yes |
| 8 | 81 | 176 | 176 | +0 | 177 / 177 | 8840 | yes |
| 9 | 5 | 256 | 256 | +0 | 257 / 257 | 8920 | yes |
| 10 | 21 | 118 | 118 | +0 | 119 / 119 | 8782 | yes |
| 11 | 149 | 60 | 60 | +0 | 61 / 61 | 8724 | yes |
| 12 | 133 | 361 | 361 | +0 | 362 / 362 | 9025 | yes |
| 13 | 165 | 286 | 286 | +0 | 287 / 287 | 8950 | yes |
| 14 | 37 | 269 | 269 | +0 | 270 / 270 | 8933 | yes |
| 15 | 101 | 520 | 520 | +0 | 521 / 521 | 9184 | yes |
| 16 | 69 | 391 | 391 | +0 | 392 / 392 | 9055 | yes |
| 17 | 85 | 304 | 304 | +0 | 305 / 305 | 8968 | yes |

**18/18 全部相等**（`r24_all_match = true`）；18 个候选的`frames_executed` 也全部与 R24 相同（`frames_equal_all = true`）。预注册 §2 冻结的向量 `[195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520, 391, 304]` 与 R24 记录逐项相同（`prereg_vector_equals_record = true`）。

## 6. 门 5 — `PARK` 回 `OK park=1 … frame=8663`

| 项 | 值 |
| --- | --- |
| PARK 回执 | `OK park=1 template=1 pid=547 frame=8663` |
| `template` / `pid` | 1 / 547 |
| PARK 前 `FRAME` | `OK frame=8663` |
| PARK 前 `DEBUG` | `frames=8663`、`threads=1` |
| 全部 PARK 回执（8 条） | `[0, 0, 8663, 8663, 400, 1200, 2400, 4800]` |

所有 PARK 回执都以 `OK park=1` 开头，且回执里的 `frame` 等于停机那一刻的引擎帧（`park_frame_equals_pre_park_frame_all = true`）。PARK 也不会推进父进程（§9）。

## 7. 为什么 PARK 必须停在 frame 8663，而不是 8664

1. **R26 记录的前缀终点是引擎帧 8663**：`R26/hazard_probe.json` 的 `walk = {frames: 8663, hash_checks: 2165, hash_mismatches: 0, engine_frame: 8663}`；`phase_b.json` 的 `FRAME_before_park` 同样是 8663，`PARK` 回执也是 8663。
2. **帧计数语义**：`CHILD <h> STEP <mask> 1` 在停在引擎帧 F 的子进程上执行后得到 F+1。`smoke.json` 直接在帧 0 上验证了这一点：`OK park=1 template=1 pid=402 frame=0` 之后 5 次 `STEP` 的返回帧为 [1, 2, 3, 4, 5]。
3. **R24 的 offset 定义是 `death_frame − 8664`**：对 18/18 成立（见 §5 的三种定义；例如 cand0 `first_death_frame=8859`、`offset=195`，8859 − 8664 = 195），且 `frames_executed = offset + 1`。也就是说 **offset 0 对应帧 8664 的那一帧动作**。
4. 因此停在 8663 时，子进程的第一次 STEP 正好执行帧 8664 —— 与 R24 的分段起点逐帧对齐（这正是 §4 的锚点同一性）。

**若停在 8664 会怎样**：子进程的第一次 STEP 会执行帧 8665（而不是 8664），整条确定性轨迹在绝对帧号上整体后移一帧，于是每个 `first_death_frame` 都 +1；按 R24 的定义 `offset = death_frame − 8664`，**18 个 offset 就整体 +1**，18/18 会立刻变成 18 个 `delta=+1`。

还有一条更隐蔽的后果：`fork_verify.py:440` 把 offset 记成 `first_death_offset = j − 1`（j = CHILD STEP 序号），这个定义**不含帧号**，所以停错帧时它仍会打印同样的 195/124/…/304，18/18 依旧“通过”。这正是 §2 门 5 要把 `frame=8663` 单独列为一条门、而不是只靠 offset 相等的原因。

## 8. 同 mask 两次 spawn 的逐位一致性

两条轨迹取自 `phase_b_traces.jsonl`：`cand` 相同、`mask` 相同，第二次带 `kind: duplicate`（由同一次 `--phase b` 运行里对同一 parked template 再 `SPAWN` 一次得到）。逐元素比较 hash 序列：

| cand | mask | 比较帧数 | hash diffs | primary / duplicate offset | 逐位相同 |
| ---: | ---: | ---: | ---: | --- | --- |
| 0 | 1 | 196 | 0 | 195 / 195 | True |
| 15 | 101 | 521 | 0 | 520 / 520 | True |

**`second_spawn_identical = true`**（两条轨迹长度也相等，不只是前缀相等）。`phase_b.json` 的 `duplicates[]` 记录与重算一致（`artifact_agrees = true`）。

跨两次独立运行的重复性（`phase_b_run1.*` 是同一命令的第一次运行，被人工改名保留；`make_report.py:29,47` 读它）：

* 18 个 offset：`run1 == run2` → **true**；
* 18 条完整 hash 轨迹：`run1 == run2` → **true**；
* `phase_b_traces_run1.jsonl` 与 `phase_b_traces.jsonl` 的 sha256 相同 → **true**。

## 9. 父进程未被 PARK/SPAWN 扰动（`parent_untouched`）

| 证据 | 重算值 |
| --- | --- |
| `smoke.json`：停在帧 0，子进程走 5 帧后父进程 `FRAME` | `frame=0`、`HASH frames=0` |
| `phase_b.json`：20 次 SPAWN + 18 次子运行之后，父进程只走 1 步 | `OK advanced=1 frame=8664 hash=3ee412312d87c336`（帧 8664 = 8663+1，且 hash 等于录制帧 8664 的 hash：True） |
| `branch_crosscheck.json`：`BRANCH` 在子进程里跑 300 帧后父进程 | `OK frame=8663`，`parent_frame_unchanged=[True, True]` |

**`parent_untouched = true`**。若子运行会推进父进程，20 次之后那一步就不会停在 8664，hash 也不会等于录制帧 8664。

## 10. 成本（全部重算）

### 10.1 单帧耗时（`phase_a_frame_ms.json`，8,664 个样本全量）

| 统计量 | 重算值 (ms) |
| --- | ---: |
| n | 8664 |
| mean | **0.1619** |
| p50 | **0.1507** |
| p95 | **0.2194** |
| min | 0.0724 |
| max | 5.622 |
| Σ 帧时间 | 1402.5 ms |

分位数口径：在排序后的样本上做线性插值（numpy `linear` 定义）。若改用最近秩，p50=0.1507、p95=0.2194（4 位小数下与上表一致）。与 `phase_a.json` 的 `frame_ms` 逐项比对（4 位小数）：mean=True、p50=True、p95=True、max=True、min=True（n 也相等 = True）。

> 阶段 B 也测了 8,663 帧，但它只把聚合值写进了 `phase_b.json`（`n=8663`、`mean=0.1516`、`p50=0.1397`、`p95=0.2005`），没有原始数组，因此**不可离线复算**（§13 L2）；上表用的是 A 阶段的全量数组。

### 10.2 PARK / SPAWN / CHILD 的相对时间（`phase_b.json`）

| 项 | 重算值 | 口径 |
| --- | ---: | --- |
| `PARK` | **0.84 ms** | `park_s=0.00084` × 1000；1 个样本 |
| `SPAWN` | mean **1.116 ms**（min 0.609 / max 1.649，n=21） | 仅聚合值；n 可复算：transcript 里 `OK spawned=1` 共 21 条 = 18 子进程 + 2 重复 + 1 探针 |
| 单个子进程（≤600 帧） | mean **0.0964 s**（min 0.0189 / max 0.2089，n=18） | 从 `children[].wall_s` 直接重算；18 项之和 1.7352 s |
| 每子帧 STEP | 0.2343 ms（p50 0.2164，p95 0.3904，n=5271） | `phase_b.json` 聚合值 |
| `CHILD STATE` / `CHILD HAZARDS` 往返 | 0.1189 / 0.8613 ms | `phase_b.json` 聚合值（HAZARDS 仅 n=3） |

### 10.3 相对 v4.3.1 env 角色的加速比

| 量 | 重算式 | 重算值 | 既有记录 |
| --- | --- | ---: | ---: |
| 单个 episode 等价成本 | 1.375 + 0.00084 + 0.0964 | **1.47224 s** | 1.472 s |
| 每 episode 加速比 | 72.6 / 1.47224 | **49.31×** | 49.31× |
| 18 个 episode（共享一次前缀） | 1306.6 / (1.375 + 0.00084 + 1.7352) | **419.99×** | 419.99× |
| 每帧加速比 | 7.7 / 0.1516 | **50.79×** | 50.79× |

env 侧参考值 72.6 s / 1306.6 s 与 `R24/c4_dense.json` 的 `cost` 段逐字相同（`mean_wall_s=72.6`、`total_wall_s=1306.6`）；`7.7 ms/帧` 在 R24 里**没有**出处（§13 D3）。若改用 A 阶段的单帧均值，每帧加速比为 47.57×。

## 11. 观测等价（子进程 `STATE`/`HAZARDS` vs R26 的 env 记录）

| 项 | 重算值 |
| --- | --- |
| `STATE` 长度 | 子进程声明 249 字符；R26 `reply_len=249` |
| `STATE` 可比前缀 | 存盘 200 字符 vs R26 head 240 字符，公共前缀 **200**，前 200 字符全等 = true |
| `HAZARDS` 长度 | 子进程 12778 字节 = R26 `reply_len 12778` → true |
| `HAZARDS` 可比前缀 | 存盘 200 字符 vs R26 head 240 字符，公共前缀 **200**，全等 = true |
| `nb/nl/ne` | 子进程 `nb=183 nl=0 ne=4` vs R26 `nb=183 nl=0 ne=4` → true |
| `STATE` 字段解码 | 25 个字段全部可解析（`frame=8663`、`deaths=0.0`、`lives_remaining=2.0`） |

注意：`phase_b.json` 里的 `STATE_head200_equal_r26` / `HAZARDS_head200_equal_r26` 都是 `false`，但那是因为它们拿 200 字符的 live 切片去和 R26 存的 240 字符 head 比长度（§13 N1）。本包重算的是**前 200 字符全等**，预注册 §1 说的 `240/240` 只能算“记录值”而非独立复算（§13 L1）。

## 12. 像素臂为什么仍不可用（`threads=5` → `park-unsafe`）

> 编号映射：预注册 §1 表末行把这条结论指向 `FIDELITY.md` §5；本文件为五条门各留了一节，因此该结论落在 §12，特此登记，避免引用悬空。

| 角色 / 环境 | 线程 | `DEBUG` | `PARK` |
| --- | ---: | --- | --- |
| shadow（无 `DISPLAY`，`SDL_AUDIODRIVER=dummy`） | 1（`/proc` 只有 `th08-modern`） | `threads=1` | `OK park=1 template=1 pid=547 frame=8663` |
| env（无 `DISPLAY`） | 5（th08-modern, llvmpipe-0, th08-modern, th08-mo:disk$0, SDLAudioP2） | `OK curState=2 setupState=0 subthread=0 globals=1 stage=0 difficulty=1 shot=0 isReplay=0 isDemo=0 threads=5 frames=400` | `ERR park-unsafe role=shadow-required threads=5 setup=0 null_device=0` |
| env（`DISPLAY=:0`，`LIBGL_ALWAYS_SOFTWARE=1`） | 5 | `OK curState=2 setupState=0 subthread=0 globals=1 stage=0 difficulty=1 shot=0 isReplay=0 isDemo=0 threads=5 frames=400` | `ERR park-unsafe role=shadow-required threads=5 setup=0 null_device=0` |

补充事实：

* env 角色即使**没有** `DISPLAY` 也会加载 GL/EGL/dri（`/usr/lib/x86_64-linux-gnu/dri/swrast_dri.so, /usr/lib/x86_64-linux-gnu/libEGL.so.1.1.0, /usr/lib/x86_64-linux-gnu/libEGL_mesa.so.0.0.0, /usr/lib/x86_64-linux-gnu/libGL.so.1.7.0, /usr/lib/x86_64-linux-gnu/libGLX.so.0.0.0, /usr/lib/x86_64-linux-gnu/libGLdispatch.so.0.0.0` …），线程数仍是 5，`PARK` 仍是 `ERR park-unsafe role=shadow-required threads=5 setup=0 null_device=0`；
* `offscreen` 与 `dummy` 视频驱动都起不来（`th08-modern: SDL_Init failed: offscreen not available` / `th08-modern: SDL_CreateWindow failed: OpenGL support is either not configured in SDL or not available in current SDL video driver (dummy) or platform`）；
* shadow 角色的 `gdb` 快照（`gdb_shadow_nodisplay.txt`）读到 `startupThreadState=0`, `subthreadActive=0`, `runningSubthreadHandle=(nil)`, `cfg.musicMode=0`, `cfg.playSounds=0`, `cfg.musicVolume=0`, `cfg.sfxVolume=0`，即无 GL 线程、音频 cfg 全 0；
* 早期 `park_diag.json` 那次 shadow PARK 是**超时**（`TimeoutError: no reply within 240.0s; buffer=b''`，argv `['/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern', '--rl-control=3,6', '--rl-role=shadow', '--data-dir=/mnt/d/WorkShop/Touhou_RL/.tmp_v432_park/data']`，seed 3042）；随后 `shadow_multipark.json` 用 `--rl-control 0,1` 的 shadow 进程在帧 400/1200/2400/4800 上四次 `OK park=1`，故那次超时已被取代，不构成“PARK 不可用”的证据。

结论：`PARK` 要求 `threads=1`；shadow 角色天然单线程，env 角色（像素臂唯一能跑的路径）必然多线程，引擎直接回 `ERR park-unsafe role=shadow-required threads=5`。所以本证据包只覆盖**状态臂**，像素臂 B/C 仍然不可 fork。这与预注册 §1 末行的结论一致（但把原因归到“线程数/PARK 前置条件”，不是 v4.3.1 说的 `_pair_cand` 拒绝双 mask）。

## 13. 与 `REPORT.md` / `report.json` / 预注册的差异

### 13.1 不一致项（已重算）

先说结论：`REPORT.md` / `report.json` 里的**数值**全部被重算复现——单帧 0.1619/0.1507/0.2194/5.622 ms、PARK 0.84 ms、child mean 0.0964 s、49.31×、419.99×、50.79×、2166/0、18/18。下面的 3 条不涉及这些数值本身：

| id | 位置 | 既有记录 | 重算 | 影响 |
| --- | --- | --- | --- | --- |
| D1 | phase_b.json:timings.env_reference.source claims the 7.7 ms/frame figure comes from the v4.3.1 R24 cost block | `env_reference = {frame_ms: 7.7, episode_s: [70.4, 72.6], source: 'v4.3.1 R24 cost block'}` | R24/c4_dense.json cost block keys = ['episodes', 'mean_wall_s', 'total_wall_s']; no frame_ms field. The episode figures DO match (mean_wall_s=72.6, total_wall_s=1306.6); the 7.7 ms/frame has no source in R24 and must be treated as an unattributed reference value. | attribution error (does not affect any gate) |
| D2 | PREREGISTRATION_FORK_001.md §2 item 3 ("2,165 checkpoints") vs §1 table ("2,166 recorded checkpoints") | `2165 / 2166` | phase_a_checks.jsonl holds 2166 checks at frames 4..8664 step 4; 2165 of them are at frames <= 8660 and are exactly R24's restore_hash_checks=2165; the extra one is frame 8664. Both numbers are correct for different walks (A walks 8664 frames, B/R24 walk 8663), the pre-registration just does not say which walk each belongs to. | wording (no data conflict) |
| D3 | PREREGISTRATION_FORK_001.md §5 budget row '训练 episode ≈ 0.15 s (均值 94 决策 → 188 帧 × 0.234 ms + HAZARDS ≈ 0.09 s)' | `188 × 0.234 ms ≈ 0.09 s` | 188 × 0.234 ms = 43.992 ms = 0.044 s; the parenthetical arithmetic does not reach 0.09 s. The 0.15 s figure itself is not contradicted by the measured components (child step 0.2343 ms, HAZARDS rtt 0.8613 ms). | arithmetic in a budget note (no gate depends on it) |

### 13.2 不可离线复算的项（不是矛盾，是缺原料）

| id | 项 | 原因 |
| --- | --- | --- |
| L1 | the 240/240 character equality with R26 | phase_b.json stores only the first 200 chars of the child's STATE/HAZARDS replies (the full HAZARDS reply was 12,778 bytes). The stored 200 chars match R26's 240-char head prefix, the counts match and the reply length matches, but the 240-char claim itself is a recorded field (phase_b.json:observation.HAZARDS_overlap_r26), not independently re-verifiable from this pack. |
| L2 | phase B's per-frame prefix timings / per-spawn milliseconds | phase_b.json keeps aggregates only (prefix frame_ms n=8663 mean 0.1516; spawn n=21 mean 1.116). Only phase A's 8,664-sample frame list and the 18 child wall_s values were written to disk. |
| L3 | the `expected` column of phase_a_checks.jsonl | it is the S1c tape's recorded hash. The gate re-verified here is expected==got for all 2,166 checkpoints; re-deriving `expected` needs the S1c tape (.tmp_v410_s1c/d1/shards/d1-s0d1-n3300-seed12-shard/labels.jsonl), an asset that is not part of this evidence pack. |
| L4 | engine binary sha256 | the three runs record the same 691bfd77… value and the scripts assert sha256(ENGINE)==ENGINE_SHA before launching, but the binary lives in WSL (/root/Touhou_RL/...) and is not re-hashed here. |

### 13.3 容易误读但已澄清的点

* **N1 — phase_b.json's *_head200_equal_r26 flags are False**：they compare a 200-char live slice with R26's 240-char head, so a length difference makes them False even though the bytes are equal. Recomputed here: STATE prefix 200/200 equal, HAZARDS prefix 200/200 equal (the overlap fields and REPORT.md §6 say the same).
* **N2 — REPORT.md §5 '1.43 s → 0.1619 ms/frame'**：1.43 s is the wall clock of the whole prefix phase, 0.1619 ms is the mean over the 8,664 stored frame samples (sum 1402.5 ms); wall/frames would be 0.1651 ms. Both are right under their own definition; quoted together they can be misread.
* **N3 — phase_b_run1.* are a second, independent `--phase b` run**：the scripts only write phase_b.json/phase_b_traces.jsonl; run1 is the kept first run (make_report.py:29,47 reads it for the repeatability verdict). Recomputed here: offsets_equal=True, traces_equal=True, trace files byte-identical=True.

## 14. 可复算性

| 结论 | 是否可离线复算 | 怎么复算 |
| --- | --- | --- |
| 门 1（role=shadow） | 是 | 读 `phase_a.json`/`phase_b.json`/`smoke.json` 的 `HELLO` 字符串 |
| 门 2（threads=1） | 是 | 读各 `DEBUG` 回执（含 `park_diag.json`、`shadow_multipark.json`） |
| 门 3（2166 校验点 / 0 不符） | 是 | 逐行读本目录 `phase_a_checks.jsonl`，比 `expected`/`got` |
| 门 4（18/18 offset） | 是 | `phase_b.json` 的 `children[]` × `R24/c4_dense.json` 的 `rows[]`（按 cand 对齐） |
| 门 5（PARK frame=8663） | 是 | 读 `phase_b.json` 的 `park` 与 `raw.FRAME_before_park` |
| 同 mask 两次 spawn | 是 | 逐元素比较本目录 `phase_b_traces.jsonl` 中同 `cand`/`mask` 的两条 `trace` |
| `parent_untouched` | 是 | `smoke.json` + `phase_b.json:post_park_parent` + `branch_crosscheck.json` |
| 成本 `frame_ms` | 是 | 对 `phase_a_frame_ms.json` 的 8,664 个样本求 mean/p50/p95/max |
| 成本 `park/spawn/child` | 部分 | `park_s`、`children[].wall_s` 可复算；`spawn_ms` 只有聚合值（n 可由 transcript 复算） |
| 观测等价 `240/240` | 部分 | 前 200 字符 + 长度 + `nb/nl/ne` 可复算；完整 12,778 字节回执未落盘 |

复算命令（不需要引擎、不需要 WSL）：

```powershell
python .tmp_v432_evidence/recompute_fork_evidence.py
```

脚本只读输入、只写 `Document/Update/Alpha/v4.3.2/evidence/FORK/**` 与 `.tmp_v432_evidence/**`，输出 `recompute.log` / `copy_sha256.json` / 本文件 / `FIDELITY.json` / `EVIDENCE_INDEX.md`，并复制三份小原始文件。

## 15. 证据包文件与 sha256

| 文件 | 字节 | 说明 | sha256 |
| --- | ---: | --- | --- |
| `phase_a_checks.jsonl`（本目录） | 220514 | 从 `.tmp_v432_fork/phase_a_checks.jsonl` 复制（复制前后 sha256 相同 = true） | `3e1eb00fe71a699be3a5c8d0f30584ce83c634741fb6e324ad095e63cc2db79d` |
| `phase_b_traces.jsonl`（本目录） | 106994 | 从 `.tmp_v432_fork/phase_b_traces.jsonl` 复制（复制前后 sha256 相同 = true） | `ffee73df838abe8ba21d06b65e124257e5652a880a99403d1da248adc3120166` |
| `smoke.json`（本目录） | 2045 | 从 `.tmp_v432_fork/smoke.json` 复制（复制前后 sha256 相同 = true） | `16a9fd08f0933f0bb5fda9d15606037bb86d6e46cc3a876fe098fefb8e96f5f5` |

另有 `FIDELITY.json`（机读汇总，含 `source_sha256`：61 个输入文件的 sha256）、`EVIDENCE_INDEX.md`（结论 → 证据 → 生成命令 → 可复算性）。

---

*生成于 2026-11-21T05:24:21Z（UTC），生成器 `.tmp_v432_evidence/recompute_fork_evidence.py`，引擎未启动，既有文件未修改。*
