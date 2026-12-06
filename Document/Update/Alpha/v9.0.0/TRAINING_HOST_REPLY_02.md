# TRAINING_HOST_REPLY_02 — v9.0 / V900-02 批次 b1 + b2 回执

> 状态：**b1 与 b2 均已闭合，并各自经主代理独立复跑复核（逐臂完全一致）**。
> 最终晋级结算见 §9，采用 README §3 的**严格口径**（配对差 95% 区间下界 > 0），
> 结论与子代理按「计数」给出的口径**不同**，差异见 §9.3。
> b2 有一处**冻结项偏离**（第 3 轮 rollout 根 16→8）已在 §9.2 登记。

## 0　回执标识

| 项 | 值 |
| --- | --- |
| 工单 | **V900-02 / b1**（学习器侧主因判定） |
| 主机 | `轩神开播了`，commit `e59a72e7`（`v400`） |
| 时间 | 2026-11-28T23:03+08:00（UTC 15:03） |
| 运行环境 | Python 3.12.10 / NumPy 2.5.4 / torch 2.14.1+cu132，`torch_threads=1` |
| 工具 | `tools/rl/v900_dagger_arena.py`（74,689 B） |
| 用例 | `tests/test_v900_dagger_arena.py`（14,681 B） |
| 证据 | `.tmp_v900_V900-02_b1/dagger_arena.json`（1,250,662 B，`run_id=f23508c91a562a70`） |
| 真实引擎 | **0 局 / 0 交互**（全离线） |

## 1　冻结项（本批未改动）

训练根 `9000–9015`；面板 `9100–9111` × `{train, holdout}`；`gate/1`；每决策 2 帧；
局时长 216 帧（决策上限 109）；初始化 `0/1/2`；DAgger 3 轮；
每次拟合 600 updates；编码器 74 维（`neighbors=12`）；学习器 hidden `[64,64]`、Adam lr 0.003、batch 128。

臂定义另冻结在 `configs/v900/v900_02_arms.json`，含 `geometry_scores_goal_free=true` 等一致性断言。

## 2　锚点复现（作废判据未触发）→ `all_matched: true`

| 锚点 | 期望（来自 V900-01） | b1 实测 |
| --- | --- | --- |
| `bc_baseline` fit top-1 | `0.8200231194496155` | **完全一致** |
| `bc_baseline` 闭环 | 0/12、0/12 | **0/12、0/12** |
| `geometry_no_goal` 闭环 | 4/12、2/12 | **4/12、2/12** |
| 多数类下限 | 0.6765 | `0.6765046296296297`，差 `4.6e-06` |

即本批的管线与 V900-01 逐位对齐，A 臂与 no_goal 几何臂都可作为参照。

## 3　逐臂结果（成功数 `train / holdout`，分母各 12）

| 臂 | @init 0 | @init 1 | @init 2 | 说明 |
| --- | --- | --- | --- | --- |
| `geometry_full`（特权） | 12 / 12 | — | — | 上限参照 |
| `geometry_no_goal`（TH08 可观测） | **4 / 2** | — | — | 最强固定基线 |
| `best_constant`（动作 5） | 0 / 0 | — | — | |
| `constant_0` | 0 / 0 | — | — | |
| `random` | 0 / 0 | — | — | |
| `bc_baseline`（A 臂） | **0 / 0** | **1 / 0** | **0 / 0** | 复现 V900-01 |
| `mlp_plus_geometry_scores` | **5 / 8** | **2 / 3** | **4 / 6** | 派生 18 维几何评分作输入 |
| `open_loop_time_only` | 0 / 0 | 0 / 0 | 0 / 0 | 只按时间，无用 |
| **`dagger_full_teacher`** | **12 / —** | **11 / —** | **4 / —** | **holdout 缺失** |
| **`dagger_no_goal_teacher`** | **9 / —** | **9 / —** | **5 / —** | **holdout 缺失** |

## 4　主代理独立复核（未照录子代理结论）

用同一命令重跑到 `dagger_arena_recheck.json`：**20 个臂逐臂完全一致**，
`anchors_all_matched=true`，`verdict` 相同。

`guard_exhausted=true` 且 `decisions_used=40000=limit`，但 `skipped=null`：
即**预算刚好用满、没有任何臂被跳过或截断**，不是失败信号。
`updates_total=14400`；墙钟 34.6 s（首跑）/ 16.1 s（复跑），差异来自机器负载，不是内容差异。

### 4.1 记账复核（主代理发现并追查，结论：数字成立，但有两处必须登记）

初查时发现一个**必须查清的矛盾**：`phases` 数组只有 24 条、合计仅 **17,372**，
而 `decisions_used=40,000`，差 **22,628** 无出处。逐项追查结果：

1. **数字成立**：`budget.by_phase` 是**完整**的，含全部 DAgger 阶段
   （`rollout:dagger_*:r1/r2` 与 `panel:dagger_*:r*`），逐项求和 = **40,000**，
   与 `decisions_used` **精确相等**。故不存在虚报或未记账的 rollout。
2. **`phases` 数组漏记 DAgger 阶段**：顶层 `phases`（24 条）只覆盖非 DAgger 部分，
   与 `by_phase` 不一致。**这是日志缺陷，不影响数字正确性**，但会误导复核者，已要求后续修。
3. **DAgger 只跑了 2 轮，不是冻结的 3 轮**：`rounds` 数组里 round 0 是基线数据（`new_decisions=0`），
   round 1 加 746、round 2 加 1,221，**round 3 为 `None`（未执行）**。
   原因是 40,000 决策预算在 r2 后耗尽。**这是对冻结项的偏离，必须登记**：
   b1 的 DAgger 结果应表述为「**2 轮聚合**」，不是「3 轮」。
4. **拟合 top-1 随聚合轮次下降**：`dagger_full_teacher@0` 的 `fit.after.top1`
   从 0.8200（r0）→ 0.6185（r1）→ 0.5218（r2），**闭环却从 0/12 升到 12/12**。
   这符合 DAgger 的预期（聚合集含大量学生偏离态，教师标签更难拟合），
   同时也再次证明**拟合 top-1 不是策略质量的代理指标**。
5. `dagger_no_goal_teacher` 的教师标签极度不均衡：动作 0 占 **1,586/1,728 = 91.8%**，
   故其拟合 top-1 0.9375 只比该子集多数类（0.918）高 **+1.9 pp**，闭环仍到 9/12。

## 5　结论（子代理判定，主代理认可）

`verdict = "distribution_shift_and_representation"`。三条证据链：

1. **分布漂移是主因**：`dagger_no_goal_teacher` 把闭环从 0/12 抬到 **9/9/5**（三个初始化），
   而其教师 `geometry_no_goal` 自己只有 **4/12**。
   学生**超过**了自己的教师，这是 DAgger 的典型结果（在自身状态分布上聚合并对教师做平均）。
   **更关键**：这只教师只使用 TH08 可观测信息（`position`/`projectiles`/`VELOCITIES`，
   结构上禁止访问 `goal/waves/frame/duration`），
   所以「TH08 可观测信息不足以闭环」这个 V900-01 的判读**被本批削弱**。
2. **表示也有贡献**：`mlp_plus_geometry_scores` 在 holdout 上到 **8/3/6**，
   显著高于 `bc_baseline`（0/1/0），甚至高于 `geometry_no_goal` 的 holdout 2/12。
3. **时间开环无用**：`open_loop_time_only` 三个初始化全 0/12，排除「只学到时序规律」。

## 6　晋级门预结算（**不完整**，因 holdout 缺失）

按 README §3 冻结口径「至少 2/3 个独立初始化在目标窗口胜过最强固定基线」，
`train` 家族基线取 `geometry_no_goal` 的 4/12：

| 臂 | 逐初始化 vs 4/12 | x/3 | 是否过门 |
| --- | --- | ---: | --- |
| `dagger_no_goal_teacher` | 9 > 4、9 > 4、5 > 4 | **3/3** | **过** |
| `dagger_full_teacher` | 12 > 4、11 > 4、4 == 4（平） | **2/3** | **过** |
| `mlp_plus_geometry_scores` | 5 > 4、2 < 4、4 == 4 | 1/3 | 未过 |
| `bc_baseline` | 0、1、0 | 0/3 | 未过 |
| `open_loop_time_only` | 0、0、0 | 0/3 | 未过 |

`holdout` 家族基线为 2/12，但 DAgger 两臂**没有 holdout 数据**，
所以按 §3「跨根方向稳定」的口径**本批无法完成晋级结算**。

## 7　主代理追加诊断：`goal` 的可推断性（V900-02 判读的关键输入）

用**同一 74 维编码器 + 同一 2×64 MLP** 做纯监督回归：在训练根上拟合 `goal[frame].x`，
在评测根上留出检验。详见 `TRAINING_HOST_REPLY_01.md` §C.8。

| 帧区间 | `goal.x` 中位误差 | R² |
| --- | ---: | ---: |
| 全部 eval/train | 2.62 px | 0.933 |
| 全部 eval/holdout | 3.29 px | 0.899 |
| `[0, 5)` | **9.11 px** | **0.240** |
| `[5, 20)` | 3.20 px | 0.917 |
| `[60, 120)` | 2.55 px | 0.949 |

含义：**帧 ≥5 之后 goal 可推断**（恒值基线 20.9 px / R²≈0），
但**开局头几帧不可推断**（`first_wave=1`，帧 0 场上没有弹体）。
因此若 b2 显示 DAgger 残余失败集中在开局，那部分属**信息性**限制，
不应记在学习器账上。

## 8　剩余缺口（b1 视角，已由 §9 大部分关闭）

1. ~~b2 待并入~~ → **§9 已并入**。
2. **b1 的 DAgger 只跑了 2 轮聚合（冻结值 3 轮）**，因 40,000 预算耗尽。
   凡引用 b1 DAgger 结果，必须标注「2 轮」。→ **b2 已跑满 3 轮，b1 数字由 b2 取代。**
3. **`phases` 数组漏记 DAgger 阶段**（`by_phase` 完整）→ **b2 已修**（63 条，和 = `decisions_used`）。
4. 晋级门结算要等 b2 → **见 §9.3（严格口径）。**
5. 开环臂 `open_loop_time_only` 全 0/12 只说明"纯时间无信号"，
   未测"时间+短期记忆"，故不能据此否定短期史的价值。
6. 三个初始化的方差仍大 → **§9.3 的 CI 结算正是为此而设。**

---

## 9　V900-02 批次 b2（补 holdout、跑满 3 轮）与最终晋级结算

### 9.1 b2 基本事实（全部经主代理复跑复核）

| 项 | 值 |
| --- | --- |
| 证据 | `.tmp_v900_V900-02_b2/dagger_arena.json`（1,925,256 B，`batch=V900-02/b2`） |
| 复跑复核 | `dagger_arena_recheck.json`：**20 个臂逐臂完全一致，差异 0 条** |
| 退出码 | `main rc=0` / `pytest rc=0`（**15 passed**）/ `compile rc=0` |
| 锚点 | `all_matched=true`（bc top-1 `0.8200231194496155`；`geometry_no_goal` 4/12+2/12；多数类 `0.6765046296296297`） |
| 编码奇偶校验 | 1,728 态 `max_abs_diff=0.0` |
| 预算 | `decisions_used=57,300 / 60,000`（95.5%），`guard_exhausted=false`，952 episodes，18,000 updates，25.1 s |
| 记账自检 | `phases` 63 条、和 = 57,300 = `decisions_used`，`phases_sum_equals_by_phase_sum=true` |
| 真实引擎 | **0 局**（`engine_episodes=0`） |

DAgger 逐格闭环成功数（12 根 / 家族）：

| 臂 | init 0 | init 1 | init 2 |
| --- | --- | --- | --- |
| `dagger_full_teacher` train / holdout | **12 / 8** | **7 / 6** | **11 / 11** |
| `dagger_no_goal_teacher` train / holdout | **7 / 8** | **6 / 1** | **7 / 3** |

参照：`bc_baseline` 0/0、1/0、0/0；`geometry_no_goal` 4/2；`geometry_full` 12/12；
`mlp_plus_geometry_scores` 5/8、2/3、4/6；`open_loop_time_only` 全 0/0。

### 9.2 b2 对冻结项的一处偏离（必须登记）

为把 `holdout` 塞进 60,000 预算，b2 用了两个非冻结默认的命令行开关：

- `--dagger-panel-scope train,train,full`：**r1/r2 的闭环面板只跑 train 家族**，仅 r3 面板为两家族；
- `--dagger-rollout-roots 16,16,8`：r1/r2 的聚合 rollout 用全部 16 个训练根，**r3 只用 8 个**。

因此 b2 的 DAgger 应表述为「**3 轮聚合，但第 3 轮的 rollout 根减半、前两轮面板仅 train**」。
这不是错，但**不是预注册的完整协议**，引用时必须带上。
另外：聚合 rollout 用的始终是**训练根**（9000–9015），评测面板始终是 9100–9111，**无泄漏**。

### 9.3 最终晋级结算：改用 README §3 的严格口径

子代理按「计数」（成功数 > 基线成功数）给结算：`dagger_full_teacher` 两家族 3/3、
`dagger_no_goal_teacher` train 3/3 但 holdout 2/3。
但 README §3 的原文条件是「**配对差区间下界需大于零**」，不是计数。
主代理因此按**根级配对差**做了 50,000 次自助重采样（`gate_paired_ci.py`），
并附精确符号检验。结果**与计数口径不同**：

| 臂 | 家族 | 均值配对差 | 95% CI | W/L/T | 符号检验 p | 严格门 |
| --- | --- | ---: | --- | --- | ---: | --- |
| `dagger_full_teacher@0` | train | +0.667 | **[+0.417, +0.917]** | 8/0/4 | 0.0078 | **通过** |
| `dagger_full_teacher@0` | holdout | +0.500 | **[+0.083, +0.833]** | 7/1/4 | 0.0703 | **通过** |
| `dagger_full_teacher@1` | train | +0.250 | [−0.083, +0.583] | 4/1/7 | 0.375 | 未通过 |
| `dagger_full_teacher@1` | holdout | +0.333 | [+0.000, +0.667] | 5/1/6 | 0.219 | 未通过（下界恰为 0） |
| `dagger_full_teacher@2` | train | +0.583 | **[+0.167, +0.917]** | 8/1/3 | 0.039 | **通过** |
| `dagger_full_teacher@2` | holdout | +0.750 | **[+0.500, +1.000]** | 9/0/3 | 0.0039 | **通过** |
| `dagger_no_goal_teacher@0` | train | +0.250 | [+0.000, +0.500] | 3/0/9 | 0.250 | 未通过（下界恰为 0） |
| `dagger_no_goal_teacher@0` | holdout | +0.500 | **[+0.083, +0.833]** | 7/1/4 | 0.070 | **通过** |
| `dagger_no_goal_teacher@1` | train | +0.167 | [−0.167, +0.500] | 3/1/8 | 0.625 | 未通过 |
| `dagger_no_goal_teacher@1` | holdout | **−0.083** | [−0.250, +0.000] | 0/1/11 | 1.000 | 未通过（**方向为负**） |
| `dagger_no_goal_teacher@2` | train | +0.250 | [−0.083, +0.583] | 4/1/7 | 0.375 | 未通过 |
| `dagger_no_goal_teacher@2` | holdout | +0.083 | [−0.250, +0.417] | 3/2/7 | 1.000 | 未通过 |
| `mlp_plus_geometry_scores@0` | train | +0.083 | [−0.167, +0.333] | 2/1/9 | 1.000 | 未通过 |
| `mlp_plus_geometry_scores@0` | holdout | +0.500 | **[+0.083, +0.833]** | 7/1/4 | 0.070 | **通过** |
| `mlp_plus_geometry_scores@1/@2` | 两家族 | ≤ +0.333 | 均含 0 | — | — | 未通过 |
| `open_loop_time_only@*` / `random` / `constant_*` / `bc_baseline@*` | 两家族 | ≤ 0 | 含 0 或全负 | — | — | 未通过 |

**严格口径下的结论**：

1. **`dagger_full_teacher` 有 2/3 个独立初始化（@0、@2）在两个家族的 CI 下界都 > 0**
   → **满足** README §3「至少 2/3 个独立初始化……配对差区间下界需大于零」。
   对最弱固定对照 `best_constant` 更强：@0 train +1.000（W12/L0）、holdout +0.667（W8/L0）。
2. **`dagger_no_goal_teacher` 严格门未过**：train 三个初始化的下界都不 > 0（0.000、−0.167、−0.083），
   holdout 只有 @0 通过且 @1 方向为负。
   **这与子代理按计数的「train 3/3 过门」结论相反**——计数达标而区间不达标，
   因为改善集中在少数根上（如 W3/L0/T9）。
3. `mlp_plus_geometry_scores` 只有 holdout@0 一格通过，整体未过门。

### 9.4 三条可结转的结论

1. **分布漂移是真实且最大的单项贡献**：同一教师下，DAgger 把 0/12 抬到 12/12（full）与 6–7/12（no_goal）。
   且聚合后**拟合 top-1 单调下降**（0.8200→0.4865），闭环却上升——拟合指标不是策略质量的代理。
2. **「18 维几何评分」臂的性质需要更正（主代理修正自己的先前表述）**：
   该臂零 DAgger 就有 holdout@0 = 8/12（严格门通过一格），一度可读作「表示是独立贡献」。
   但 b2 实测该 18 维评分向量的 argmax 与 no_goal 教师动作在 1,728 个训练态上**一致率 100%**。
   而 no_goal 教师的定义就是「对逐动作 clearance 评分取 argmax」，
   所以**这不是经验发现，而是构造上的恒等**：把评分向量喂进网络，等于**把教师的答案直接交到输入里**。
   因此该臂应正名为 **「规划器蒸馏臂」**，不能用来主张「同一信息换表示就能学会」。
   它仍有工程价值：评分的计算只依赖可观测几何（`geometry_scores_goal_free=true`），
   **在 TH08 侧同样可在线计算**，所以这条路线是可迁移的——
   但它证明的是「拿到解析评分后网络能学会」，不是「表示能力是瓶颈」。
3. **把 §3 严格门卡住的其实是「教师质量」而不是「学生传感器」**：
   只有拿到 arena 计划 `goal` 的 full 教师，其标签才能让 2/3 初始化过门；
   只用 TH08 可观测信息的 no_goal 教师（自身 4/12）的标签达不到。
   这与 §7 的诊断一致（goal 可从观测推断，但推断精度不足以支撑 `goal` 级教师）。
   **因此下一步最该做的不是换网络，而是换标签来源** → 指向 **V900-03 的后果训练**
   （用真实结局替代弱间隙教师的动作标签），或先做一次**带 `goal` 派生特征的 DAgger**。

### 9.5 仍未闭合

1. **12 根面板下 CI 偏宽**：@1 的 holdout 下界恰为 0.000、no_goal@0 train 下界恰为 0.000，
   都处在临界。扩根（例如 32 根配对筛选）后才能定论，不能靠重复重采样改善。
2. **b2 的 r3 rollout 只用了 8 个训练根**（§9.2），可能低估 DAgger 的最终收益。
3. **`goal` 派生特征 + DAgger 的组合尚未测**（这是当前证据指向的首选下一步）。
4. 所有结论**仅限原创场 `gate/1`**，未触及真实 TH08（受 §2A.3/§2A.4 的资产缺口阻塞）。
