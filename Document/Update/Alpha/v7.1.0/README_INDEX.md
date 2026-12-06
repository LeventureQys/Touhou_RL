# 索引 — v7.1.0 在新窗口上做无标签在线自适应（ADAPT-001，接手从这里开始）

> v7.1.0 **只做一件事**：在 v4.5.0 的三个冻结 `S` checkpoint 上，对每个 (种子,窗口) 格**插一段 200 条 episode 的无标签在线自适应**（奖励 = 存活决策数），然后**在同一格上重测**。
> 每 (种子,窗口)：**100 条零样本 → 200 条自适应 → 100 条自适应后**（索引 `[0,100)` / `[100,300)` / `[300,400)`，RNG 流 `w*1e6+s*1e3+{701,702,703}`）；3 种子 × 4 dev 窗口 = **12 格 / 4,800 episode**；评测预算是 **300 决策 = 600 帧**，起点 frame 8,663。
> **结论：零样本 133/1,200 = 11.08%（均值 105.08）→ 自适应后 12/1,200 = 1.00%（均值 79.13）⇒ −121 条 / −10.08 pp；12/12 格方向为负、0 格为正。按预注册 §2.1 的阈值表（自适应后 < 零样本 − 3 pp），描述统计落在 `S-degrade`（灾难性遗忘），与 v4.7.0 的 BC 初始化（0.0278%）同型。本轮不做 P1/P2/P3 检验。**
> **两条不可省的边界**：**11.08% 不是 13.4444% 的复现**（100 条/格 vs 300 条/格、独立 RNG 流）；**「自适应后」不是零样本泛化**（自适应后的 4 个窗口正是自适应用的窗口）。

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 六节：§0 一句话（含十件事）→ §1 改了什么 → §2 判据表（P1/P2/P3 + 12 格 + 三段并排 + 判定边界）→ §3 有效性诊断 → §4 并排 → §5 能/不能声称 → §6 合规、开放项与八条冲突 |
| **要核某个数字** | [`evidence/ADAPT/diagnostics.json`](evidence/ADAPT/diagnostics.json) | 126,789 字节，sha256 `ad28d276…`；`pooled` / `weak_windows` / `strong_windows` / `per_cell`（12 格）/ `adapt_curves` / `raw_counts_side_by_side` / `integrity`；`deviations = []`、**无检验** |
| **要复跑实验** | [`evidence/ADAPT/RUN.md`](evidence/ADAPT/RUN.md) + [`commands.tsv`](evidence/ADAPT/commands.tsv) + [`scripts/exec.sh`](evidence/ADAPT/scripts/exec.sh) | RUN.md 26,024 字节（sha256 `0787d74c…`）：13 个编号步骤 + 每进程 stdout 在 `logs/*.out`；`commands.tsv` 11,192 B（**32 行 = 表头 + 31 条 argv**，含 exit / wall_s / started / finished）；`exec.sh` 12 个目标（`preflight`…`publish`） |
| **要知道判据怎么定的** | [`PREREGISTRATION_ADAPT_001.md`](PREREGISTRATION_ADAPT_001.md) | 78 行，4,374 字节（FROZEN 2026-11-22，sha256 `ba536306…`）；P1（符号检验 + 精确置换）/ P2（Fisher vs 13.4444%）/ P3（弱窗口 Fisher）；`S-fork` / **`S-degrade`** / `S-null` / `S-ok` / `S-mixed` |
| **要看两个对照（协议是否背锅）** | [`evidence/ADAPT/control_checks.json`](evidence/ADAPT/control_checks.json) + [`repro_zero_seed{0,1,2}.jsonl`](evidence/ADAPT/repro_zero_seed0.jsonl) + [`control_postfrozen_seed{0,1,2}.jsonl`](evidence/ADAPT/control_postfrozen_seed0.jsonl) | 同参重跑零样本 **1,200/1,200 逐字段一致**（`episodes_differing = 0`）；冻结 ckpt ＋ 同一后段协议 **162/1,200 = 13.50%**（18.25% / 11.75% / 10.50%） |
| **要查自适应曲线与机制** | [`diagnostics.json`](evidence/ADAPT/diagnostics.json) → `adapt_curves` | `pooled_by_block` 4 块 × 600 条：存活 **106.91 / 72.23 / 80.44 / 76.44**、熵 **2.06 / 1.67 / 1.30 / 1.10** nats、块成功率 8.33% / 2.83% / 2.33% / 1.00%；`per_cell` 12 格逐块曲线 |
| **要查冻结对象** | [`evidence/ADAPT/ckpt_assertions.json`](evidence/ADAPT/ckpt_assertions.json) + [`ckpt_manifest.json`](evidence/ADAPT/ckpt_manifest.json) | 3 个初始 `round2.pt`（各 34,387 B）**3/3 相符**（start + final）、4 个受保护源文件 start = final、引擎 `691bfd77…` 不变；12 个自适应 ckpt（各 **34,357 B**、合计 **412,284 B**）sha256 全表 |
| **要查保真门（`S-fork`）** | [`evidence/ADAPT/fidelity_d3.json`](evidence/ADAPT/fidelity_d3.json) | 26,509 字节：5/5 断言（`role=shadow` / `threads=1` / 前缀 **2,165** 0 mismatch / 18 个常数 **18/18** / `PARK frame=8663`）；另有 61 次前缀走查 0 mismatch |
| **要查更新算子是否等价** | [`evidence/ADAPT/selftest_update.json`](evidence/ADAPT/selftest_update.json) | 1,447 字节：与 `v432 --learner repair` 的 `make_arm(...)["learn"]` 逐参数比较，`max_abs_diff = 0.0`、**bitwise 相同** |
| **要查评测原始行** | [`eval_zero_seed{0,1,2}.jsonl`](evidence/ADAPT/eval_zero_seed0.jsonl) / [`adapt_seed{0,1,2}.jsonl`](evidence/ADAPT/adapt_seed0.jsonl) / [`eval_post_seed{0,1,2}.jsonl`](evidence/ADAPT/eval_post_seed0.jsonl) + 9 份 `*.summary.json` | 9 个文件：零样本 3×400、自适应 3×800（每 seed 16 个 50 条块）、自适应后 3×400 = **4,800 episode**；`invalid = 0`；记录里带 `ckpt_sha256` / `rng_stream` / `stage` / `episode_block` |
| **要查音频/进程合规** | [`evidence/ADAPT/audio_audit.json`](evidence/ADAPT/audio_audit.json) + [`process_residue.json`](evidence/ADAPT/process_residue.json) | 6,663 字节：`scope = .tmp_v710_adapt/work/data`，**61 个 cfg / 61 decoded / 61 muted / 0 audible**、`all_muted = true`；`matching = 0`、`all_pass = true`（未用 `pkill -f`） |
| **要查发布清单** | [`evidence/ADAPT/manifest.json`](evidence/ADAPT/manifest.json) | 8,477 字节：`file_count = 62`、`total_bytes = 7,078,229`、`excludes = "manifest.json"`（该目录实测 63 个文件）；**没有** `no_statistics` 字段 |
| **要知道这份索引之外还有什么** | [v7.0.0](../v7.0.0/SUMMARY_FOR_DECISION.md) · [v6.0.0](../v6.0.0/SUMMARY_FOR_DECISION.md) · [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) · [v4.7.0](../v4.7.0/SUMMARY_FOR_DECISION.md) | 直接前驱（控制频率 ⇒ 2 帧最优、维度关闭）/ 观测轴 `S-fail` / 本轮三个冻结 ckpt 与 `13.4444%` 的来源 / **同为 `S-degrade`** 的另一轮（BC 初始化 ⇒ 0.0278%） |

> **独立分析产物不存在（写作时刻实测）**：`evidence/ADAPT/` 实测 **63 个文件**（含 `manifest.json` 自身；`logs/` 24 个、`scripts/` 4 个已计入），**无** `analysis.json`、**无** `ANALYSIS.md`；`diagnostics.json::analysis_scope` 与 `RUN.md` §8／§12 都写明「**DESCRIPTIVE ONLY、无 p 值、无检验统计量、不做 P1/P2/P3**」。**本索引与 SUMMARY 里没有一个 p 值。**

## 2. 三十秒版本

- **只加了一段自适应**：每格 **100 零样本 → 200 自适应 → 100 自适应后**；自适应信号**只有存活时长**（每决策 +1，γ=0.99，逐 episode 标准化；Adam 3e-3、熵 β=0.01、clip 1.0），每条 episode 后更新 1 次、共 **2,400 次**。观测 / 模型 / 18 候选 / 死亡规则 / 起点 8,663 / 评测预算 **一行未动**。
- **三段互斥有四重保证**：索引区间 `[0,100)` / `[100,300)` / `[300,400)` 两两无交集（`episode_indices_all_disjoint = true`）；**36 条 RNG 流两两不同**且与 v4.5.0 的 `s*1000+7`（≤ 2007）数值上不可能相同（最小 11,000,701）；三段是三次独立进程；ckpt 链 `adapt_in == zero_ckpt` / `post_ckpt == adapt_out`（12/12）。
- **结果**：零样本 **133/1,200 = 11.08%**（均值 105.08 / 中位 54.0）→ 自适应 **87/2,400 = 3.62%** → 自适应后 **12/1,200 = 1.00%**（均值 79.13 / 中位 44.0）⇒ **−121 条 / −10.08 pp**。
- **12/12 格方向为负、0 格为正**：逐格 Δ = `−3/−26/−36/−3`、`−3/−8/−12/−2`、`−2/−4/−19/−3`。**11 格归零**，唯一的 s1_w17 从 24 掉到 12（腰斩）。
- **分组**：弱窗口 w11+w18 **2.67% → 0.00%**（16/600 → 0/600）；强窗口 w12+w17 **19.50% → 2.00%**（117/600 → 12/600）。
- **机制（伴随证据，非因果）**：自适应段存活 **106.91 → 72.23 → 80.44 → 76.44**，熵 **2.06 → 1.10 nats**（均匀 `ln 18 = 2.890`；单块最低 0.08、单条最低 0.0439）⇒ 策略在自我收紧到近似确定；`max|Δw| = 0.119 – 0.194`、无 NaN/Inf、`max|grad| = 1.849`（clip 1.0）⇒ **不是数值爆炸**。
- **两个对照把归因钉死**：①同参重跑零样本 **1,200/1,200 逐字段一致**（评测确定性）；②冻结 ckpt ＋ **同一后段协议** **162/1,200 = 13.50%**（甚至高于零样本）⇒ 协议 / shape / 段位 / 流都不是原因。
- **判定**：**1.00% < 11.08% − 3 pp = 8.08% ⇒ 描述统计落在 `S-degrade`**（阈值规则，无需检验）；与 v4.7.0 的 BC 初始化（1/3,600 = 0.0278%）**同型**（判据形式不同：绝对 vs 相对）。
- **本轮不做检验**：符号检验 / 精确置换 / Fisher 全部未跑 ⇒ **不能写 p 值、区间、「显著」**；能写的只有「点估计方向为负」与「阈值规则命中」。
- **最容易读反的一处**：弱窗口自适应后**均值从 56.79 升到 85.76**，成功率却 **归零**；s0_w18 自适应后均值 **203.27 / 中位 224**、但 `max = 232 < 300`（100 条一条都没走完）⇒ **均值与率必须成对报**。
- **不能做**：不能把 11.08% 当 13.4444% 的复现；不能把「自适应后」当零样本泛化；不能把 4,800 条当独立样本（12 格）；不能外推 300 决策 / 600 帧与 200 条自适应预算；不能声称像素臂。

## 3. 证据一览（`evidence/ADAPT/`，63 个文件＝清单 62 ＋ `manifest.json`）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）[`PREREGISTRATION_ADAPT_001.md`](PREREGISTRATION_ADAPT_001.md) | P1（配对池化差 > 0，12 单位符号检验 + 精确置换）/ P2（自适应后 > 13.4444%，单侧 Fisher）/ P3（弱窗口增益，Fisher）；`S-fork` / `S-degrade` / `S-null` / `S-ok` / `S-mixed` |
| 零样本 | `eval_zero_seed{0,1,2}.jsonl`（各 400 行）+ 3 份 `*.summary.json` | P1/P2/P3 的**前**半数据源；流 `+701`、索引 `[0,100)` |
| 自适应 | `adapt_seed{0,1,2}.jsonl`（各 816 行 = 800 episode + 16 个块记录）+ 3 份 `*.summary.json` | 2,400 次更新的轨迹：逐条 `entropy` / `loss` / `policy_loss` / `g_mean` / `g_std` / `grad_norm` / `ckpt_in_sha256`；16 个 50 条块汇总 |
| 自适应后 | `eval_post_seed{0,1,2}.jsonl`（各 400 行）+ 3 份 `*.summary.json` | P1/P2/P3 的**后**半数据源；流 `+703`、索引 `[300,400)`、策略 = `ckpt/seed{k}/w{window}.pt` |
| 对照 | `control_checks.json`、`repro_zero_seed{0,1,2}.jsonl`、`control_postfrozen_seed{0,1,2}.jsonl` | ①同参重跑零样本（确定性）；②冻结 ckpt ＋ 后段协议（排除协议）。**都不计入任何池化数字** |
| 诊断 | [`diagnostics.json`](evidence/ADAPT/diagnostics.json) | 池化 / 弱强窗口 / 12 格 / 自适应曲线 / 原始计数并排 / `integrity`（`files` 的 sha256 与行数）；**无检验** |
| 门 1：保真 | [`fidelity_d3.json`](evidence/ADAPT/fidelity_d3.json) | 5/5 断言、前缀 2,165、末帧 8,663、18 个常数候选、PARK |
| 门 2：冻结 | [`ckpt_assertions.json`](evidence/ADAPT/ckpt_assertions.json) | 3 个初始 ckpt 3/3 相符（start + final）、4 个受保护源文件 start = final、引擎哈希前后一致 |
| 门 3：算子等价 | [`selftest_update.json`](evidence/ADAPT/selftest_update.json) | `max_abs_diff = 0.0`、逐参数 bitwise 相同（与 `v432 --learner repair`） |
| 执行 | [`RUN.md`](evidence/ADAPT/RUN.md)、[`commands.tsv`](evidence/ADAPT/commands.tsv)、`logs/*.out`、`scripts/{exec.sh,fact_check.py,make_tables.py,verify_publish.py}` | 13 个编号步骤 / 31 条 argv / 31 条 exit = 0；每个进程的完整 stdout；§11 六条偏差（含 **runner 轮内被改两次**、**publish 一度覆盖零样本文件**） |
| 音频/进程合规 | [`audio_audit.json`](evidence/ADAPT/audio_audit.json)、[`process_residue.json`](evidence/ADAPT/process_residue.json) | 61 个 `th08.cfg` 全 muted、**audible 0**、`shared_audit_untouched`；本轮引擎进程 **0** |
| 发布 | [`manifest.json`](evidence/ADAPT/manifest.json)、[`ckpt_manifest.json`](evidence/ADAPT/ckpt_manifest.json) | `file_count = 62` / `total_bytes = 7,078,229`（实测逐条相符）；12 个 ckpt 的 sha256 + `total_bytes = 412,284` |

## 4. 判据与停止条件（预注册 §2 / §2.1）

| 条目 | 条件 | 本轮结果 |
| --- | --- | --- |
| **P1（主）** | 自适应后 vs 零样本的配对池化差 **> 0**；按 12 个单位的符号检验 + 精确置换 | **点估计 −10.08 pp、12/12 格为负** ⇒ 方向不成立；**符号检验与精确置换未做** |
| **P2** | 自适应后 **> 13.4444%**；单侧 Fisher | **1.00% vs 13.4444%（−12.44 pp）** ⇒ 点估计远低；**Fisher 未做** |
| **P3** | 弱窗口（w11/w18）自适应后 **>** 各自零样本；Fisher | **2.67% → 0.00%** ⇒ 方向为负；**Fisher 未做** |
| `S-fork` | 保真门失败 | **未触发**（5/5、`deviations = []`） |
| **`S-degrade`** | 自适应后池化成功率 **< 零样本 − 3 pp** | **命中**：1.00% < 11.08% − 3 pp = **8.08%**（差 **−10.08 pp**）⇒ 判「在线自适应有害（灾难性遗忘）」 |
| `S-null` | `\|差\| < 2 pp` **且** 符号检验 p > 0.2 | **不满足**（差 −10.08 pp；且未做检验） |
| `S-ok` | P1 **与** P2 都成立 | **未命中**（P1 点估计为负、P2 远低于参照；两条都未检验） |
| `S-mixed` | 只有 P1 成立 | **未命中**（P1 点估计为负） |
| **实际结果** | **`S-degrade` 命中 ⇒ 按预注册处方：下一轮改「只微调最后一层」或「加 KL 约束到初始策略」** | 两条处方**本轮一条都没试** |

> **这是本轮唯一能如实命中的分支，而它成立的依据是阈值比对（1.00% vs 8.08%），不是任何检验。** 这一区分决定了 §5 的措辞：可以写「落在 `S-degrade`」，**不能**写「P1/P2/P3 检验后不成立」，也不能写「显著下降」。

## 5. 开放项（接手必须先决定的六件事）

1. **补检验（成本低、数据已全）** —— P1 的 12 单位符号检验 + 精确置换、P2/P3 的 Fisher，原始行都在 `eval_{zero,post}_seed*.jsonl`。**但先要声明 12 单位的 p 分辨率上限（最小可达 ≈ 0.00049）**，并说明 P1 的配对结构是「同种子同窗口」。
2. **`S-degrade` 的两条处方都还没试** —— 「只微调最后一层」改动最小、可以逐格复用本轮的 12 格与 36 条流；这是最省的下一个实验。
3. **自适应预算只有一个点（200 条/格）** —— 没有 50 / 100 / 500 条臂 ⇒ 无法区分「200 条太多」与「任何在线更新都会毁掉这个策略」。若要做必须新预注册。
4. **段位效应 2.42 pp 要单列** —— 冻结 ckpt 在 `[300,400)` + `+703` 上 **13.50%**，在 `[0,100)` + `+701` 上 **11.08%**。这个偏移**不是**自适应造成的（对照 2 是冻结权重），但会污染任何「后段 vs 前段」的朴素比较 ⇒ 未来要么在同一段位重测零样本，要么显式报告这个偏移。
5. **runner 的 start 版没有归档** —— `phases.start.runner.sha256 = 406f816f…`（产生 zero/adapt/post 的那一版）、`phases.final.runner.sha256 = 280943e0…`（现盘 = 78,146 B / 1,588 行）。`RUN.md` §11 第 1 条说两次改动只在离线/对照/簿记侧，并用对照 1 的 1,200/1,200 复现作证；但**要严丝合缝重放，得把 start 版也归档**。
6. **「能活很久但走不完」没有单独终点** —— s0_w18 自适应后均值 203.27 / 中位 224 / `max = 232 < 300`、0/100；率上看是 0、均值上看是提升。若要分辨「存活能力」与「完成能力」，需要新增终点（例如中位存活决策、≥200 决策比例）。

## 6. 与相邻版本的关系

| 版本 | 与 v7.1.0 的关系 |
| --- | --- |
| [v7.0.0](../v7.0.0/SUMMARY_FOR_DECISION.md) | **直接前驱（为什么换到这里）**：控制频率 1/2/4 帧在统一 600 帧预算下，2 帧（现协议）在均值与尾部都最优 ⇒ 预注册缺「基线自身最优」分支、按意图判**该维度关闭**，并留下处方「转**动作集**」。但动作集 `N_MOVE_FOCUS = 18` 是冻结协议常量（`contracts.py:115`，且 `:157` 有断言）⇒ 改动作集等于改协议/ABI ⇒ 本轮的预注册 §0 把「最后没试过的维度」定在**在线自适应**。**不要混谈**：v7.0.0 是零训练、零新 ckpt；本轮产出 12 个 ckpt。 |
| [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) | **本轮三个初始 ckpt 与 `13.4444%` 的来源**。但**本轮的零样本 11.08% 不是它的复现**：100 条/格 vs 300 条/格、流 `w*1e6+s*1e3+701` vs `s*1000+7`。 |
| [v4.7.0](../v4.7.0/SUMMARY_FOR_DECISION.md) | **同为 `S-degrade` 的另一轮**：v4.5.0 ckpt ＋ BC 初始化 ＋ 4,000 步 RL ⇒ 零步 436/3,600 = 12.1111% → 4,000 步 **1/3,600 = 0.0278%**（436×）；它的阈值是**绝对**的（< 4.4722%），本轮是**相对**的（< 零样本 − 3 pp）⇒ 只能说「同型」，不能说「同一判据」。 |
| [v6.0.0](../v6.0.0/SUMMARY_FOR_DECISION.md) | 观测轴 `S-fail`（K=12 vs K=48，P1/P2 不成立、P3 成立）；与本轮无共享条件，只在「预注册分支是否覆盖实际结果」这一方法论层面可比。 |
| [v5.7.0](../v5.7.0/SUMMARY_FOR_DECISION.md) | **不要混谈**：它用 **1,200 帧预算**（= 600 决策），本轮 **600 帧**（300 决策）；本轮结果**不能**外推到 600/900 决策（预注册 §5 明令）。 |

## 7. 路径与复现约定

| 项 | 值 |
| --- | --- |
| 执行环境 | WSL，仓库 `/mnt/d/WorkShop/Touhou_RL`（Windows 侧 `D:\WorkShop\Touhou_RL`），`/root/v400-venv/bin/python`；`git_head` = `7ec767473a72651959e756dfe00c36ac61938be4`（`ckpt_assertions.phases.start`） |
| 引擎 | `/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern`，sha256 `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`（start/final 相同） |
| 初始策略 | `.tmp_v450_cf/ckpt/seed{0,1,2}/round2.pt`（各 **34,387 B**；sha256 `4abee069…` / `a93746bb…` / `c69960fc…`）—— **冻结**，`assert-ckpt` 前后两次 3/3 相符 |
| 本轮产物 | `.tmp_v710_adapt/ckpt/seed{0,1,2}/w{11,12,17,18}.pt`（**12 个，各 34,357 B，合计 412,284 B**），sha256 全表在 `evidence/ADAPT/ckpt_manifest.json`；**已在 `ASSET_SYNC.md` §17 与 `ASSET_SYNC.sha256` 成对登记**（该目录被 `.gitignore` 的 `.tmp_*/` 忽略，**不可由 Git 重建**） |
| runner | `tools/rl/v710_adapt.py`（新增，**1,588 行 / 78,146 B**，现盘 sha256 `280943e0…`）；`v432_fork_arm.py` / `v450_cf_label.py` / `v431_arm_a.py` / `touhou_rl/v420/contracts.py` **只 import、未改动**（start = final） |
| 工作目录 | `.tmp_v710_adapt/`（`work/data/` 61 个私有 `th08.cfg`、`zero/`、`adapt/`、`post/`、`repro/`、`control/`、`ckpt/`、`logs/`、`py/`）；按 AGENTS.md §8.1 留在本机、不入 Git |
| 复跑入口 | `bash Document/Update/Alpha/v7.1.0/evidence/ADAPT/scripts/exec.sh {preflight\|fidelity\|zero\|adapt\|post\|audit\|diagnostics\|final}`，对照另跑 `{repro\|control\|control-report}`，最后 `publish`（`RUN.md` §13）；前置 `export PYTHONPATH=$PWD SDL_AUDIODRIVER=dummy`、`unset DISPLAY WAYLAND_DISPLAY` |
| 只读约束 | 本轮只写 `tools/rl/v710_adapt.py`、`Document/Update/Alpha/v7.1.0/**`、`.tmp_v710_adapt/**`；未触 `touhou_rl/**`、`third_party/**`、既有版本目录、预注册；**无 `git add`/`commit`**、**无 `pkill -f`**、未删除/移动/覆盖任何资产 |
| 音频（AGENTS.md §9） | 每次启动前由 `v432_fork_arm.build_private_data_dir` 用 `v400_make_cfg.py --out` 重新生成静音 `th08.cfg` 并 `--inspect`，四字段不全 0 就**拒绝启动**（61 次全通过）+ `SDL_AUDIODRIVER=dummy` + `DISPLAY`/`WAYLAND_DISPLAY` 未设置；审计 **61/61 muted、0 audible**；本轮引擎进程 **0** |
| 不要做的事 | 不要写「P1/P2/P3 不成立」（本轮**未检验**）；不要写任何 p 值 / 区间 /「显著」；不要把 11.08% 当 13.4444% 的复现；不要把「自适应后」当零样本泛化；不要把 4,800 条当独立样本（12 格）；不要只报均值（弱窗口均值上升而率归零）；不要外推 300 决策 / 600 帧与 200 条自适应预算；不要把 13.50% 说成「复现了 13.4444%」 |
