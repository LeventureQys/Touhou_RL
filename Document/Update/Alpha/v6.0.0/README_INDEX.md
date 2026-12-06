# 索引 — v6.0.0 完整 DAgger 管线上的观测 K=12 vs K=48（OBS-PIPE-001，接手从这里开始）

> v6.0.0 **只做一件事**：把 v5.8.0 的观测对照（K=12 → 48）**放回 v4.5.0 的完整数据管线**里重做。
> 数据**按 v4.5.0 协议重采集**：3 轮 DAgger（R0 均匀随机 → R1/R2 用上一轮 K=12 greedy 策略）、**5,166 状态**（1,202 / 2,077 / 1,887）、锚点 frame 8,663、H=120、18 候选、**92,988 条标签**；
> 每行**存最多 64 个原始活子弹**（按距离升序），K=12 与 K=48 两套特征**离线从同一批行重算** ⇒ 「数据」被完全控制，两臂的唯一差别只可能是**观测**。
> **结论：P3（管线保真）精确成立 —— K=12 对照 484/3,600 = 13.4444%、均值 108.2825、逐种子 118.8192/96.9292/109.0992，且 eval 行 3,600/3,600 逐字段相同、标签 5,166/5,166 相同、9/9 checkpoint 与 v4.5.0 逐位相同；P1 不成立 —— K=48 只有 426/3,600 = 11.8333%（−1.6111 pp、0.8802×、少 58 条，预注册方向单侧 Fisher p = 0.9818），但均值 114.3894 / 中位 69 反而更高；P2 不成立 —— greedy 两臂都是 900/3,600（各 3/12 格，格子不同，格级 Fisher 双侧 p = 1.0000）。判定 = `S-fail`：观测维度关闭。**

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 六节：§0 一句话（含九件事）→ §1 改了什么 → §2 判据表（P1/P2/P3 + 描述性 + return 区间分解 + 可加式）→ §3 有效性诊断（ICC/deff/n_eff + 三层读数）→ §4 并排 → §5 能/不能声称 → §6 合规、开放项与九条冲突 |
| **要核某个数字（人读）** | [`evidence/OBSP/ANALYSIS.md`](evidence/OBSP/ANALYSIS.md) | **30,602 字节 / 286 行**（sha256 `aff3f0ae…`）：12 节，逐行重算 4 条臂各 3,600 条 + 与 v4.5.0 的 4 层复现比对 + ICC/deff/n_eff + 12 格 vs 4 格精确置换 |
| **要机器可读的判定** | [`evidence/OBSP/analysis.json`](evidence/OBSP/analysis.json) | **78,700 字节**，schema `v600-obsp-analysis/1`（sha256 `3531f4a2…`）：`P1` / `P2` / `P3` / `ckpt_bit_equivalence` / `claims`（C1–C10 / N1–N10）/ `effect_sizes` / `validity_discount` / `run_md_checks` / `stop_conditions` / `integrity` / `window_seed_breakdown` |
| **要复跑实验** | [`evidence/OBSP/RUN.md`](evidence/OBSP/RUN.md) | 37,442 字节（sha256 `c57bc1c3…`）；24 步 + 退出码 + 墙钟 + argv + §8 十条偏差 + §9 七条异常 |
| **要知道判据怎么定的** | [`PREREGISTRATION_OBS_PIPE_001.md`](PREREGISTRATION_OBS_PIPE_001.md) | 98 行，5,484 字节（FROZEN 2026-11-22，sha256 `47360e7d…`）；**文首有 00:5x 勘误**，改的是引言里的 v5.8.0 引数，**判据一字未改** |
| **要查采集与标签** | [`evidence/OBSP/labels_pipe.jsonl`](evidence/OBSP/labels_pipe.jsonl) + [`labels_stats.json`](evidence/OBSP/labels_stats.json) + [`merge.json`](evidence/OBSP/merge.json) + `collect_seed{0,1,2}_round{0,1,2}.json` | 41,374,900 B（**5,166 行**，每行含 ≤64 原始子弹、`features_sha256_k12_ref`/`_k12`/`_k48`）/ 16,382 B / 6,488 B / 9 个逐轮报告 |
| **要查等价自证** | [`evidence/OBSP/labeller_selfcheck.json`](evidence/OBSP/labeller_selfcheck.json) + [`selfcheck_equiv_rows.jsonl`](evidence/OBSP/selfcheck_equiv_rows.jsonl) | 17,676 B（18/18 @H=600 + 240 行 K=12 等价）/ 1,569,419 B（240 行，含三个哈希） |
| **要查保真门（`S-fork`）** | [`evidence/OBSP/fidelity_d3.json`](evidence/OBSP/fidelity_d3.json) + [`preflight.json`](evidence/OBSP/preflight.json) | 26,490 B（5/5 断言；前缀 **2,165** checkpoint、0 不匹配、末帧 8,663）/ 4,103 B（pin、维度 106/322） |
| **要查训练** | [`evidence/OBSP/train_k12.json`](evidence/OBSP/train_k12.json) + [`train_k48.json`](evidence/OBSP/train_k48.json) + `train_k{12,48}_seed{0,1,2}_round{0,1,2}.json` + [`train_summary.json`](evidence/OBSP/train_summary.json) | 18 次训练（3 种子 × 3 轮 × 2 个 K）；每份含 loss / acc / ckpt sha256 / `feature_sha256_reproduced` |
| **要查评测原始行** | [`eval_k12_stochastic.jsonl`](evidence/OBSP/eval_k12_stochastic.jsonl) / [`eval_k48_stochastic.jsonl`](evidence/OBSP/eval_k48_stochastic.jsonl) / [`eval_k12_greedy.jsonl`](evidence/OBSP/eval_k12_greedy.jsonl) / [`eval_k48_greedy.jsonl`](evidence/OBSP/eval_k48_greedy.jsonl)（各 3,600 行）+ [`eval_merge.json`](evidence/OBSP/eval_merge.json) | 共 **14,400 行**、`invalid = 0`；`eval_merge.json` 登记 4 个 combo（但 `required_combos` 仍只有 3 个，见 §5 第 5 条） |
| **要查 checkpoint 与 v4.5.0 的关系** | [`evidence/OBSP/analysis.json`](evidence/OBSP/analysis.json) → `ckpt_bit_equivalence` / `P3.level_4_checkpoints` | **9/9 bit-identical**（K=12 臂，各 34,387 B）；K=48 九个全不同（0/9，输入宽度不同，各 89,683 B） |
| **要查有效性折扣** | [`evidence/OBSP/analysis.json`](evidence/OBSP/analysis.json) → `validity_discount` | ICC **0.1530 / 0.1026**、deff **46.75 / 31.68**、n_eff **77.0 / 113.6**；差值 deff **14.22**、n_eff **253.1**、区间放大 **3.77×**；12 格 p_less **0.3159**、4 窗口最小可达 **0.0625** |
| **要查音频/进程合规** | [`evidence/OBSP/audio_audit.json`](evidence/OBSP/audio_audit.json) | 2,906 B：**85 个私有 `th08.cfg` / 85 解码 / 85 muted / 0 audible**；本轮自有引擎进程 **0** |
| **要查发布清单** | [`evidence/OBSP/manifest.json`](evidence/OBSP/manifest.json) | 22,483 B：**57** 文件登记、`missing = []`、**18** 个 ckpt 的 sha256、`pins_at_publish.all_match = false`（原因见 SUMMARY §6.3 第 5 条） |
| **要知道这份索引之外还有什么** | [v5.8.0](../v5.8.0/README_INDEX.md) · [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) · [v7.0.0](../v7.0.0/SUMMARY_FOR_DECISION.md) · [v7.1.0](../v7.1.0/PREREGISTRATION_ADAPT_001.md) | 前驱（观测轴、2,400 随机状态）/ 本轮 `S`、`13.4444%`、`3/12`、5,166 状态的来源 / 后继（控制频率 1/2/4 帧）/ 后继的预注册（跨窗口自适应，写作时刻**只有预注册**） |

> **分析轮已完成（2026-11-22 01:24:39）**：`analysis.json` / `ANALYSIS.md` 由 `.tmp_analysis_60/run_analysis.py` 离线生成（**0 次引擎**、只读输入、未改任何既有证据）；除 `created_utc` 外逐字节确定（自助法 seed **20261122** × 20,000，复跑 `python .tmp_analysis_60/run_analysis.py`）。`evidence/OBSP/` 现测 **60 个文件** = manifest 的 57 + `manifest.json` 自身 + 分析轮的 2 份。

## 2. 三十秒版本

- **只改观测**：最近 12 个子弹 → 48 个（72 → 288 个子弹特征，**106 → 322** 维）；数据管线、标签、模型结构、训练超参、评测协议、种子数**全部冻结**。
- **数据是 v4.5.0 的复刻，不是新数据**：**5,166 状态**（R0 1,202 / R1 2,077 / R2 1,887）、**92,988 标签**、`safe` 率 **0.545802**、H=120；R0 均匀随机、R1/R2 用上一轮 **K=12** greedy 策略；逐轮状态数、`safe` 率、逐窗计数**逐行等于** v4.5.0 `CF/RUN.md` §3.2/§3.3。
- **P3 精确成立（四层，本轮的地基）**：K=12 臂 **484/3,600 = 13.4444%**、均值 **108.2825**、中位 **53.0**、241 个取值、greedy **900/3,600 = 25.0000%（3/12）**；**eval 行 3,600/3,600**（19 字段）逐行相同、**标签 5,166/5,166**（17 字段）0 处不符、**ckpt 9/9 bit-identical**。⇒ `S-pipe`（K=12 < 5%）**不适用**，P1 不需要降级。
- **P1 不成立，方向相反**：K=48 **426/3,600 = 11.8333%** vs K=12 **13.4444%** ⇒ **−1.6111 pp / 0.8802× / −58 条**；预注册方向单侧 Fisher **p = 0.9818**；K=48 的 **CP95 [10.7956%, 12.9334%]** 不含 13.4444%；差值 MOVER CP95 **[−3.1660, −0.0567] pp**。
- **但「显著更低」也不能声称**：行级反向 p = **0.021586**（McNemar **0.01816**）看起来显著，可是行级伪重复了 12 格 —— **deff 14.22、n_eff 253.1**；12 格精确符号翻转 **p_less = 0.3159**、12 格配对 t 区间 **[−8.1106, +4.8884] pp**、自助法 **[−7.5000, +3.5278] pp** 含 0；4 窗口 p_loss = 0.3125（最小可达 0.0625）。
- **均值反向（必须和 P1 一起读）**：K=48 均值 **114.3894**（+6.1069）、中位 **69.0**（+16.0）、非成功均值 **+10.9741**。机制：`[29,60)` **−223** 条、`[60,300)` 中段 **+281** 条、`==300` **−58** 条 ⇒ **更耐活、更少活满**。
- **P2 不成立，格子不同，且本轮可判定**：K=12 greedy 3/12 = `(s0,w12) (s0,w17) (s1,w17)`；K=48 greedy 3/12 = `(s0,w12) (s1,w17) (s2,w18)`；池化都 25.0000%，格级 Fisher 双侧 **p = 1.0000**、12 格精确 McNemar **b = 1 / c = 1、p = 1.0000**；K=48 池化均值 **135.25**（−28.0）、中位 **92.0**（−70.0）。
- **greedy 是 12 条轨迹**：每格 `distinct_values = 1` ⇒ 3,600 行 = 12 个结果各重复 300 次，**25.0000% ≡ 3/12**；ICC 恒为 **1.0**、n_eff 恒为 **12**。
- **训练集拟合更好 ≠ 终点更好**：K=48 每格 final BCE **0.2131–0.2906**（K=12 0.3200–0.4042）、train acc **0.8686–0.9105**（0.8087–0.8628），成功率却低 58 条。
- **分布外警告（`RUN.md` §8.4 披露、`ANALYSIS.md` N7 复核）**：R1/R2 的行为策略是 K=12 的 checkpoint，所以 K=48 是「K=12 生成的状态分布」上的分布外学习器。
- **判定**：**`S-fail`**（P1 不成立 ⇒ 观测不是瓶颈、维度关闭、转跨窗口自适应）；`S-ok` / `S-partial` 都要求 P1 成立 ⇒ 不适用；`S-label` / `S-fork` 未触发；`S-pipe` 不适用。
- **合规**：D3 **5/5**、标签器 **18/18 @H=600**、K=12 等价 **240/240**、训练期 `feature_sha256` 复现 **5,166/5,166 ×18 报告**、音频 **85/85 muted / 0 audible**、自有引擎进程 **0**、`invalid = 0`、成功定义矛盾 **0**、`RUN.md` 数值声明 **364/364** 一致；整轮 **≈46 min 到最后一个数据（≈49 min 含审计与发布）**、未动用 200 episodes/格 回退、**无 `git add`/`commit`**。
- **一次 rc=2**：首个 `train_k12_s0_r0` 因 `tools/rl/v580_obs48.py` 被并发改写而 pin 拒绝（00:26:24，未产物化），随后按 resume 续跑；处理与双重复证见 `RUN.md` §8.1/§8.2。

## 3. 证据一览（`evidence/OBSP/`，60 个文件）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）[`PREREGISTRATION_OBS_PIPE_001.md`](PREREGISTRATION_OBS_PIPE_001.md) | P1（K=48 > 同管线 K=12）/ P2（greedy 格数 > 同管线 K=12）/ P3（K=12 是否 ≥ 13.4444%，管线保真）；`S-label` / `S-fork` / `S-pipe` / `S-ok` / `S-partial` / `S-fail` |
| 采集与标签 | [`labels_pipe.jsonl`](evidence/OBSP/labels_pipe.jsonl)（5,166 行）、[`labels_stats.json`](evidence/OBSP/labels_stats.json)、[`merge.json`](evidence/OBSP/merge.json)、9 个 `collect_seed*_round*.json` | 92,988 条标签、H=120、`safe` 0.545802；每行 **≤64 原始活子弹**（5,148 行 64 / 18 行 63）；`bullets_stored` 中位 64、`live_bullets_available` 中位 164、`rows_received_lt_engine_count = 0`；每状态引擎成本 mean 0.7271 s |
| 门与自证 | [`labeller_selfcheck.json`](evidence/OBSP/labeller_selfcheck.json)、[`selfcheck_equiv_rows.jsonl`](evidence/OBSP/selfcheck_equiv_rows.jsonl)、[`fidelity_d3.json`](evidence/OBSP/fidelity_d3.json)、[`preflight.json`](evidence/OBSP/preflight.json) | 18/18 @H=600；240 行 K=12 四检查全过 + 落盘往返；D3 五条断言（前缀 2,165 / 末帧 8,663 / 18 个常数 18/18）；pin 与维度 106/322 |
| 训练 | [`train_k12.json`](evidence/OBSP/train_k12.json)、[`train_k48.json`](evidence/OBSP/train_k48.json)、18 份逐种子逐轮报告、[`train_summary.json`](evidence/OBSP/train_summary.json) | 18 次训练；K=12 final BCE 0.3200–0.4042 / acc 0.8087–0.8628，K=48 0.2131–0.2906 / 0.8686–0.9105；`feature_sha256_reproduced` 5,166/5,166 ×18 |
| 评测 | 4 份 `eval_*.jsonl`（各 3,600 行）、12 份 `eval_*.summary.json`、[`eval_merge.json`](evidence/OBSP/eval_merge.json) | P1–P3 的唯一数据源；4 个 combo、`invalid = 0`、`decisions_cap` 全 300 |
| 诊断 | [`diagnostics.json`](evidence/OBSP/diagnostics.json)（40,341 B） | 逐臂 / 逐窗 / 逐种子的成功率、均值、中位、不同取值数；`ckpt_vs_v450`（9/9）；`greedy_cells`；`note` 明写**无检验** |
| 统计 | [`analysis.json`](evidence/OBSP/analysis.json) + [`ANALYSIS.md`](evidence/OBSP/ANALYSIS.md) | 逐行重算、Fisher / CP95 / MOVER / McNemar / 12 格精确符号翻转 / 聚类自助法 / ICC-deff-n_eff / 12 vs 4 单位分辨率 / `RUN.md` 364 项交叉核对 |
| 执行 | [`RUN.md`](evidence/OBSP/RUN.md) | 24 步 / 退出码 / 墙钟 / argv；§8 十条偏差（pin 改写、rc=2、并发引擎、OOD、音频、生产后改写、Eval 行 schema…）；§9 七条异常 |
| 音频合规 | [`audio_audit.json`](evidence/OBSP/audio_audit.json) | 85 个 `th08.cfg` 全 muted、**audible 0**、自有引擎进程 **0** |
| 发布 | [`manifest.json`](evidence/OBSP/manifest.json) | 57 文件登记 + **18** 个 ckpt 的路径与 sha256；`missing = []`；`pins_at_publish.all_match = false`（生产后改写，见 SUMMARY §6.3 第 5 条） |

## 4. 判据与停止条件（预注册 §2 / §2.1）

| 条目 | 条件 | 本轮结果 |
| --- | --- | --- |
| **P1（主）** | K=48 stochastic 池化成功率 **> 同管线 K=12**（并报与 13.4444% 的比较） | **不成立**（11.8333% vs 13.4444%；−1.6111 pp；**预注册方向 p = 0.9818**；CP95 [10.7956%, 12.9334%]；差值 MOVER CP95 [−3.1660, −0.0567] pp；反向行级 p = 0.021586 但 12 格折扣后 p_less = 0.3159） |
| **P2** | K=48 greedy 成功格 **> 同管线 K=12 的格数** | **不成立**（3/12 vs 3/12；格级 Fisher 双侧 p = 1.0000；12 格 McNemar b = 1 / c = 1、p = 1.0000） |
| **P3** | K=12 对照是否复现 **≥ 13.4444%**（管线保真） | **成立且是精确级**（484/3,600 = 13.4444%；eval 行 3,600/3,600 + 标签 5,166/5,166 + ckpt 9/9） |
| `S-label` | 标签器 ≠ 18/18 或状态 < 4,000 | **未触发**（18/18 @H=600；5,166 ≥ 4,000） |
| `S-fork` | 保真门失败 | **未触发**（5/5 断言；前缀 2,165 / 末帧 8,663） |
| `S-pipe` | K=12 对照 < 5%（远低于 13.44%） | **不适用**（K=12 = 13.4444%） |
| `S-ok` | P1 成立 **且** K=48 ≥ 13.4444% | **不适用**（P1 不成立） |
| `S-partial` | P1 成立 **但** K=48 < 13.4444% | **不适用**（P1 不成立） |
| **`S-fail`** | **P1 不成立** | **触发**（观测不是瓶颈；该维度关闭，转跨窗口自适应） |

> **阶梯的边界**：`S-ok` / `S-partial` 都**以 P1 成立为前提**，所以本轮不存在「K=48 有增益但不够」这种读法。并且 **`S-fail` 只表示「观测不是瓶颈」**，不表示「K=48 显著更差」—— 后者在 12 格折扣后 p_less = 0.3159，不被支持。

## 5. 开放项（接手必须先决定的五件事）

1. **观测维度关闭后走哪条路** —— 预注册写「转跨窗口自适应（新预注册）」；[v7.1.0](../v7.1.0/PREREGISTRATION_ADAPT_001.md) 已按这个方向写了预注册（4,374 B，写作时刻**尚无证据**）。转过去之前先注意：window 层只有 4 个单位，最小可达单侧 p = **0.0625**（v5.8.0 与本轮都踩过）。
2. **「均值 vs 活满 300」谁是主终点** —— 本轮 K=48 均值 **+6.1069**、中位 **+16.0**、非成功均值 **+10.9741**、成功率 **−1.6111 pp**；换终点结论就翻转。不先冻结，下一轮还可以被终点选择翻转。
3. **要不要让 K=48 自己驱动一次 DAgger** —— 本轮 K=48 是 OOD 消费者（`RUN.md` §8.4）。若不补这一步，「K=48 的负结果」只在「K=12 生成的数据」上成立。
4. **端到端复现的 5 个缺口** —— 分析轮已明列：墙钟（无 timing 日志）、`rc=2` 与 resume（日志在 `.tmp_v600_obsp/logs` 未发布）、引擎侧行走本身、85 个 cfg 的重新解码、并发编辑历史。若要求别人能端到端复跑，这些必须进证据集。
5. **`eval_merge.json` 的闸门是假的（D1）** —— `required_combos` 只有 `['k12_stochastic','k48_stochastic','k48_greedy']`，**不含 `k12_greedy`**；`missing = []` 只因为它这次真跑了。**该臂若失败，合并门仍会 `all_pass = true`** ⇒ 下一轮必须把 `k12_greedy` 加进必跑清单。

## 6. 与相邻版本的关系

| 版本 | 与 v6.0.0 的关系 |
| --- | --- |
| [v5.8.0](../v5.8.0/SUMMARY_FOR_DECISION.md) | **直接前驱**：同一对 K=12/K=48，但用 **2,400 个均匀随机状态、无 DAgger**，K=48 **+1.4722 pp（2.3947×）**、判定 `S-partial`。它留下 `−12.3889 pp` 的三项混杂（数据量 / 行为策略 / RNG 拓扑 + 新 checkpoint），v6.0.0 就是为拆它而设计 —— 本轮把这一项压到 **0.0000 pp**（P3）。注意 v5.8.0 的 **1.0556% / 2.5278%** 与本轮的 **13.4444% / 11.8333%** **不是同一个条件**。 |
| [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) | **本轮 `S`、`13.4444%`、`3/12` 与 5,166 状态的来源**；本轮的数据管线、标签几何、训练超参、评测协议**全部照它复刻**，且 K=12 臂的 **eval 行 3,600/3,600、标签 5,166/5,166、ckpt 9/9** 都与之逐位相同。 |
| [v7.0.0](../v7.0.0/SUMMARY_FOR_DECISION.md) | **后继（换轴）**：不动观测、不动训练，只改**每决策帧数 1 / 2 / 4**（600 帧预算、冻结 `S`、零训练）。它的 2 帧档 = 现协议，与 v4.5.0 冻结证据 **3,600/3,600 行逐条相同**。它的 §0 把 v6.0.0 的 K=48 写成「≈12.5%」，**与这里的 11.8333% 有 0.67 pp 偏差**（SUMMARY §6.3 第 9 条）。 |
| [v7.1.0](../v7.1.0/PREREGISTRATION_ADAPT_001.md) | **后继的预注册**（跨窗口自适应）：写作时刻该目录**只有预注册一个文件**，`evidence/` 与 `.tmp_v710_adapt/` **都不存在**；本索引不复制它的任何结论。 |
| [v5.9.0](../v5.9.0/README_INDEX.md) | 跨轮综合（v4.4.0 → v5.7.0），写于 **2026-11-21**，早于 v5.8.0/v6.0.0/v7.0.0 出数；它说 v5.8.0「只有预注册」是**时点陈述，已过期**。**本目录不复制它的任何结论。** |

## 7. 路径与复现约定

| 项 | 值 |
| --- | --- |
| 执行环境 | WSL，仓库 `/mnt/d/WorkShop/Touhou_RL`（Windows 侧 `D:\WorkShop\Touhou_RL`），venv `/root/v400-venv/bin/python`（Python 3.10.12、torch 2.14.1+cu130、numpy 2.2.6） |
| 引擎 | `/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern`，sha256 `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`（每个模式开始前校验） |
| 执行器 | `tools/rl/v600_obs_pipe.py`（**新增**）；`v450_cf_label.py` / `v432_fork_arm.py` / `v431_arm_a.py` / `v431_dense_driver.py` 为 pin（**一处未改**）；`v580_obs48.py` 的观测代码**逐字复制**进执行器（因并发改写，见 SUMMARY §6.3 第 6 条） |
| 工作目录 | `.tmp_v600_obsp/`（不发布；含 **18** 个 ckpt `ckpt/k{12,48}/seed{0,1,2}/round{0,1,2}.pt`，K=12 各 34,387 B、K=48 各 89,683 B，路径与 sha256 登记在 `manifest.json` 的 `checkpoints`） |
| 复跑入口 | 见 `RUN.md` §1 的 24 行命令流水；产出落 `evidence/OBSP/**`，`--mode publish` 建清单（`RUN.md` §8.6 说明 publish 与 audit 在生产结束后各重跑一次，只记录 pin 状态、不重算任何数字） |
| 分析复现 | `python .tmp_analysis_60/run_analysis.py`（cwd = `D:\WorkShop\Touhou_RL`；离线、**0 次引擎**；自助法固定 seed **20261122** × 20,000；除 `created_utc` 外 `analysis.json` / `ANALYSIS.md` / `analysis.log` 逐字节确定） |
| 只读约束 | 生产轮只新增 `tools/rl/v600_obs_pipe.py` + `Document/Update/Alpha/v6.0.0/evidence/OBSP/**` + `.tmp_v600_obsp/**`；分析轮另写 `.tmp_analysis_60/**` + `analysis.json` / `ANALYSIS.md`。`touhou_rl/**`、`tools/rl/v4*.py`、其它版本目录**均未写**；**无 `git add` / `git commit`** |
| 音频（AGENTS.md §9） | 每次启动前用 `v400_make_cfg.py --out` 重新生成静音 `th08.cfg`（四字段全 0，`--inspect` 不通过就**拒绝启动**）+ `SDL_AUDIODRIVER=dummy` + 无 `DISPLAY`/`WAYLAND_DISPLAY`；最终审计 **85/85 muted、0 audible**，本轮自有引擎进程 **0** |
| 不要做的事 | 不要把 25.0000% 当 episode 率做检验（= 3/12，n_eff = 12）；不要把 3,600 条当独立样本（n_eff 77–114）；不要只引均值（K=48 均值更高但成功率更低）；不要只引成功率（会漏掉「更耐活」）；不要说「K=48 显著更差」（12 格 p_less = 0.3159）；不要把「管线不同」当解释（P3 四层精确）；不要用 4 窗口符号检验当证据（最小可达 p = 0.0625） |
