# 索引 — v5.8.0 观测子弹数 12 → 48（OBS48-001，接手从这里开始）

> v5.8.0 **只做一件事**：把观测里的**子弹数**从**最近 12 个**扩到**最近 48 个**（特征 **106 → 322** 维，模型 `Policy(106,64,18) → Policy(322,64,18)`），
> 数据换成**同协议重新采集的 2,400 个状态**（4 个训练窗口 × 600、锚点 frame 8,663、H=120、18 候选、**均匀随机行为、无 DAgger**，每行保存**原始子弹列表 ≤64** 以便离线重算 12/48 两套特征），
> 标签、训练超参、评测协议（dev 11/12/17/18 × 300 episodes、**300 决策上限**）与 3 种子**逐项冻结**；同一批状态上 **K=12** 与 **K=48** 各训 3 种子，构成**唯一能把「观测」与「数据」拆开的内部对照**。
> **结论：P1（stochastic 池化成功率 > 13.4444%）不成立 —— 91/3,600 = 2.5278%，低 10.9167 pp，CP95 [2.0400%, 3.0946%] 整段在参照之下；P2（greedy 成功格 > 3/12）字面不成立（2/12，格级 Fisher p = 0.50）且 greedy 的归因本轮无法判定（K=12 greedy 从未跑）；P3（同数据 K=48 − K=12 > 0）成立 —— +1.4722 pp / 2.3947×（Fisher p = 1.42e-06）。判定 = `S-partial`：观测有增益，但只覆盖与 `S` 差距的 11.88%，需放大 8.42× 才能追平。**

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 六节：§0 一句话（含九件事）→ §1 改了什么 → §2 判据表（P1/P2/P3 + 描述性 + 可加分解）→ §3 有效性诊断 → §4 并排 → §5 能/不能声称 → §6 合规、开放项与十条冲突 |
| **要核某个数字** | [`evidence/OBS48/ANALYSIS.md`](evidence/OBS48/ANALYSIS.md) | 24,744 字节，343 行（sha256 `4aadc62a…`）；逐行重算 3 条臂各 3,600 条 + v4.5.0 `S` 的 3,600 条 |
| **要机器可读的判定** | [`evidence/OBS48/analysis.json`](evidence/OBS48/analysis.json) | 53,380 字节，2,026 行，schema `v580-obs48-analysis/1`（sha256 `a3d599f7…`）；`P1` / `P2` / `P3` / `claims` / `comparisons` / `effect_sizes` / `greedy_diagnostics` / `validity_discount` / `stop_conditions` / `run_md_discrepancies` / `integrity` |
| **要复跑实验** | [`evidence/OBS48/RUN.md`](evidence/OBS48/RUN.md) + [`commands.tsv`](evidence/OBS48/commands.tsv) | RUN.md 13,953 字节，264 行（sha256 `28d65a4d…`）；命令流水 10,153 字节（含 exit / 墙钟 / argv） |
| **要知道判据怎么定的** | [`PREREGISTRATION_OBS48_001.md`](PREREGISTRATION_OBS48_001.md) | 84 行，4,687 字节（FROZEN 2026-11-21，sha256 `4f605c0c15fd3ddf63fab090f7bd15929ed08099e76325040ad7666b7361bf77`） |
| **要查采集与标签** | [`evidence/OBS48/labels_stats.json`](evidence/OBS48/labels_stats.json) + [`labels_obs.jsonl`](evidence/OBS48/labels_obs.jsonl) + [`merge.json`](evidence/OBS48/merge.json) + `collect_w1{3,4,5,6}.json` | 3,594 B / 19,450,373 B（2,400 行，每行含原始子弹 ≤64）/ 2,844 B / 4 个逐窗报告 |
| **要查 K=12 等价自证** | [`evidence/OBS48/labeller_selfcheck.json`](evidence/OBS48/labeller_selfcheck.json) + [`selfcheck_equiv_rows.jsonl`](evidence/OBS48/selfcheck_equiv_rows.jsonl) | 17,578 B（18/18 @H=600 + 240 行 `v431.build_features` 逐元素相等）/ 1,564,379 B |
| **要查保真门（`S-fork`）** | [`evidence/OBS48/fidelity_d3.json`](evidence/OBS48/fidelity_d3.json) + [`preflight.json`](evidence/OBS48/preflight.json) | 5/5 断言；前缀 **2,165** checkpoint、0 不匹配、末帧 8,663；preflight 含 4 个 pin、维度 106/322、`S` 复核、源 cfg 解码 |
| **要查训练** | [`evidence/OBS48/train_k12.json`](evidence/OBS48/train_k12.json) + [`train_k48.json`](evidence/OBS48/train_k48.json) + `train_{k12,k48}_seed{0,1,2}.json` + [`train_summary.json`](evidence/OBS48/train_summary.json) | 6 次训练（3 种子 × 2 个 K），loss/acc/ckpt sha256 |
| **要查评测原始行** | [`eval_k12_stochastic.jsonl`](evidence/OBS48/eval_k12_stochastic.jsonl) / [`eval_k48_stochastic.jsonl`](evidence/OBS48/eval_k48_stochastic.jsonl) / [`eval_k48_greedy.jsonl`](evidence/OBS48/eval_k48_greedy.jsonl) + [`eval_merge.json`](evidence/OBS48/eval_merge.json) | 各 3,600 行；merge 登记 3 个 combo、`missing = [{k:12, mode_kind:"greedy"}]`、`invalid_rows = 0` |
| **要查有效性折扣** | [`evidence/OBS48/analysis.json`](evidence/OBS48/analysis.json) `validity_discount` | ICC 0.0360 / 0.0261、deff 11.76 / 8.79、n_eff 306 / 410；12 格 p = 0.0166、4 窗口最小可达 p = 0.0625；差值 deff 4.67 / n_eff 771 |
| **要查音频/进程合规** | [`evidence/OBS48/audio_audit.json`](evidence/OBS48/audio_audit.json) | **43 个私有 cfg 全部 muted / audible 0**；本轮自有引擎进程 **0**（另有 4 个非本轮引擎进程，未干预） |
| **要查发布清单** | [`evidence/OBS48/manifest.json`](evidence/OBS48/manifest.json) | **37** 文件登记、`missing = []`、4 个 pin 全 match、6 个 ckpt 的 sha256；`analysis.json`/`ANALYSIS.md`/`manifest.json` 自身**不在其中**（分析轮另写） |
| **要知道这份索引之外还有什么** | [v5.7.0](../v5.7.0/README_INDEX.md) · [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) · [v6.0.0](../v6.0.0/PREREGISTRATION_OBS_PIPE_001.md) · [v5.9.0](../v5.9.0/README_INDEX.md) | 直接前驱（标签覆盖）/ 本轮 `S` 与 13.4444% 的来源 / 后继（完整管线重做观测对照）/ 跨轮综合（写于本轮出数之前） |

## 2. 三十秒版本

- **只改观测**：最近 **12** 个子弹 → **48** 个（72 → 288 个子弹特征，**106 → 322** 维）；模型同结构（隐藏层 64）、同标签（H=120、18 候选）、同训练（BCE / Adam 1e-3 / batch 256 / 200 epoch / 3 种子）、同评测（300 决策上限）。
- **数据是新的、且没有 DAgger**：**2,400 状态**（窗口 13/14/15/16 × 600），锚点 **frame 8,663**、**均匀随机**行为、每窗 5 个 episode；`safe` 率 **0.532477**（23,003/43,200）；**2,400/2,400 个状态都带 ≥ 48 个活子弹**（活子弹中位 171）⇒ 48 个槽不是补零。
- **P1 不成立，且不是「样本不够」**：**91/3,600 = 2.5278%** vs **484/3,600 = 13.4444%**（**−10.9167 pp**）；**CP95 [2.0400%, 3.0946%]**、聚类稳健 **[0.5504%, 4.5052%]** 都不含 13.4444%；预注册方向单侧 Fisher **p = 1.0**、**反向 p = 4.67e-71**（必须成对引）。
- **P2 字面不成立 + 归因不可判定**：K=48 greedy **2/12**（s1_w18、s2_w11）vs `S` **3/12**，格级 Fisher **p = 0.50**；**K=12 greedy 从未跑**（`eval_merge.json` 自记 `missing` 却 `all_pass = true`，`RUN.md` 偏差清单未登记）。
- **P3 成立**：同数据 **+1.4722 pp**（91 vs 38，+53 条）、**2.3947×**、行级 Fisher **p = 1.42e-06**、MOVER **[0.8474, 2.1171] pp**、McNemar **p = 9.68e-07**、12 格符号翻转 **p = 0.0166**、12 格自助法差 **[0.3611, 2.8611] pp** / 比值 **[1.362, 5.643]**。
- **但均值反向**：K=48 均值 **129.4397** 比 K=12 的 **132.4992** 低 **3.0594 决策**（中位 141.0 vs 143.0）——成功率涨的是「活满 300」这一个尾部事件，不是分布右移。
- **精确可加分解**：**(+1.4722) + (−12.3889) = (−10.9167) pp**；观测项覆盖差距 **11.88%**，**需放大 8.42×** 才追平 `S`；而 −12.3889 pp **不等于「数据」**（含 DAgger→随机、窗口并行 RNG、3 个新 checkpoint）。
- **四条折扣一致**：ICC **0.0360/0.0261**、deff **11.76/8.79**、n_eff **306/410**（不是 3,600）；**4 窗口最小可达单侧 p = 0.0625** ⇒ 结构上不能拒绝；格级配对 t 双侧 **[−0.0129, +2.9574] pp 下界压 0**；非持平 10 格符号 **p = 0.05469** ⇒ 方向一致、**幅度只是边际**。
- **窗口特异**：w18 **+4.0000 pp**（67/900 vs 31/900）高于 `S`；w12 **−17.2222 pp**、w17 **−30.0000 pp（271 vs 1）**；净增益 **75.5% 来自 w18**。
- **greedy 是 12 条轨迹**：每格 1 个取值、3,600 条**只有 8 个**不同 return（36/81/143/153/192/221/256/300），池化 **16.6667% 恒等于 2/12** ⇒ 有效单位 12，**不能当率做检验**。
- **判定**：**`S-partial`**（只有 P3 成立）；`S-ok`、`S-fail`、`S-label`、`S-fork` 均未触发。
- **合规**：标签器 **18/18 @H=600**、K=12 等价自证 **240/240**、D3 保真 **5/5**、音频 **43/43 muted / 0 audible**、本轮自有引擎进程 **0**、整轮 **20 min 45 s**（未动用 200 episodes/格 回退）、**无 `git add`/`commit`**。

## 3. 证据一览（`evidence/OBS48/`）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）[`PREREGISTRATION_OBS48_001.md`](PREREGISTRATION_OBS48_001.md) | P1（> 13.4444%，单侧 Fisher + CP95）/ P2（greedy 格 > 3）/ P3（同数据 K48 − K12 > 0）；`S-label` / `S-fork` / `S-fail` / `S-ok` / `S-partial` |
| 采集与标签 | [`labels_obs.jsonl`](evidence/OBS48/labels_obs.jsonl)（2,400 行）、[`labels_stats.json`](evidence/OBS48/labels_stats.json)、[`merge.json`](evidence/OBS48/merge.json)、`collect_w13/14/15/16.json` | 43,200 条标签、H=120、`safe` 率 0.532477；原始子弹保存（64 个：2,390 状态 / 63 个：10 状态）、活子弹 min 63、`states_with_at_least_48 = 2400`、行截断 0；标签成本 mean 0.7858 s |
| 门与自证 | [`labeller_selfcheck.json`](evidence/OBS48/labeller_selfcheck.json)、[`selfcheck_equiv_rows.jsonl`](evidence/OBS48/selfcheck_equiv_rows.jsonl)、[`fidelity_d3.json`](evidence/OBS48/fidelity_d3.json)、[`preflight.json`](evidence/OBS48/preflight.json) | 18/18 @H=600；240 行 K=12 逐元素相等 + 落盘往返复现；D3 五条断言；pin / 维度 / `S` 复核 / 源 cfg 解码 |
| 训练 | [`train_k12.json`](evidence/OBS48/train_k12.json)、[`train_k48.json`](evidence/OBS48/train_k48.json)、`train_{k12,k48}_seed{0,1,2}.json`、[`train_summary.json`](evidence/OBS48/train_summary.json) | 6 次训练；K=12 loss 0.6809→0.4118 / acc 0.806，K=48 loss 0.6709→0.2963 / acc 0.863（seed 0；逐种子见 RUN.md §4）；`features_sha256` 复现 2,400/2,400 |
| 评测 | [`eval_k12_stochastic.jsonl`](evidence/OBS48/eval_k12_stochastic.jsonl)、[`eval_k48_stochastic.jsonl`](evidence/OBS48/eval_k48_stochastic.jsonl)、[`eval_k48_greedy.jsonl`](evidence/OBS48/eval_k48_greedy.jsonl)（各 3,600 行）、`eval_*.summary.json`、[`eval_merge.json`](evidence/OBS48/eval_merge.json) | P1–P3 的唯一数据源；3 个 combo、`invalid_rows = 0`；**`missing` 里登记了 K=12 greedy，但 `required_combos` 不含它** |
| 诊断 | [`diagnostics.json`](evidence/OBS48/diagnostics.json)（23,278 B） | 逐 (种子, 窗口) 与池化的成功率 / 均值 / 中位数 / 不同取值数（**不含检验**） |
| 统计 | [`analysis.json`](evidence/OBS48/analysis.json) + [`ANALYSIS.md`](evidence/OBS48/ANALYSIS.md) | 逐行重算、Fisher / CP95 / MOVER / McNemar、精确符号翻转、聚类自助法、ICC/deff/n_eff、`RUN.md` 交叉核对（D1–D6） |
| 执行 | [`RUN.md`](evidence/OBS48/RUN.md)、[`commands.tsv`](evidence/OBS48/commands.tsv) | 15 个步骤 / exit / 墙钟 / argv；§8 六条偏差自陈（并行采集 RNG、episode 终止处理、自检额外产物、源 cfg 可出声、未降级 300、不跑统计） |
| 音频合规 | [`audio_audit.json`](evidence/OBS48/audio_audit.json) | 43 个 `th08.cfg`、43 muted、**0 audible**；`own_processes_zero = true` |
| 发布 | [`manifest.json`](evidence/OBS48/manifest.json) | 37 文件登记 + 6 个 ckpt 的路径与 sha256；`missing = []`、`pins.all_match = true` |

## 4. 判据与停止条件（预注册 §2 / §2.1）

| 条目 | 条件 | 本轮结果 |
| --- | --- | --- |
| **P1（主）** | K=48 stochastic 池化成功率 **> 13.4444%**（+ 单侧 Fisher、CP95） | **不成立**（2.5278%；−10.9167 pp；单侧 p = 1.0 / 反向 p = 4.67e-71；CP95 [2.0400%, 3.0946%]） |
| **P2** | K=48 greedy 成功格 **> 3**（共 12 格） | **字面不成立**（2/12；格级 Fisher p = 0.50）＋**归因不可判定**（K=12 greedy 未跑） |
| **P3** | 同数据 **K=48 − K=12 > 0** | **成立**（+1.4722 pp；行级 Fisher p = 1.42e-06；12 格符号翻转 p = 0.0166） |
| `S-label` | 标签器 ≠ 18/18 或新增 < 1,500 | **未触发**（18/18 @H=600；2,400 ≥ 1,500） |
| `S-fork` | 保真门失败 | **未触发**（5/5 断言，前缀 2,165 / 末帧 8,663） |
| `S-fail` | P1 **与** P3 都不成立 | **未触发**（P3 成立） |
| `S-ok` | P1 成立 | **未触发**（P1 不成立） |
| **`S-partial`** | 只有 P3 成立（K48 > K12 但未超 v4.5.0） | **触发**（观测有增益但不足以弥补管线差异） |

> **注意阶梯的边界**：`S-fail` 一旦触发，预注册写明「该维度到此为止，下一轮不再碰观测/训练侧」；本轮按 `S-partial` 处理，所以**观测轴仍然开放**，但下一轮处方是「同数据加大训练预算」——而本轮证据（观测项只占差距 11.88%）**不支持**「差距可被训练预算填平」这个前提（见 SUMMARY §6.2 第 3 条）。

## 5. 开放项（接手必须先决定的五件事）

1. **补 K=12 greedy** —— `eval_merge.json` 已经知道它缺（`missing`），却把它排除在 `required_combos` 之外、`RUN.md` 偏差清单也没写。补 3 种子 × 4 窗口 × 300 episode 即可，成本约为整轮的 1/3；**不补，P2 的归因永远只能写「无法判定」**。
2. **改 P2 的写法** —— 现行条款是「K=48 greedy 对 v4.5.0 的 3/12」，同时混淆数据（2,400 随机 vs 5,166 DAgger）、观测（12 vs 48）与 checkpoint 种子。应改成「同数据 K48 − K12 的格数差」，否则这条判据结构上只能答「不成立」。
3. **`S-partial` 的处方要不要执行** —— 预注册写「下一轮用同一批数据把训练预算加大（更多 epoch/种子）」。本轮证据只支持「有方向」，不支持「训练预算能填平 10.9167 pp」；若要执行，须先说明**期望放大倍数**（观测项需 8.42×）。
4. **w17 为什么塌** —— w17 在 K=48 下只有 1/900（`S` 是 271/900），而 w18 反而 +4.0000 pp。窗口异质性（净增益 75.5% 来自 w18）必须在把 K 推到 96 之前解释清楚，否则「加观测」在 w17 上是负向的。
5. **`−12.3889 pp` 的三项混杂** —— DAgger→均匀随机、窗口并行 RNG 拓扑、3 个新 checkpoint，本轮设计无法再拆。要拆只能**在同一管线**上重做观测对照（[v6.0.0](../v6.0.0/PREREGISTRATION_OBS_PIPE_001.md) 已按这个方向预注册；注意它 §0 引用的 v5.8.0「首读」数字与本轮证据不一致，见 SUMMARY §6.3 第 8 条）。

## 6. 与相邻版本的关系

| 版本 | 与 v5.8.0 的关系 |
| --- | --- |
| [v5.7.0](../v5.7.0/SUMMARY_FOR_DECISION.md) | **直接前驱**。它把反事实标签的覆盖从 0–300 扩到 250–449（2,400 新状态、H=240、1:1 混合），P1 失败、P3 成立 ⇒ `S-mixed`；v5.8.0 因此**换轴**：不动训练侧，改**观测**。注意它的冻结参照是 `S` = **14.0000% / 127.8628**，与本轮的 **13.4444%** **不是同一个数**（见 SUMMARY §6.3 第 9 条）。 |
| [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) | **本轮 `S` 与 13.4444% 的来源**（stochastic 484/3,600、greedy 3/12，从原始 JSONL 复算；5,166 状态、DAgger 3 轮、H=120）。本轮**没有复用它的数据**，只复用它的**评测协议**（300 决策上限）与**参照值**。 |
| [v6.0.0](../v6.0.0/PREREGISTRATION_OBS_PIPE_001.md) | **后继（观测轴，但换管线）**：在 v4.5.0 的完整数据管线（含 DAgger、≈5,000 状态）上做 K=12 vs K=48 的对照，原始子弹存 64 个、离线重算两套特征。它的 §0 把 v5.8.0 的「首读」写成 n=1,558/1,594 等数字，**与 OBS48 证据不符**（见 SUMMARY §6.3 第 8 条），接手前须对齐。 |
| [v5.9.0](../v5.9.0/README_INDEX.md) | 跨轮综合（v4.4.0 → v5.7.0），写于 **2026-11-21**、即本轮出数之前；它说「`v5.8.0` 只有预注册、无任何证据」是**时点陈述，已过期**。**本目录不复制它的任何结论。** |
| [v5.2.0](../v5.2.0/SUMMARY_FOR_DECISION.md) | 监督路线的中段版本，是 v5.7.0 的 `S`（14.0000% / 127.8628）的生产者；v5.8.0 **不引用它的数值**——本轮参照一律用 v4.5.0 的 **13.4444%**。 |

## 7. 路径与复现约定

| 项 | 值 |
| --- | --- |
| 执行环境 | WSL，仓库 `/mnt/d/WorkShop/Touhou_RL`（Windows 侧 `D:\WorkShop\Touhou_RL`），venv `/root/v400-venv/bin/python`（`commands.tsv` 的 argv） |
| 引擎 | `/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern`，sha256 `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`（`preflight.json` / `analysis.json` `stop_conditions.S-fork`） |
| 执行器 | `tools/rl/v580_obs48.py`（新增；**未改** `v431_arm_a.py` / `v450_cf_label.py` / `v432_fork_arm.py` / `v431_dense_driver.py`，4 个 pin 全 match） |
| 工作目录 | `.tmp_v580_obs48/`（不发布；含 6 个 ckpt `ckpt/k{12,48}/seed{0,1,2}/model.pt`，路径与 sha256 登记在 `manifest.json` 的 `checkpoints`） |
| 分析复现 | `python .tmp_analysis_58/run_analysis.py`（cwd = `D:\WorkShop\Touhou_RL`；离线、**0 次引擎**；自助法固定 seed **20261122** × 20,000；除 `created_utc` 外 `analysis.json` / `ANALYSIS.md` / `analysis.log` 逐字节确定） |
| 只读约束 | 本轮只新增 `tools/rl/v580_obs48.py` + `Document/Update/Alpha/v5.8.0/evidence/OBS48/**` + `.tmp_v580_obs48/**`（分析轮另加 `.tmp_analysis_58/**`）；`touhou_rl/**`、`tools/rl/v4*.py`、其它版本目录**均未写**；**无 `git add` / `git commit`** |
| 音频（AGENTS.md §9） | 每个私有 data 目录用新生成的静音 `th08.cfg`（四字段全 0）+ `SDL_AUDIODRIVER=dummy`；最终审计 **43/43 muted、0 audible**，本轮自有引擎进程 **0**；`/root/v400-data/game/th08.cfg` **仍是可出声的源**（§9.2 缺口未修，`RUN.md` §8.4 已披露） |
| 不要做的事 | 不要把 16.6667% 当 episode 率做检验（= 2/12）；不要把 3,600 条当独立样本（n_eff 306/410）；不要引用「K=48 比 v4.5.0 好」而不带窗口（w18 是例外，w12/w17 反向）；不要把 −12.3889 pp 读成纯数据差异 |
