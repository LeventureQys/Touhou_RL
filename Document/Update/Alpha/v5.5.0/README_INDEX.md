# 索引 — v5.5.0 阈值导向奖励 {300, 600}（THRESH-001，接手从这里开始）

> v5.5.0 **只做一件事**：把每决策的存活 +1 换成**阈值奖励 {300, 600}**（首次跨过 300 决策 +1、首次跨过 600 决策再 +1），
> 其余全部冻结（回报式 γ=0.99、逐 episode 标准化、β=0.01、Adam 3e-3、clip 1.0、600 决策预算、3×4,000 样本、3×4×300 评测、106 维观测、`Policy(106,64,18)`、18 候选、2 帧）。
> **结论：P1 只在点估计上成立（1.3611% vs 1.2500%，Fisher p = 0.4516，CP95 覆盖基线 ⇒ 不称显著）；P2 均值 93.4347 成立；但 98.64% 的 episode 回报恒为 0 ⇒ `S-sparse` 触发。`S-ok` 字面也满足，预注册未定义两者优先级 ⇒ 不给「有效」结论。**

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 六节：§0 一句话 → §1 改了什么 → §2 判据表 → §3 有效性诊断 → §4 并排 → §5 能/不能声称 → §6 合规与冲突 |
| **要核某个数字** | [`evidence/THRESH/ANALYSIS.md`](evidence/THRESH/ANALYSIS.md) | 17,377 字节；逐行重算 `train_seed{0,1,2}.jsonl`（12,000 条）+ `eval_armA_seed{0,1,2}.jsonl`（3,600 条） |
| **要机器可读的判定** | [`evidence/THRESH/analysis.json`](evidence/THRESH/analysis.json) | 63,350 字节；`B_P1_threshold_endpoint` / `C_P2_mean` / `D_P3_descriptive` / `E_S_sparse` / `F_validity_discount` / `G_side_by_side` / `H_stop_conditions` / `I_claims_can` / `J_claims_cannot` / `K_run_md_crosscheck` / `M_self_validation` |
| **要复跑实验** | [`evidence/THRESH/RUN.md`](evidence/THRESH/RUN.md) + [`commands.tsv`](evidence/THRESH/commands.tsv) | 360 行，28,702 字节；**13** 条命令 + 退出码 + 墙钟 |
| **要知道判据怎么定的** | [`PREREGISTRATION_THRESH_001.md`](PREREGISTRATION_THRESH_001.md) | 92 行，4,409 字节（FROZEN，sha256 `d9978d1b1e59e58f554d50de4db95bac7e12cd037084e5e0a1a38740774a4365`） |
| **要查奖励实现对不对** | [`evidence/THRESH/selfcheck_thresh.json`](evidence/THRESH/selfcheck_thresh.json) | 5 组边界用例：`died_at_0` / `died_at_99` / `died_at_299` / `died_at_300_first_mark` / `died_at_600` |
| **要查保真门（`S-fork`）** | [`evidence/THRESH/fidelity_v550.json`](evidence/THRESH/fidelity_v550.json) | D3 五条断言、**2,165** 前缀检查点、**0** 不匹配、`all_pass = True` |
| **要查退化占比怎么算的** | [`evidence/THRESH/analysis.json`](evidence/THRESH/analysis.json) `E_S_sparse` | dev 3,551/3,600 = **98.6389%**；train 11,089/12,000 = **92.4083%**；阈值 80% |
| **要查音频/进程合规** | [`evidence/THRESH/audio_cfg_audit_self.json`](evidence/THRESH/audio_cfg_audit_self.json) | **muted 49 / audible 0** |
| **要查发布清单** | [`evidence/THRESH/manifest.json`](evidence/THRESH/manifest.json) | `published` = **27** 个文件；分析轮只读输入 **20** 项 |
| **要看姊妹轮** | [v5.3.0](../v5.3.0/SUMMARY_FOR_DECISION.md) · [v5.4.0](../v5.4.0/SUMMARY_FOR_DECISION.md) · [v5.2.0](../v5.2.0/SUMMARY_FOR_DECISION.md) · [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) · [v5.1.0](../v5.1.0/README_INDEX.md) | 密集奖励前驱 / 30 s 零训练 / `T`+`S` 来源 / `S` ckpt 来源 / `C-fair` 冻结基线 |

## 2. 三十秒版本

- **只改奖励**：每决策奖励 **全 0**；首次跨过 **300** 决策 **+1**、首次跨过 **600** 决策**再 +1**；其余参数逐项冻结。
- **P1 点估计成立、统计不显著**：**49/3,600 = 1.3611%** vs 基线 **15/1,200 = 1.2500%**（多 4 条；率比 1.0889×）；**单侧 Fisher p = 0.4516**；**CP95 [1.0086%, 1.7955%] 覆盖基线** ⇒ **不称显著**。
- **P2 均值成立**：**93.4347** vs 74.8575（**+18.5772**），置换 20,000 次 seed 0，**0/20,000 ⇒ p = 4.99975e-05**；中位数 **74.0** vs 54.0（`R52` 同向，无反转）。
- **但簇层面不成立**：12 格 `ICC = 0.2521620673`、`deff = 76.3965`、`n_eff = 47.1226`；**12 格 vs 4 格精确置换 p = 0.167032967**（304/1,820）；**4 窗口均值符号 3/4（单侧 p = 0.3125）**；簇自助区间 **[−4.9873, 42.5616] 含 0**。
- **`S-sparse` 触发**：`std(G) < 1e-8` 的占比 **dev 98.6389%**（3,551/3,600）、**train 92.4083%**（11,089/12,000），阈值 **80%**；退化 ⟺ 未跨过任何阈值 ⟺ `return_decisions < 300`，15,600 行重建 **0 处不一致**。
- **`S-ok` 字面满足但与 `S-sparse` 冲突**：P1 与 P2 按字面都成立 ⇒ `S-ok` 条件满足；同时 `S-sparse` 触发。**预注册没有定义优先级**，两者处方方向相反 ⇒ **本轮不写「阈值导向奖励有效」**。
- **满段 600 = 0/3,600**；max **562**；≥150 率 **16.1667%**（基线 8.6667%，1.8654×）；≥75 率 49.9167%（基线 33.0%）。
- **逐种子**：均值 **3/3** 高于基线（92.1950 / 87.6792 / 100.4300）；**≥300 率只有 1/3**（0.1667% / 0.5833% / 3.3333%）⇒ 两条终点**方向不同**。
- **判定**：**字面 `S-ok`，但按证据只判「阈值太稀疏、均值抬升、率不显著」，并执行 `S-sparse` 的处方（下一轮课程式阈值 = v5.6.0）。**

## 3. 证据一览（`evidence/THRESH/`）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）[`PREREGISTRATION_THRESH_001.md`](PREREGISTRATION_THRESH_001.md) | P1 ≥300 率 / P2 均值 / P3 描述性 / **S-fork / S-sparse / S-fail / S-ok** |
| 训练流 | `train_seed{0,1,2}.jsonl`（各 3.49 MB，共 **4,000 × 3 = 12,000** 条） | 逐 episode 记录；用于重建 `std(G)`、退化等价性与四个阈值的跨越计数 |
| 评测 armA | `eval_armA_seed{0,1,2}.jsonl`（各 1.04 MB，共 **1,200 × 3 = 3,600** 条） | 3 种子 × 4 dev 窗口 × 300，cap = 600；P1/P2/P3 的唯一数据源 |
| 诊断 | [`diagnostics.json`](evidence/THRESH/diagnostics.json)（41,485 字节） | 逐文件 `decisions_cap` / 行数 / `ckpt` 断言 / `criteria_raw` |
| 保真门 | [`fidelity_v550.json`](evidence/THRESH/fidelity_v550.json)（26,638 字节） | D3 五条断言、2,165 前缀检查点 |
| 奖励自检 | [`selfcheck_thresh.json`](evidence/THRESH/selfcheck_thresh.json) + `selfcheck_thresh.py` | 5 组边界用例，验证「首次跨过才付 +1」 |
| 统计 | [`analysis.json`](evidence/THRESH/analysis.json) + [`ANALYSIS.md`](evidence/THRESH/ANALYSIS.md) | 15,600 行逐行重算；`R52`、有效性折扣、`RUN.md` 84 项核对 |
| 生成脚本 | `compare_ab.py` / `diagnostics.py` / `make_run_md.py` / `preflight.py` / `publish.py` / `recheck.py` / `show.py` / `audit_audio_self.py` | 全部随证据发布，可复跑 |
| 执行 | [`RUN.md`](evidence/THRESH/RUN.md) + [`commands.tsv`](evidence/THRESH/commands.tsv) + `exec.sh` / `verify.sh` / `verify.out` / `done.sh` | 13 条命令 + 退出码 + 墙钟 |
| AB 对照 | [`ab_compare.json`](evidence/THRESH/ab_compare.json)、`runner.diff` | 旧路径改动与 A/B 等价性 |
| 音频合规 | [`audio_cfg_audit_self.json`](evidence/THRESH/audio_cfg_audit_self.json) | muted 49 / audible 0 |
| 发布 | [`manifest.json`](evidence/THRESH/manifest.json)、[`preflight.json`](evidence/THRESH/preflight.json) | published 27；分析轮只读输入 20 |

## 4. 判据与停止条件（预注册 §2）

| 条目 | 条件 | 本轮结果 |
| --- | --- | --- |
| **P1（主）** | ≥300 率 **> 1.2500%** 且 **> 0.5000%**；单侧 Fisher + CP95 | **点估计成立（1.3611%）；Fisher p = 0.4516；CP95 覆盖基线 ⇒ 不显著** |
| **P2（次）** | 池化均值 **≥ 74.8575** | **成立（93.4347）** |
| **P3（描述）** | 满段 600、中位数 | **0/3,600；中位数 74.0** |
| `S-fork` | 保真门失败 | **未触发** |
| `S-sparse` | `std(G)<1e-8` 占比 **> 80%** | **触发（dev 98.6389% / train 92.4083%）** |
| `S-fail` | P1 不成立 | **未触发**（字面成立） |
| `S-ok` | P1 与 P2 都成立 | **字面满足，但与 `S-sparse` 冲突；优先级未定义 ⇒ 不写「有效」** |

## 5. 开放项（接手必须先决定的三件事）

1. **`S-ok` vs `S-sparse` 的优先级** —— 预注册缺口。解析所需动作：下一份预注册写死谁优先。本轮的处理是：**以 `S-sparse` 为准执行（换课程式阈值），但不宣布 `S-ok` 成立也不宣布它不成立**。
2. **池化 p 与格级 p 的口径** —— 预注册 §5 禁止把 12 格当独立样本，§2.1 的检验却依赖 3,600 条独立。本轮两个都报（池化 p = 4.99975e-05 / 格级 p = 0.1670），**没有单一判决**。
3. **`ANALYSIS.md` 未登记 sha256** —— `analysis.json` 的 `inputs` 里没有 `ANALYSIS.md` 的 sha256，因此**无法判定**散文件与 `analysis.json` 是否严格同步。要复核请只信 `analysis.json` + 原始 JSONL。

## 6. 与相邻版本的关系

| 版本 | 与 v5.5.0 的关系 |
| --- | --- |
| [v5.3.0](../v5.3.0/SUMMARY_FOR_DECISION.md) | **直接前驱**。密集奖励把均值推到 112.2333 却把 ≥300 率压到 0.5000%，本轮阈值奖励就是针对这个矛盾。 |
| [**v5.6.0**](../v5.6.0/SUMMARY_FOR_DECISION.md) | **直接后继**。预注册 §2.2 `S-sparse` 的处方就是「改用课程式阈值（先 150，再 300，再 600）」⇒ v5.6.0 用了 **{75,150,300,600}**。 |
| [v5.2.0](../v5.2.0/SUMMARY_FOR_DECISION.md) | `T`（终点化 RL）与 `S`（反事实监督）两条**零训练**臂的来源；它们在本轮并排表里仍然全面领先。 |
| [v5.4.0](../v5.4.0/SUMMARY_FOR_DECISION.md) | 30 s / 900 决策预算的零训练外推。**预算不同（900 vs 600），不可与本轮相除比较。** |
| [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) · [v5.1.0](../v5.1.0/README_INDEX.md) | `S` 的 ckpt 来源 / `C-fair` 冻结基线来源（15/1,200 = 1.2500%，max 486）。 |
