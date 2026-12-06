# 索引 — v5.0.0 训练目标换成「存活帧数回归」（REG-001，接手从这里开始）

> v5.0.0 只做一件事：**把训练目标从二值 `safe = 1[alive_frames == H]` 换成 `alive_frames / H ∈ [0,1]` 的回归**
> （损失 `BCEWithLogits` → `SmoothL1(beta=0.1)`），**零新标签、零新引擎采集**：直接复用 v4.5.0 落盘的
> `labels_round{0,1,2}.jsonl`（**5,166 状态 / 92,988 标签**）。观测 106 维、`Policy(106,64,18)`、Adam 1e-3 / batch 256 / 200 epoch、
> 4 个 dev 窗口、起点 8663、600 帧 / 300 决策、每格 300 条全部冻结。
> 唯一允许的接口适配是 `softmax(value / 1.0)`；**它就是这一轮的致命项**。
> **结论：`S-worse`（P1、P2 都不成立），但 stochastic 臂的 1.5833% 测的不是学习器**。

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 六节：§0 一句话 → §2 判据表 → §3 有效性诊断（尺度退化）→ §4 并排 → §5 能/不能声称 → §6 合规与冲突 |
| **要核某个数字** | [`evidence/REG/ANALYSIS.md`](evidence/REG/ANALYSIS.md) | 185 行；四个来源都从原始 JSONL/JSON 重算，含「判定类型学」表 |
| **要复跑实验** | [`evidence/REG/RUN.md`](evidence/REG/RUN.md) | 332 行；9 步 + 退出码 + 墙钟 + 11 条偏差 + 「本文件没有做什么」 |
| **要知道判据怎么定的** | [`PREREGISTRATION_REG_001.md`](PREREGISTRATION_REG_001.md) | 80 行（FROZEN，sha256 `d00212c3b393da86bdbf4f91424c640eed6be031a23460a4861412ba99ca14a5`） |
| **要查特征门（S-feat）** | [`evidence/REG/features_recheck.json`](evidence/REG/features_recheck.json) | **5,166/5,166** 行复现 `features_sha256`、失败 **0**（阈值 0.5%）；含 v4.5.0 manifest 的 **72/72** 来源核对 |
| **要查训练** | `evidence/REG/train_seed{0,1,2}.json` | 200 epoch 逐轮 loss、MAE、Pearson r、预测值分布、ckpt sha256 |
| **要查评测原始行** | `evidence/REG/eval_{greedy,stochastic}.jsonl` | 各 3,600 行（3 种子 × 4 窗口 × 300）；`invalid = false` 全通过 |
| **要机器可读的判定** | [`evidence/REG/analysis.json`](evidence/REG/analysis.json) | 1,384 行；`B_P1_stochastic` / `C_P2_greedy` / **`D_softmax_scale_degeneracy`** / `E_stop_conditions` |
| **要看跨轮并排** | [`../v5.2.0/evidence/XLADDER/CROSS_ROUND_5.md`](../v5.2.0/evidence/XLADDER/CROSS_ROUND_5.md) | 158 行（本批唯一跨轮文件；§5 明确写「v5.0.0 的 1.5833% 不可与 v4.5.0 比」） |
| **要看姊妹轮** | [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) · [v4.8.0](../v4.8.0/SUMMARY_FOR_DECISION.md) · [v5.1.0](../v5.1.0/SUMMARY_FOR_DECISION.md) · [v5.2.0](../v5.2.0/SUMMARY_FOR_DECISION.md) | 单锚点监督 / 视界翻倍 / 1,200 帧阶梯 / 零训练外推 |

## 2. 三十秒版本

- **改动**：目标 `1[alive_frames == H]` → **`alive_frames / H`**；损失 BCE → **SmoothL1(beta=0.1)**；其余全冻结；**无新引擎采集**。
- **数据**：v4.5.0 的 **5,166 状态 / 92,988 标签**；`y` 均值 **0.780659**，`y==1.0` 占 **54.5802%**、`y==0.0` 占 **0.1742%** ⇒ 标签一半顶天花板，**逐状态极差本来就小**。
- **硬门**：S-feat **5,166/5,166**、0 失败；S-fork **5/5**（前缀 2,165 / 0 不符、18 常量 18/18）；音频 **29/29 muted**；**9/9** 步 `rc = 0`；整轮 ≈ **17 min**。
- **P1 不成立**：stochastic **57/3,600 = 1.5833%**（CP95 [1.2013%, 2.0466%]）对阈值 **13.4444%**，率比 **0.1178**。
- **P2 不成立**：greedy **2/12 格、2/4 窗**（需 > 3 与 ≥ 3/4）；行池化 600/3,600 = 16.6667%，但只有 **2** 个不同结果 × 300 次重复；12 格 CP95 **2.0863%–48.4138%**。
- **真正的结论**：**stochastic 臂被接口适配毁掉** —— 回归值状态内极差 **0.19–0.22** vs v4.5.0 logits **5.18–6.25**（**24–32×**），T 仍 1.0 ⇒ `softmax(value/1.0)` 退化成近均匀（`p_max` 均值 0.0593–0.0605 对 0.0556；熵 2.8882–2.8887 对 `ln18` 2.8904，差 **0.0018** nats，`one_line` 写 0.0017）。
- **所以**：1.5833% **只能**与均匀基线 `C-fair` 1.1667% 比（单侧 Fisher **p = 0.1859**，α=0.05 不可区分）；**可比的是 greedy 的 2/12 vs 3/12**（argmax 对单调变换不变）。
- **训练侧没坏**：MAE 0.1153–0.1434（常数预测 0.2328–0.2928）、Pearson r 0.7745–0.8571、状态级 greedy 动作 17–18/18、逐候选 std ≥ 0.20。

## 3. 证据一览（`evidence/REG/`，物理 **11** 个文件；`manifest.json` 的 `files` 登记 **8** 个）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）[`PREREGISTRATION_REG_001.md`](PREREGISTRATION_REG_001.md) | P1（stochastic > 13.4444%）/ P2（格 > 3 且窗 ≥ 3/4）/ S-feat / S-fork / S-worse / S-ok |
| 保真门 D3 | `fidelity_d3.json` | 5/5 断言、前缀 2,165 / 0 不符、`R24` 18/18、`OK park=1 … frame=8663`、引擎 sha256 `691bfd77…`（**预注册 §4 清单之外额外附上**，`RUN.md` §12 偏差 2） |
| 特征门 S-feat | `features_recheck.json` | **5,166/5,166** 行复现、失败 0、`fail_fraction = 0.0`、目标分布、v4.5.0 的 72 个来源 sha256 交叉核对 |
| 训练 | `train_seed0.json` / `train_seed1.json` / `train_seed2.json` | 1,302 / 2,092 / 1,772 行；200 epoch loss（0.6753→0.0989 等）、MAE、r、预测分布、ckpt sha256 |
| 评测（P2） | `eval_greedy.jsonl`（3,600 行） | 12 格全部 `distinct_outcomes = 1`；成功格 (seed1,w12)、(seed1,w17) |
| 评测（P1） | `eval_stochastic.jsonl`（3,600 行） | 每格 `distinct_outcomes` 103–175（3,600 条真 episode，但分布近均匀） |
| 统计 | `analysis.json`、`ANALYSIS.md` | 判据结算、**`D_softmax_scale_degeneracy`**（六个尺度量 + 反解温度）、与 `RUN.md` 的 8 项核对（7 True / 1 False） |
| 清单 | `manifest.json` | 上述文件的 bytes/sha256 + `.tmp_v500_reg` 源路径 + 依赖版本 + `results`（含 `criterion.outcome = "S-worse"`） |
| 入口（同一版本目录） | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md)、[`README_INDEX.md`](README_INDEX.md) | 决策摘要（六节）+ 本索引；**在版本目录、不在本证据目录内** |

> 11 = 登记 8 + `manifest.json` + `analysis.json` + `ANALYSIS.md`（`manifest.json` 的 `files` 是**执行侧**发布清单，
> 不给自己与后续分析轮记账）。本次写作轮新增的两份（`SUMMARY_FOR_DECISION.md` / `README_INDEX.md`）放在**版本目录** `Document/Update/Alpha/v5.0.0/`，**不**计入 `evidence/REG/` 的 11。
> **一处必须知道的缺口**：`RUN.md` §8 依赖的三份 `sampler_shape*.json` **不在本目录**，只在 git-ignored 的 `.tmp_v500_reg/`（`ANALYSIS.md` §4 判 **False**）。

## 4. 复现命令（一条）

```powershell
python .tmp_analysis_48_52\analyze_48_52.py --only v500
```

脚本真实路径：`.tmp_analysis_48_52/analyze_48_52.py`（同目录还有 `common.py`、`r480.py`、`r500.py`、`r510.py`、`r520.py`、`cross5.py`、`outputs.sha256`、`README.md`、`run.log`）。
它**离线**运行（引擎启动 **0** 次），读本轮 `eval_*.jsonl` / `train_seed*.json` / `features_recheck.json` 重算本摘要与 `ANALYSIS.md` 的全部数字；除 `created_utc` 外逐字节确定。
**三点必须说明**：(i) 该目录属 `.gitignore` 的临时目录，若已被清理则**只能读 `analysis.json`，不能声称重算过**；
(ii) **本次写作没有运行它**（重跑会覆盖 `analysis.json` / `ANALYSIS.md`）；
(iii) 它**不能**重算 §3.1 的六个尺度量 —— 那需要过一遍 checkpoint 前向，而那些 checkpoint 在 `.tmp_v500_reg/ckpt/`（`RUN.md` §10.1 只记 sha256）。

## 5. 范围与红线

- **未修改** `touhou_rl/**`、`third_party/**`、`tools/rl/v43*.py`、`tools/rl/v45*.py`、任何既有版本目录与预注册；
  新增代码只有 `tools/rl/v500_reg_label.py`（sha256 `e76b9c17…`）。
- **只新增** `tools/rl/v500_reg_label.py`、`Document/Update/Alpha/v5.0.0/**`、`.tmp_v500_reg/**`；checkpoint 留在
  `.tmp_v500_reg/ckpt/seed{0,1,2}/reg.pt`（各 34,357 B，只登记 sha256：`948a7da6…` / `c9d57625…` / `c9e45119…`）。
- **未触碰** `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、`.tmp_v450_cf/**`（只读复用）、`/root/v400-data`、引擎二进制。
- **音频**：本轮自有目录 **29/29 muted、0 audible**；共享审计文件 `v4.3.1/evidence/R14/audio_cfg_audit.json` **未被覆盖**。
- **未** `git add` / `commit`，**未** `pkill`，**未**删除或移动任何资产；本轮引擎进程收尾 = **0**。
- **记录在案**：工作区里 `tools/rl/v450_cf_label.py` 在本轮完成后被外部改动（1,383→1,391 行、mtime 21:18:43），本轮在**当前字节**上重跑特征复算仍 5,166/5,166、0 不符（归属见 `SUMMARY_FOR_DECISION.md` §6.3 第 3 条）。
- **写作轮声明**：本文件与 `SUMMARY_FOR_DECISION.md` 由**纯写作轮**新增，没有启动引擎、没有改任何既有文件、没有 `git add/commit`。
