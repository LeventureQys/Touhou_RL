# 索引 — v4.8.0 标签视界 120→240 帧（HZ-001，接手从这里开始）

> v4.8.0 只做一件事：**把标签视界从 120 帧提到 240 帧**（`safe = 候选在 H 帧内不死`），其余与 v4.5.0 完全一致
> —— 同一锚点 **frame 8663**、同一 4 个训练窗口 13–16、同一 3 轮 DAgger、同一 3 个训练种子、同一 4 个 dev 窗口 11/12/17/18、
> 同一 600 帧 / 300 决策评测口径。附带一个**声明的实现改动**：标签器由串行改成并行（≤ 18 个 child 同时存活）。
> 引擎零改动；新增代码只有 `tools/rl/v480_hz_label.py`，训练与评测直接跑 v4.5.0 自己的 `--mode train` / `--mode eval`。
> **结论：`S-worse`（P1 不成立且反向）。**

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 六节：§0 一句话 → §2 判据表 → §3 有效性诊断 → §4 并排 → §5 能/不能声称 → §6 合规与冲突 |
| **要核某个数字** | [`evidence/HZ/ANALYSIS.md`](evidence/HZ/ANALYSIS.md) | 176 行；每个数字从原始 JSONL/JSON 重算，未引用 `RUN.md` 的转述 |
| **要复跑实验** | [`evidence/HZ/RUN.md`](evidence/HZ/RUN.md) | 563 行；15 步 + 退出码 + 墙钟 + 15 条偏差 + 7 条异常 |
| **要知道判据怎么定的** | [`PREREGISTRATION_HZ_001.md`](PREREGISTRATION_HZ_001.md) | 94 行（FROZEN，sha256 `5780ee5ae97d601b5507963e4e3ce7e882918ef2c5f48a766eb234fdb2615784`） |
| **要查标签本身** | `evidence/HZ/labels_round{0,1,2}.jsonl` + [`labels_stats.json`](evidence/HZ/labels_stats.json) | **5,798 状态 / 104,364 标签**；逐行 `H=240`、`parallel=18` |
| **要查训练** | [`evidence/HZ/train_index.json`](evidence/HZ/train_index.json) + `train/seed{S}_round{R}.json` | 9 次训练（200 epoch、BCE、train acc、ckpt sha256、34,387 B） |
| **要核对标签器** | [`evidence/HZ/labeller_selfcheck.json`](evidence/HZ/labeller_selfcheck.json) + [`labeller_selfcheck_v450.json`](evidence/HZ/labeller_selfcheck_v450.json) | H=600 的 **18/18**，两条独立路径（本轮并行标签器 + v4.5.0 冻结 CLI） |
| **要核对串行/并行等价** | [`evidence/HZ/parallel_vs_serial_tags.json`](evidence/HZ/parallel_vs_serial_tags.json) | 22 状态 / **396/396** 条候选标签逐位相同 + 逐状态墙钟 |
| **要机器可读的判定** | [`evidence/HZ/analysis.json`](evidence/HZ/analysis.json) | 1,363 行；`B_P1_stochastic` / `C_P2_greedy` / `D_validity_diagnostics` / `E_stop_conditions` |
| **要看跨轮并排** | [`../v5.2.0/evidence/XLADDER/CROSS_ROUND_5.md`](../v5.2.0/evidence/XLADDER/CROSS_ROUND_5.md) | 158 行（本批唯一跨轮文件，逐行从各轮原始 JSONL 重算） |
| **要看姊妹轮** | [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) · [v4.6.0](../v4.6.0/SUMMARY_FOR_DECISION.md) · [v5.0.0](../v5.0.0/SUMMARY_FOR_DECISION.md) · [v5.1.0](../v5.1.0/SUMMARY_FOR_DECISION.md) · [v5.2.0](../v5.2.0/SUMMARY_FOR_DECISION.md) | 单锚点监督 / 多锚点 / 回归目标 / 1,200 帧阶梯 / 零训练外推 |

## 2. 三十秒版本

- **改动**：标签视界 **H 120 → 240 帧**（= 40 决策）；附带把标签器从串行改成并行（≤ 18 child），预注册声明「语义不变」。
- **标签**：**5,798 个状态 / 104,364 条候选标签**（v4.5.0：5,166 / 92,988，**+12.23%**）；safe 率 **0.5458 → 0.3313**、全 safe 状态 **57 → 0** ⇒ 视界翻倍同时让标签**变难**。
- **硬门**：自检 **18/18**（H=600）；串行 vs 并行 **22/22 状态、396/396 标签逐位相同**（且与 v4.5.0 自己的 `label_state` 396/396）；D3 保真 **5/5**（前缀 2,165 / 0 不符 / PARK frame=8663）；音频 **68/68 muted**；**28/28** 步 `rc = 0`。
- **P1 反向**：stochastic **284/3,600 = 7.8889%**（CP95 [7.0289%, 8.8180%]）对 v4.5.0 的 **13.4444%**，率比 **0.5868**、差 **−5.5556 pp** ⇒ **P1 不成立**。
- **P2 两条不成立**：(a) **2/4** 窗口（需 ≥3/4）、(c) **3** 个成功格（需 >3）；(b) 成立：**2/3** 种子 ⇒ **P2 不成立** ⇒ 命中 **`S-worse`**。
- **最该记住的机械事实**：greedy **900/3,600 = 25.0000%** 只是 **3/12 格、2/4 窗**的 300 次重复（`n_eff = 12`、deff = 300）；且成功窗口**从 {w12, w17} 换成 {w17, w18}**（w12 300/900→0/900、w18 0/900→300/900）—— 计数条款 (a)(c) 对这件事**零分辨力**。
- **并行不省时**：22 状态对照 **0.927×**（1.9704 → 2.1264 s/状态，慢 7.9%）；生产 **1.4262 s/状态**是预注册目标 0.25 s 的 **5.70×**，引擎时间 **8,269.4 s = 137.8 min**。机械原因：一个 parked 父进程只有一条 CHILD 请求/应答通道，两种模式发同 8,694 条线命令，只差顺序。

## 3. 证据一览（`evidence/HZ/`，物理 **28** 个文件；`manifest.json` 登记 **25** 个）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）[`PREREGISTRATION_HZ_001.md`](PREREGISTRATION_HZ_001.md) | P1（stochastic > 13.4444%）/ P2(a)(b)(c) / S-label / S-fork / S-worse / S-ok |
| 保真门 D3 | `fidelity_d3.json`（26,563 B） | 5/5 断言、前缀 2,165 / 0 不符、`R24` 18/18、`OK park=1 … frame=8663`、`engine_sha256_match = true` |
| 标签器门 | `labeller_selfcheck.json`、`labeller_selfcheck_v450.json`、`labeller_selfcheck_v450_wrapper.json` | H=600、window 12、两条路径都 **18/18**、`all_pass = true` |
| 并行等价门 | `parallel_vs_serial_tags.json`（74,127 B） | 22/22 状态、**396/396** 标签、逐状态串行/并行墙钟（0.927×） |
| 标签 | `labels_round0.jsonl`（1,202 行）、`labels_round1.jsonl`（2,030）、`labels_round2.jsonl`（2,566） | 每行 18 个 `safe` + `alive_frames` + `obs` + child 生命周期；`H=240`、`parallel=18` |
| 标签统计 | `labels_stats.json` | 逐轮/逐窗口状态数、safe 率、safe 计数直方图、`alive_frames` 分布、单状态成本 |
| 训练 | `train/seed{0,1,2}_round{0,1,2}.json`、`train_index.json` | 9 次训练（200 epoch 曲线、最终 BCE、train acc、ckpt sha256） |
| 评测（P1） | `eval_stochastic.jsonl`（3,600 行）、`eval_stochastic_summary.json` | 3 种子 × 4 窗口 × 300；格内 `distinct_outcomes` 47–128 |
| 评测（P2） | `eval_greedy.jsonl`（3,600 行）、`eval_greedy_summary.json` | 12 格全部 `distinct_outcomes = 1`（每格 300 行是同一条轨迹） |
| 统计 | `analysis.json`、`ANALYSIS.md` | P1 + 反向 Fisher、P2 三条款、格级 vs 行池化区间（18.1026×）、窗口换组、串行/并行成本、与 `RUN.md` 的 7 项核对 |
| 合规 | `audio_audit.json` | **68/68 muted、0 audible、0 errors**（只扫本轮自己的树） |
| 清单 | `manifest.json`（25 条） | 逐文件 sha256 / 字节数 / 源路径 / `identical_to_source`；9 个 checkpoint 的 sha256 |
| 入口（同一版本目录） | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md)、[`README_INDEX.md`](README_INDEX.md) | 决策摘要（六节）+ 本索引；**在版本目录、不在本证据目录内** |

> 28 = 登记 25 + `analysis.json` + `ANALYSIS.md` + `manifest.json`（清单不能给自己记账）。
> 本次写作轮新增的两份（`SUMMARY_FOR_DECISION.md` / `README_INDEX.md`）放在**版本目录** `Document/Update/Alpha/v4.8.0/`，**不**计入 `evidence/HZ/` 的 28。

## 4. 复现命令（一条）

```powershell
python .tmp_analysis_48_52\analyze_48_52.py --only v480
```

脚本真实路径：`.tmp_analysis_48_52/analyze_48_52.py`（同目录还有 `common.py`、`r480.py`、`r500.py`、`r510.py`、`r520.py`、`cross5.py`、`outputs.sha256`、`README.md`、`run.log`）。
它**离线**运行（引擎启动 **0** 次），读本轮原始 JSONL/JSON 重算本摘要与 `ANALYSIS.md` 里的全部数字；除 `created_utc` 外逐字节确定。
**三点必须说明**：(i) 该目录属 `.gitignore` 的临时目录，若已被清理则**只能读 `analysis.json`，不能声称重算过**；
(ii) **本次写作没有运行它**（任务要求不改既有文件，重跑会覆盖 `analysis.json` / `ANALYSIS.md`）；
(iii) 不带 `--only v480` 会把 v5.0.0 / v5.1.0 / v5.2.0 的产物一并重写。

## 5. 范围与红线

- **未修改** `touhou_rl/**`、`tools/rl/v43*.py`、`tools/rl/v45*.py`、`Document/Update/Alpha/{v4.3.1,v4.3.2,v4.3.3,v4.4.0,v4.5.0,v4.6.0,v5.*}/**`、任何预注册；
  `v450_cf_label.py`（`b18ce904…`）与 `v432_fork_arm.py`（`ae43ec9c…`）的 sha256 与运行前相同。
- **本轮只新增** `tools/rl/v480_hz_label.py`、`Document/Update/Alpha/v4.8.0/evidence/HZ/**`、`.tmp_v480_hz/**`；
  checkpoint 留在 `.tmp_v480_hz/ckpt/seed{0,1,2}/round{0,1,2}.pt`（9 个，各 34,387 B，只登记 sha256）。
- **未触碰** `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、`/root/v400-data`、既有 checkpoint 与引擎二进制（引擎 sha256 `691bfd77…`）。
- **音频**：本轮私有目录 **68/68 muted、0 audible**；共享审计脚本（会写死 `v4.3.1/evidence/R14/audio_cfg_audit.json`）**未运行**。
- **未** `git add` / `commit`，**未** `pkill`，**未**删除或移动任何资产；本轮引擎进程收尾 = **0**。
- **记录在案**：本轮进行中另有实验在跑（`.tmp_v500_reg` / `.tmp_v470_bcrl` / `.tmp_v460_ma`，load 3.4–7.3），**只影响计时**。
- **写作轮声明**：本文件与 `SUMMARY_FOR_DECISION.md` 由**纯写作轮**新增，没有启动引擎、没有改任何既有文件、没有 `git add/commit`。
