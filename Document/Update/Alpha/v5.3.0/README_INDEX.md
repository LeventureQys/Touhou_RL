# 索引 — v5.3.0 在 600 决策预算下训练（T20-001，接手从这里开始）

> v5.3.0 只做一件事：把**训练预算/段长**从 **300 决策（600 帧）** 抬到 **600 决策（1,200 帧 = 20 s）**，
> 学 **dense（repair）奖励**（每存活决策 `+1`、returns-to-go γ=0.99、逐 episode 标准化），**随机初始化**、**不用 BC**；3 × 4,000 episode。
> 评测与 v5.2.0 **同口径**（600 决策 / dev 窗口 11,12,17,18 / 每格 300 条 / 起点 frame 8663），基线 `C-fair` **复用 v5.1.0 的 1,200 条、不重跑**。
> **运行器一字未改**、**零代码改动**、**零统计推断落在 `RUN.md` 里**（判定全在独立分析侧）。
> **结论：P1 成立（均值 112.2333），P2 不成立（达到 300 决策 0.5000% < 1.2500%），S-collapse 未触发但 seed0 准塌缩 ⇒ 总体落在「预注册未覆盖」，无法判定。**

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 六节：§0 一句话 → §1 改动 → §2 判据表 → §3 有效性诊断 → §4 并排 → §5 能/不能声称 → §6 合规与冲突 |
| **要核某个数字** | [`evidence/T20/ANALYSIS.md`](evidence/T20/ANALYSIS.md) | 242 行；**15,600 行**原始 JSONL 逐行重算，含「均值↑但阈值率↓」的形状表与 12 格折扣 |
| **要复跑实验** | [`evidence/T20/RUN.md`](evidence/T20/RUN.md) | 215 行；**8** 条命令 + 退出码 + 墙钟 + **12** 条偏差 + 12 格逐格表（§4.1）与训练曲线（§3.1） |
| **要知道判据怎么定的** | [`PREREGISTRATION_T20_001.md`](PREREGISTRATION_T20_001.md) | 89 行（FROZEN，sha256 `5005580fb9749f0adb6e64f37bc320662920fc6b4fa9412272c0da5b2b9017f4`） |
| **要机器可读的判定** | [`evidence/T20/analysis.json`](evidence/T20/analysis.json) | 2,443 行；`C_P1_mean` / `D_P2_reached_300` / `E_P3_full_and_cells` / `F_training_curve` / `G_vs_v520` / `H_validity_diagnostics` / `I_stop_conditions` / `J_claims` / `verdicts` |
| **要完整性断言（不做推断）** | [`evidence/T20/diagnostics.json`](evidence/T20/diagnostics.json) | 1,176 行；每文件 `decisions_cap` / 行数 / `invalid` / distinct / 单值计数；`inference: none` |
| **要查产物与 sha256** | [`evidence/T20/manifest.json`](evidence/T20/manifest.json) | 发布 **14** 个文件 + 3 个新 checkpoint + 7 个只读参照（`C-fair` 1 份、v5.2.0 `T`/`S` 6 份） |
| **要查音频/环境合规** | [`evidence/T20/audio_cfg_audit_self.json`](evidence/T20/audio_cfg_audit_self.json) + [`preflight.py`](evidence/T20/preflight.py) | **25/25 muted、0 audible**；四字段全 0；引擎/运行器 sha256 与预期一致 |
| **要看姊妹轮** | [v4.4.0](../v4.4.0/SUMMARY_FOR_DECISION.md) · [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) · [v5.1.0](../v5.1.0/README_INDEX.md) · [v5.2.0](../v5.2.0/SUMMARY_FOR_DECISION.md) · [v5.4.0](../v5.4.0/SUMMARY_FOR_DECISION.md) | `T` 来源 / `S` 来源 / 基线来源 / 同口径免训练外推（直接对照） / 30 s 的下一级阶梯 |

## 2. 三十秒版本

- **单因子 = 训练预算**：每 episode **600 决策 = 1,200 帧**；dense（repair）奖励、随机初始化、3 × 4,000 episode；dev 3 × 4 × 300 = 3,600 条，**采样执行**。
- **P1 成立**：池化均值 **112.2333**（n = 3,600，右删失于 600，0 条达上限）> 基线 **74.8575**，差 **+37.3758**；单侧置换 20,000 次、种子 0，**p = 4.99975e-05**（0/20,000 ⇒ MC 地板）；**中位数 92.0 > 54.0**（未反转）。
- **P2 不成立**：达到 300 决策 **18/3,600 = 0.5000%** < 基线 **15/1,200 = 1.2500%**；Fisher（A > B）**p = 0.997101**；反向（A < B，非预注册）**p = 0.00823541**；**CP95 [0.2966%, 0.7891%] 整个在基线之下**。
- **满段仍是 0**：dev **0/3,600**、训练流 **5/12,000 = 0.0417%**；观测到的最大存活 **527** 决策（差 73）。
- **S-collapse 未触发（0/12 单值格）但准塌缩**：seed0 四格只有 **4 / 3 / 3 / 7** 个取值、众数占比 **96.67%–97.67%**、4/12 格众数占比 ≥ 90%。
- **总体 = 预注册未覆盖**：P1 成立 + P2 不成立落在 `S-ok` / `S-worse` / `S-collapse` 之外，本轮预注册**缺 `S-partial` 分支** ⇒ **无法判定**。
- **机制（同一批数据的形状）**：`P(<100)` **81.67% → 52.86%**、`P(100–250)` **15.75% → 46.25%**、`P(≥250)` **2.58% → 0.89%**、`P(≥300)` **1.25% → 0.50%**。dense 奖励买的是**更高的地板**，不是更长的天花板；均值升是因为左尾缩得比右尾快。
- **必须同时报的折扣**：**ICC = 0.6581**、设计效应 **197.8**、n_eff **18.2**（名义 3,600）；**12 格 对 4 格精确置换 p = 0.114286**；窗口符号检验 **4/4** 但下限 **p = 0.0625**；**3 个种子里只有 2/3 高于基线**（**seed1 = 65.4533 低于基线**，池化通过由 seed0 = 182.9933 主导）。
- **不能归因**：与 v5.2.0 `T`/`S` 的差异同时混着**训练预算**与**学习器**两个因子。

## 3. 证据一览（`evidence/T20/`，物理 **17** 个文件；`manifest.json` 的 `published` 登记 **14** 个）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）[`PREREGISTRATION_T20_001.md`](PREREGISTRATION_T20_001.md) | P1 均值 / P2 达到 300 / P3 满段 / **S-fork / S-collapse / S-worse / S-ok**（**缺** P1∧¬P2 分支） |
| 训练流 | `train_seed{0,1,2}.jsonl`（各 **4,000** 行） | 12,000 episode；池化均值 96.6211、中位 56.0、满段 **5**、≥300 **348（2.900%）** |
| 评测（P1/P2 主体） | `eval_armA_seed{0,1,2}.jsonl`（各 **1,200** 行） | 12 个 (policy seed, 窗口) 格、每格 300 条、`decisions_cap = 600`、`invalid = 0` |
| 保真门 D3 | （在 `RUN.md` §2；报告 `fidelity_v530.json` sha256 `4e0a2961e4780ec4473aac469b801abf14d2c37092a826ebc7f79500dd1442b1`，留在 `.tmp_v530_t20/`） | 5/5 断言、前缀 **2,165** 点 / **0** 不符、`R24` 18/18、`OK park=1 … frame=8663` |
| 诊断 / 完整性 | `diagnostics.json`、`diagnostics.py` | 每文件 `decisions_cap` / 行数 / `invalid` / distinct / 单值计数；**不做任何检验** |
| 统计 | `analysis.json`、`ANALYSIS.md` | 15,600 行逐行重算；P1 两种自助单位、12 格精确置换、ICC/设计效应、形状表、训练曲线、`RUN.md` 330/330 核对 |
| 执行与命令 | `exec.sh`（已发布）；`commands.tsv` 与 `deviations.json` 留在 `.tmp_v530_t20/` | **8** 条命令（`commands.tsv` 表头 + 8 行）、退出码全 **0**、墙钟合计 **3,693.115 s** |
| 环境/合规 | `preflight.py`、`audio_cfg_audit_self.json`、`audit_audio_self.py` | 引擎 `691bfd77…`、运行器 `ae43ec9c…`（未改）；**25/25 muted、0 audible** |
| 生成器 | `make_run_md.py` | 从原始产物生成 `RUN.md`，**没有手抄数字** |
| 清单 | `manifest.json` | `published` **14** + `kept_in_tmp` **3 ckpt** + `read_only_references` **7** |
| 入口（版本目录，不在本证据目录内） | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md)、[`README_INDEX.md`](README_INDEX.md) | 决策摘要（六节）+ 本索引 |

> **17** = `published` 14 + `manifest.json` + `analysis.json` + `ANALYSIS.md`。
> 本次写作轮新增的两份（`SUMMARY_FOR_DECISION.md` / `README_INDEX.md`）放在**版本目录** `Document/Update/Alpha/v5.3.0/`，**不**计入 `evidence/T20/` 的 17。
> **本轮缺两份复核产物**：没有 `verify_publish.json`、没有 `footprint.json`（v5.2.0 两者都有；v5.4.0 有 `verify_publish.json`、用 `runner_watch.json` 代替越界审计）；替代证据是 `manifest.json` 14/14 sha256 经独立重算一致 + `RUN.md` §7 的自述。

## 4. 复现命令（一条）

```powershell
python .tmp_analysis_53\analyze_t20.py
```

- 写出：`Document/Update/Alpha/v5.3.0/evidence/T20/analysis.json`、`.../ANALYSIS.md`、`.tmp_analysis_53/run.log`；
- **离线**运行（`scope.engine_runs = 0`，纯 `numpy`/`scipy` 读 JSONL/JSON），**除 `created_utc` 外逐字节确定**：置换固定 `seed=0`（20,000 次）、bootstrap 固定 `seed=1`/`seed=2`、格级置换为**穷举** 1,820 种；
- 它同时**重算出了 v5.2.0 已发布的两个置换 p 值**（`T`/`S` 都是 4.999750012e-05，差 15.2597222222 / 53.0052777778）作为自检，证明两轮用的是同一套推断代码。

**三点必须说明**：(i) `.tmp_analysis_53/` 属临时目录（已被 `.gitignore`），当前存在（`analyze_t20.py` 125,976 字节 + `determinism_check.py` + `run.log`），若被清理则**只能读 `analysis.json` / `ANALYSIS.md`，不能声称重算过**；
(ii) **本次写作没有运行它**（重跑会覆盖 `analysis.json` / `ANALYSIS.md`）；
(iii) 想复跑**实验**（而不是重算）看 `evidence/T20/exec.sh` 里的 8 条命令，它们需要 WSL + 引擎 + 私有 data 目录，属本机资产。

## 5. 范围与红线

- **未修改** `tools/rl/v432_fork_arm.py`（sha256 `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b`，与 v4.3.3/v4.4.0/v5.1.0 发布值相同）、`touhou_rl/**`、`third_party/**`、任何既有版本目录与预注册。**本轮零代码改动**。
- **只新增** `.tmp_v530_t20/**` 与 `Document/Update/Alpha/v5.3.0/**`；新增 **3** 个 checkpoint（`t20_seed{0,1,2}.pt`，各 34,609 字节，`matches_eval_loaded_policy = true`）。
- **未触碰** `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、`.tmp_v440_term/**`、`.tmp_v450_cf/**`、`/root/v400-data`、引擎二进制（`691bfd77…`）。
- **音频**：本轮自有目录 **25/25 muted、0 audible**、四字段全 0、`size_errors []`；审计脚本复用 `v431_audio_cfg_audit.py::decode` 但**不调用其 `main()`** ⇒ 既有审计 JSON 未被覆盖。
- **未** `git add` / `commit`，**未** `pkill -f`，**未**删除或移动任何资产；收尾时 `--data-dir` 过滤下本轮引擎进程 **0**（机器上 27 个属更晚的 `.tmp_v540_x30`，未触碰）。
- **记录在案**：训练期有另一轮的引擎树（`.tmp_v520_x`）并发跑，本轮未碰、未停；墙钟含该 CPU 竞争。工作树在本轮开始前已是脏的（100+ 项）。
- **写作轮声明**：本文件与 `SUMMARY_FOR_DECISION.md` 由**纯写作轮**新增，没有启动引擎、没有改任何既有文件、没有 `git add/commit`。
