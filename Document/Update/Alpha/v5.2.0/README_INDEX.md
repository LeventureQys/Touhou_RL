# 索引 — v5.2.0 零训练外推到 1,200 帧预算（XLADDER-001，接手从这里开始）

> v5.2.0 做一件事：**不改学习器、不训练**，把两个**已冻结**的 checkpoint（`T` = v4.4.0 的终点化 RL、`S` = v4.5.0 的反事实监督）
> 直接放到 **600 决策（1,200 帧 = 20 s）预算**下评测，把 v5.1.0 的 `S-floor` 结论（「满段」这个二值终点在 20 s 上全 0）落成**可测量的终点**：
> **P1 = 平均存活决策数**（基线 74.8575）、**P2 = 达到 300 决策的比例**（基线 15/1,200 = 1.2500%）、P3 中位数、P4 尾部（描述性）。
> 基线 `C-fair` **复用 v5.1.0 的 1,200 条**、**不重跑**。运行器 `v432_fork_arm.py` **一字未改**。
> **结论：P1 与 P2 都成立 ⇒ `S-ok`；但「满段」仍是 6/10,800 = 0.0556% 的近似空集，且 `T` 的中位数低于基线（`R52` 反向）。**

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 六节：§0 一句话 → §2 判据表 → §3 有效性诊断 → §4 并排 → §5 能/不能声称 → §6 合规与冲突 |
| **要核某个数字** | [`evidence/XLADDER/ANALYSIS.md`](evidence/XLADDER/ANALYSIS.md) | 288 行；**10,800 行**原始 JSONL 逐行重算，含「三个终点必须分开写」与「刀刃性的确切位置」 |
| **要复跑实验** | [`evidence/XLADDER/RUN.md`](evidence/XLADDER/RUN.md) | 415 行；17 条命令 + 退出码 + 墙钟 + 9 条偏差 + 每格明细（§5.2/§6.2/§7.2） |
| **要知道判据怎么定的** | [`PREREGISTRATION_XLADDER_001.md`](PREREGISTRATION_XLADDER_001.md) | 94 行（FROZEN，sha256 `744259943d1e40ad7b120cf2341b58b1f5141e1df3eb860ca952376137f8c629`） |
| **要看跨轮并排（本批唯一）** | [`evidence/XLADDER/CROSS_ROUND_5.md`](evidence/XLADDER/CROSS_ROUND_5.md) | 158 行；哪些终点可比、哪些不可比，两代样本共享前缀的实测（`T` 104 / `S` 108 / `C-fair` 96 条） |
| **要查 ckpt 断言（S-ckpt）** | [`evidence/XLADDER/ckpt_assertions.json`](evidence/XLADDER/ckpt_assertions.json) | **6/6** 逐位匹配登记 sha256（`T` 从 v4.4.0 `RUN.md` §12 读、`S` 从 v4.5.0 `train_index.json` 读，不是手抄） |
| **要查唯一代码改动** | [`evidence/XLADDER/v450_cf_label.diff`](evidence/XLADDER/v450_cf_label.diff) + [`ab_compare.json`](evidence/XLADDER/ab_compare.json) | `+9/−1`（`--decisions`，默认仍 300）；默认中性 A/B **40/40** 差异 **[]**、均值 126.0250 / 126.0250、活满 300 的 9 / 9 |
| **要机器可读的判定** | [`evidence/XLADDER/analysis.json`](evidence/XLADDER/analysis.json) | 2,313 行；`B_arms` / `D_P1_mean` / `E_P2_reached_300` / `F_P3_median` / `G_P4_tail` / `H_validity_diagnostics` / `I_stop_conditions` |
| **要查发布与越界** | [`verify_publish.json`](evidence/XLADDER/verify_publish.json)、[`footprint.json`](evidence/XLADDER/footprint.json) | `passed = true`、`problems = []`、35 文件 / 10,800 行 / 6 ckpt / 本轮引擎进程 0；越界写入 2 个文件**全部不是本轮的** |
| **要看姊妹轮** | [v4.4.0](../v4.4.0/SUMMARY_FOR_DECISION.md) · [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) · [v4.8.0](../v4.8.0/SUMMARY_FOR_DECISION.md) · [v5.0.0](../v5.0.0/SUMMARY_FOR_DECISION.md) · [v5.1.0](../v5.1.0/SUMMARY_FOR_DECISION.md) | 终点化 RL（`T` 的来源）/ 反事实监督（`S` 的来源）/ 视界翻倍 / 回归目标 / 1,200 帧阶梯（基线来源） |

## 2. 三十秒版本

- **零训练**：直接评测 6 个冻结 checkpoint；`S-ckpt` **6/6** 逐位匹配；运行器未改。
- **P1 成立**：`T` 均值 **90.1172**、`S`-stochastic **127.8628** > 基线 **74.8575**（单侧置换 20,000 次、种子 0：两条臂 **p = 5e-05**，即 0/20,000 的 MC 地板）。
- **P2 成立**：`T` 达到 300 决策 **153/3,600 = 4.2500%**、`S` **504/3,600 = 14.0000%** > 基线 **15/1,200 = 1.2500%**（单侧 Fisher p = **6.31e-08** / **1.218e-47**）。
- ⇒ **`S-ok`**：「10 s 的技能可外推到 20 s 预算」，下一轮应在 1,200 帧上限下**训练**（不是继续外推）。
- **满段（活满 600 决策）几乎是空集**：基线 **0/1,200**、`T` **1/3,600**、`S` **5/3,600**；三臂合计 **6/10,800 = 0.0556%** ⇒ 这个终点**不能排序**。
- **必须并报的反向**：`T` 均值高于基线，但**中位数 46.0 < 基线 54.0**（`R52` 典型形态）；`S` 的两个统计量同向（127.8628 / 55.0）。
- **刀刃性的位置**：`S`-greedy（描述性）峰值只有 **397 决策**（差 203 = 406 帧 ≈ 6.8 s），12 格里 3 格越过 300、**9 格连 300 都到不了**。
- **两处偏差**：(a) `T` 实际是**策略自身采样**（逐格 `distinct_outcomes` 42–137），**不是**预注册括号里的 argmax；(b) `v450_cf_label.py` 只加了 `--decisions`（默认 300，A/B 40/40 差异 0）。
- **跨代唯一可比的桥复现了**：`T` 161→153、`S` 484→504、`S`-greedy 900→900、`C-fair` 14→15；条件存活率 P(600|300) 只有 `T` **0.6536%**、`S` **0.9921%**。

## 3. 证据一览（`evidence/XLADDER/`，物理 **39** 个文件；`manifest.json` 的 `published` 登记 **35** 个）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）[`PREREGISTRATION_XLADDER_001.md`](PREREGISTRATION_XLADDER_001.md) | P1 均值 / P2 达到 300 / P3 中位数 / P4 尾部 / S-fork / **S-ckpt** / S-ok / S-partial / S-fail |
| 冻结 ckpt 断言 | `ckpt_assert.py`、`ckpt_assertions.json` | 6/6 逐位匹配；登记值从**证据文件**里读（`T` ← v4.4.0 `RUN.md` §12、`S` ← v4.5.0 `train_index.json`） |
| 保真门 D3 | `fidelity_v520.json` | 5/5 断言、前缀 2,165 / 0 不符、`R24` 18/18、`OK park=1 … frame=8663` |
| 评测（P1/P2 主体） | `eval_T_seed{0,1,2}.jsonl`（各 1,200 行）、`eval_S_stochastic_seed{0,1,2}.jsonl`（各 1,200） | 每 (种子, 窗口) 300 条、`decisions_cap = 600`、`invalid = 0` |
| 评测（描述性） | `eval_S_greedy_seed{0,1,2}.jsonl`（各 1,200） | 12 格全部 `distinct = 1`（argmax 确定性；`n_eff = 12`） |
| 唯一代码改动的 A/B | `v450_cf_label.diff`、`ab_compare.json`、`ab_v450_decisions_before.jsonl`、`ab_v450_decisions_after.jsonl` | `+9/−1`；40/40 逐字段相同（22 字段比较、6 字段忽略、差异 `[]`） |
| 诊断 / 完整性 | `diagnostics.json`、`diagnostics.py` | 每文件 `decisions_cap` / 行数 / `invalid` / 行内 `ckpt_sha256` 的断言（`problems = []`）；`T` 行内**没有** `ckpt_sha256` |
| 越界与发布 | `footprint.json`、`footprint.py`、`verify_publish.json`、`verify_publish.py` | 冻结树里晚于标记的 2 个文件**不属于本轮**；发布后复核 `passed = true` |
| 统计 | `analysis.json`、`ANALYSIS.md` | 10,800 行逐行重算、三个终点分开写、条件存活率、与 `RUN.md` 的 5 项核对 |
| 跨轮 | `CROSS_ROUND_5.md` | 600 帧代 × 1,200 帧代并排；**可比 / 不可比**逐项写清；两代共享前缀的实测 |
| 环境/合规 | `preflight.json`、`audio_cfg_audit_self.json`、`audit_audio_self.py`、`status.txt`、`status.sh`、`exec.sh`、`commands.tsv` | 引擎 `691bfd77…`；**41/41 muted**；本轮引擎进程 0；17 条命令（含 2 行 `rc=2` 的失败尝试原样保留） |
| 其他工具 | `make_run_md.py`、`peek.py`、`peek_diag.py`、`survivors.py` | `RUN.md` 生成器、A/B 与活满段逐条清单等本轮自用脚本 |
| 清单 | `manifest.json` | `published_count 35` + 只读输入/ckpt 的 sha256 + `counts`（`episode_rows 10800`、`episode_files 9`、`python_scripts 10`） |
| 入口（同一版本目录） | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md)、[`README_INDEX.md`](README_INDEX.md) | 决策摘要（六节）+ 本索引；**在版本目录、不在本证据目录内** |

> 39 = `published` 35 + `analysis.json` + `ANALYSIS.md` + `CROSS_ROUND_5.md` + `manifest.json`。
> 本次写作轮新增的两份（`SUMMARY_FOR_DECISION.md` / `README_INDEX.md`）放在**版本目录** `Document/Update/Alpha/v5.2.0/`，**不**计入 `evidence/XLADDER/` 的 39。

## 4. 复现命令（一条）

```powershell
python .tmp_analysis_48_52\analyze_48_52.py --only v520
```

跨轮文件要跑**整批**（不带 `--only`）：

```powershell
python .tmp_analysis_48_52\analyze_48_52.py
```

脚本真实路径：`.tmp_analysis_48_52/analyze_48_52.py`（同目录还有 `common.py`、`r480.py`、`r500.py`、`r510.py`、`r520.py`、`cross5.py`、`outputs.sha256`、`README.md`、`run.log`）。
它**离线**运行（引擎启动 **0** 次），读 9 份 `eval_*.jsonl`（10,800 行）+ `cfair_1200.jsonl` 与 600 帧侧原始 JSONL 重算本摘要、`ANALYSIS.md` 与 `CROSS_ROUND_5.md` 的全部数字；除 `created_utc` 外逐字节确定。
**三点必须说明**：(i) 该目录属 `.gitignore` 的临时目录，若已被清理则**只能读 `analysis.json` / `CROSS_ROUND_5.md`，不能声称重算过**；
(ii) **本次写作没有运行它**（重跑会覆盖 `analysis.json` / `ANALYSIS.md` / `CROSS_ROUND_5.md`）；
(iii) 不带 `--only` 会同时重写 v4.8.0 / v5.0.0 / v5.1.0 的产物。

## 5. 范围与红线

- **未修改** `tools/rl/v432_fork_arm.py`（sha256 `ae43ec9c…`，本轮**未改**）、`touhou_rl/**`、`third_party/**`、任何既有版本目录与预注册。
  **唯一**的代码改动是 `tools/rl/v450_cf_label.py` 的 `--decisions`（`b18ce904… → 978c7cca…`，`+9/−1`），已用 **40/40 默认中性 A/B** 证明默认行为不变。
- **只新增** `Document/Update/Alpha/v5.2.0/**` 与 `.tmp_v520_x/**`；**没有新 checkpoint**（零训练，6 个输入 ckpt 只读，
  sha256 `45915385…` / `5ddace76…` / `dd2b54c5…`（`T`）与 `4abee069…` / `a93746bb…` / `c69960fc…`（`S`））。
- **未触碰** `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、`.tmp_v440_term/**`、`.tmp_v450_cf/**`（只读）、`/root/v400-data`、引擎二进制（sha256 `691bfd77…`）。
- **音频**：本轮自有目录 **41/41 muted、0 audible**；审计脚本复用 `v431_audio_cfg_audit.py::decode` 但**不调用其 `main()`** ⇒ `v4.3.1/evidence/R14/audio_cfg_audit.json` 未被覆盖。
- **未** `git add` / `commit`，**未** `pkill -f`，**未**删除或移动任何资产；本轮引擎进程收尾 **0**（`status.json` 里 total 1 的那个属另一代理的 `.tmp_v530_t20`）。
- **记录在案**：`footprint.json` 发现冻结树里晚于本轮标记的 2 个文件（`v5.0.0/evidence/REG/{manifest.json,RUN.md}`），**属于本轮的 0 个**（同窗口另一代理写入）；`pass = true`。
- **写作轮声明**：本文件与 `SUMMARY_FOR_DECISION.md` 由**纯写作轮**新增，没有启动引擎、没有改任何既有文件、没有 `git add/commit`。
