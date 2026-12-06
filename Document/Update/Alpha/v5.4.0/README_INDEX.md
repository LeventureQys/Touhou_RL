# 索引 — v5.4.0 零训练外推到 30 s / 900 决策（XLADDER-30S-001，接手从这里开始）

> v5.4.0 只做一件事：把免训练外推的预算从 **600 决策（1,200 帧 = 20 s）** 推到 **900 决策（1,800 帧 = 30 s）**，
> 用**同一套可排序终点**（P1 均值 / P2 达到 600 / P3 达到 300 / P4 描述性）重测，并把**同预算基线** `C-fair` 在本轮**实测**一遍。
> **零训练、零代码改动**：`T` = v4.4.0 的 3 份终点化 RL checkpoint，`S` = v4.5.0 的 3 份反事实监督 checkpoint（只读，**6/6** sha256 断言通过），`S`-greedy 作描述性（每格 1 条、n = 12）。
> **结论：P1 只在 episode 级成立（格级 / 窗口级都不显著），P2 按 `S-floor` 降级后只剩 1 bit，P3 成立且稳固，满段 900 = 0；判定 = `S-ok（经 S-floor 降级）`。**

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 六节：§0 一句话 → §1 改动 → §2 判据表 → §3 有效性诊断 → §4 并排 → §5 能/不能声称 → §6 合规与冲突 |
| **要核某个数字** | [`evidence/XL30/ANALYSIS.md`](evidence/XL30/ANALYSIS.md) | 422 行；**8,412 行**原始 JSONL 逐行重算，含「推断单位逐级放宽」「基线为何逐字段相同」「两代共享前缀」 |
| **要复跑实验** | [`evidence/XL30/RUN.md`](evidence/XL30/RUN.md) | 445 行；**17** 条命令 + 退出码 + 墙钟 + **10** 条偏差 + 四臂逐格表（§4–§7） |
| **要知道判据怎么定的** | [`PREREGISTRATION_XLADDER_30S_001.md`](PREREGISTRATION_XLADDER_30S_001.md) | 84 行（FROZEN，sha256 `6fef69b7558473698daf644d4d059fd2654427618af5fd846fe4d05aa912cc8c`） |
| **要机器可读的判定** | [`evidence/XL30/analysis.json`](evidence/XL30/analysis.json) | 4,604 行；`C_P1_mean` / `C2_inference_units` / `D_P2_reached_600` / `E_P3_reached_300` / `F_P4_descriptive` / `G_baseline_reproduction` / `H_cross_round` / `I_stop_conditions` / `J_claims` / `verdicts` |
| **要查 ckpt 断言（S-ckpt）** | [`evidence/XL30/ckpt_assertions.json`](evidence/XL30/ckpt_assertions.json) | **6/6** 逐位匹配 v5.2.0 登记表**及**上游登记表（`T` ← v4.4.0 `RUN.md` §12、`S` ← v4.5.0 `train_index.json`，三方一致） |
| **要查基线是不是同一批样本** | [`evidence/XL30/baseline_repro.json`](evidence/XL30/baseline_repro.json) | 1,200 行 × 13 个结果字段，**差异 0 条**；`max_return` 两侧都是 486 |
| **要查 ≥600 的逐条 episode** | [`evidence/XL30/RUN.md`](evidence/XL30/RUN.md) §8.1 + [`analysis.json`](evidence/XL30/analysis.json) `F_P4_descriptive` | 共 **5** 条（`S` 4、`T` 1），最长 **649** 决策 |
| **要查发布与越界** | [`evidence/XL30/verify_publish.json`](evidence/XL30/verify_publish.json)、[`manifest.json`](evidence/XL30/manifest.json)、[`runner_watch.json`](evidence/XL30/runner_watch.json) | `passed = true`、`problems []`；**20** 个发布文件 / 只读输入 **16** / `missing []`；运行器被外部进程重写的**时间线** |
| **要查音频/进程合规** | [`evidence/XL30/audio_cfg_audit_self.json`](evidence/XL30/audio_cfg_audit_self.json)、[`status.json`](evidence/XL30/status.json) | **41/41 muted、0 audible**；收尾 `th08_modern_total 9 / mine 0`、`passed true` |
| **要看姊妹轮** | [v5.2.0](../v5.2.0/SUMMARY_FOR_DECISION.md) · [v5.3.0](../v5.3.0/SUMMARY_FOR_DECISION.md) · [v4.4.0](../v4.4.0/SUMMARY_FOR_DECISION.md) · [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) · [v5.1.0](../v5.1.0/README_INDEX.md) | 20 s 那一级（直接前驱）/ 600 决策训练 / `T` 来源 / `S` 来源 / 冻结基线来源 |

## 2. 三十秒版本

- **零训练、零代码改动**：`training_episodes = 0`、`code_changes_this_round.files_changed = []`；**17** 条命令全 `rc = 0`；**20** 个发布文件 sha256 全对。
- **P1 成立（仅 episode 级）**：`T` 均值 **89.9475**（**+15.0900**）、`S` **125.6944**（**+50.8369**）> 基线 **74.8575**；置换 20,000 次、种子 0，两臂 **p = 4.99975e-05**（0/20,000 ⇒ MC 地板）。
- **但单位一放宽就不显著**：**(种子,窗口) 16 格穷举置换 p = 0.2489(T) / 0.1060(S)**；**格自助 T 区间 [−9.5754, 40.5256] 含 0**；**4 窗口符号检验 T 2/4（p = 0.6875）、S 3/4（p = 0.3125）** ⇒ **不能声称「典型窗口上更好」**。
- **P2 成立但只剩 1 bit**：基线达到 600 决策 = **0/1,200** ⇒ `S-floor` **降级**；`T` **1/3,600**、`S` **4/3,600**。**机械 Fisher 只披露不用**（`T` p = **0.75**、`S` p = **0.3162744**）；**替代标尺 = 基线 CP95 上界 0.3069%**。
- **P3 成立且稳固**：`T` **4.2222%**（Fisher **7.74124e-08**）、`S` **13.7222%**（**2.30746e-46**）vs 基线 **1.2500%**；但窗口 17 独自贡献 `T` 72/900、`S` 271/900。
- **满段 900 = 0（四条臂全 0）**；**≥600 共 5 条**（最长 `T` **649**、`S` 604）；条件存活率 P(600 | 300) = `T` **0.6579%**、`S` **0.8097%**、`B` **0%**。
- **`T` 的 `R52` 反向**：均值升但**中位数 46.0 < 基线 54.0**；且 `T` **只有 2/3 个种子**高于基线（seed2 = **70.0742** 低于 74.8575）。
- **900 决策基线与 600 决策基线逐字段相同（0 差异）**——这是**结构性必然**（固定动作流 + 无一 episode 触到 600，max = 486），所以本轮基线**没有提供关于基线的新信息**。
- **判定**：**`S-ok（经 S-floor 降级）`**；但 `S-ok` 是预注册字面判定，**不是**「20 s 比率高于基线」的证据 —— 若按点比较读数，机械 Fisher 下应落到 **`S-flat`**。

## 3. 证据一览（`evidence/XL30/`，物理 **25** 个文件；`manifest.json` 的 `files` 登记 **20** 个）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）[`PREREGISTRATION_XLADDER_30S_001.md`](PREREGISTRATION_XLADDER_30S_001.md) | P1 均值 / P2 达到 600 / P3 达到 300 / P4 描述性 / **S-fork / S-ckpt / S-floor / S-ok / S-flat** |
| 基线 `B` | `cfair_1800.jsonl`（**1,200** 行） | `--mode cfair`、4 窗口 × 300、`decisions_cap 900`、均值 74.8575、max 486、**达到 600 = 0** |
| 评测 `T` | `eval_T_seed{0,1,2}.jsonl`（各 **1,200** 行） | 3,600 条；均值 89.9475、中位 46.0、≥300 152、≥600 1、max 649 |
| 评测 `S`-stochastic | `eval_S_stochastic_seed{0,1,2}.jsonl`（各 **1,200** 行） | 3,600 条；均值 125.6944、中位 54.0、≥300 494、≥600 4、max 604 |
| 评测 `S`-greedy（描述性） | `eval_S_greedy_seed{0,1,2}.jsonl`（各 **4** 行） | 12 条 = 12 个 (种子,窗口) 的**描述**（每格 1 条、distinct 12），**不是** 12 个样本 |
| ckpt 断言 | `ckpt_assertions.json` | **6/6** 逐位匹配；登记值从**证据文件**读（`T` ← v4.4.0 `RUN.md` §12、`S` ← v4.5.0 `train_index.json`） |
| 基线复现 | `baseline_repro.json` | 13 字段 × 1,200 行 **0 差异**；机制说明「无一条触到 600 ⇒ 抬上限不可能改变记录」 |
| 跨代逐行比对 | `arms_vs_v520.json` | 与 v5.2.0 的 600 决策文件按 (种子,窗口,episode) 对齐；`rows_bit_identical`：`T` **3,116**、`S` **1,699**、greedy **12/12** |
| 保真门 D3 | `fidelity_v540.json` | 5/5 断言、前缀 **2,165** / **0** 不符、`R24` 18/18、`reset_hash 83d953750afaea5a`、PARK 后 8,664 帧哈希 `3ee412312d87c336` |
| 诊断 / 完整性 | `diagnostics.json` | 每文件 `decisions_cap` / 行数 / `invalid` / `ckpt_sha256` 断言；`integrity.problems []` |
| 统计 | `analysis.json`、`ANALYSIS.md` | 8,412 行逐行重算；推断单位逐级放宽、`R52`、基线结构性相同、共享前缀、`RUN.md` 221 字段核对 |
| 运行器与进程 | `runner_watch.json`、`status.json` | 运行器**被外部进程在 22:13:09 重写**（`ae43ec9c… → cf8d38a4…`）的时间线；收尾 `mine 0` |
| 环境/合规 | `preflight.json`、`audio_cfg_audit_self.json`、`commands.tsv` | 引擎 `691bfd77…`；**41/41 muted**；**17** 条命令 + rc + 墙钟 |
| 发布后复核 | `verify_publish.json` | 20 个文件 sha256 与 manifest 一致、与源逐字节相同；`problems []`、`passed true` |
| 清单 | `manifest.json` | `files` **20** + `read_only_inputs` **16** + `missing []` + `code_changes_this_round.files_changed []` |
| 入口（版本目录，不在本证据目录内） | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md)、[`README_INDEX.md`](README_INDEX.md) | 决策摘要（六节）+ 本索引 |

> **25** = 发布 **20** + `manifest.json` + `RUN.md` + `analysis.json` + `ANALYSIS.md` + `verify_publish.json`。
> 本次写作轮新增的两份（`SUMMARY_FOR_DECISION.md` / `README_INDEX.md`）放在**版本目录** `Document/Update/Alpha/v5.4.0/`，**不**计入 `evidence/XL30/` 的 25。

## 4. 复现命令（一条）

```powershell
python .tmp_analysis_54\analyze_xl30.py
```

- 写出：`Document/Update/Alpha/v5.4.0/evidence/XL30/analysis.json`、`.../ANALYSIS.md`、`.tmp_analysis_54/run.log`；
- **离线**运行（引擎启动 **0** 次），只读输入 30 个（含预注册、`RUN.md`、本轮 10 个 JSONL、v5.1.0/v5.2.0 的对照 JSONL、`CROSS_ROUND_5.md`、v5.3.0 `analysis.json`）；**不 import scipy**（闭式解已对 v5.2.0 的 scipy 结果逐位复现：CP95 两项 + Fisher 两项，4/4 相同）；
- **除 `created_utc` 外逐字节确定**：浮点先 round 到 10 位，置换 `default_rng(0)`、自助 `default_rng(1)`/`default_rng(2)`、格级置换**穷举** 1,820 种；校验方法是「用 `--created-utc` 钉住时间跑两次，两份输出 sha256 相同」。

**三点必须说明**：(i) `.tmp_analysis_54/` 属临时目录（已被 `.gitignore`），当前存在（`analyze_xl30.py` 134,722 字节 + `run.log`），若被清理则**只能读 `analysis.json` / `ANALYSIS.md`，不能声称重算过**；
(ii) **本次写作没有运行它**（重跑会覆盖 `analysis.json` / `ANALYSIS.md`）；
(iii) 想复跑**实验**（而不是重算）看 `evidence/XL30/commands.tsv` 里的 17 条命令，它们需要 WSL + 引擎 + 私有 data 目录，属本机资产。

## 5. 范围与红线

- **零代码改动**：`tools/rl/v432_fork_arm.py`（`ae43ec9c…`）与 `tools/rl/v450_cf_label.py`（`978c7cca…`）都与 v5.2.0 记录逐位相同；`manifest.code_changes_this_round.files_changed = []`；本轮 `wrote_to_tools_rl = False`。
- **只新增** `Document/Update/Alpha/v5.4.0/**` 与 `.tmp_v540_x30/**`；**没有新 checkpoint**（零训练，6 个输入 ckpt 只读：`45915385…`/`5ddace76…`/`dd2b54c5…`（`T`）与 `4abee069…`/`a93746bb…`/`c69960fc…`（`S`））。
- **未触碰** `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、`.tmp_v440_term/**`、`.tmp_v450_cf/**`、`/root/v400-data`、引擎二进制（`691bfd77…`）。
- **音频**：本轮自有目录 **41/41 muted、0 audible**、四字段全 0 **41/41**、尺寸错误 0；审计脚本复用 `v431_audio_cfg_audit.py::decode` 但**不调用其 `main()`**。
- **未** `git add` / `commit`，**未** `pkill -f`，**未**删除或移动任何资产；收尾时 `--data-dir` 过滤下本轮引擎进程 **0**（机器上 9 个属另一代理的 `.tmp_v550_th`，未触碰）。
- **记录在案（必须知道的一件异常）**：`tools/rl/v432_fork_arm.py` 在本轮**所有引擎命令结束之后**（22:13:09）被同一检出里的**另一个进程**重写成 `cf8d38a4…`（105,347 字节，`+279/−3`）。本轮跑的是 `ae43ec9c…`（冻结副本已 pin 到 `.tmp_v540_x30/tools_frozen/`，逐字节相同）；离线 `diagnostics.py` 只用 `quantiles()`（两版逐字节相同）且已改为从冻结副本导入。本轮**没有**编辑也没有恢复该文件。
- **写作轮声明**：本文件与 `SUMMARY_FOR_DECISION.md` 由**纯写作轮**新增，没有启动引擎、没有改任何既有文件、没有 `git add/commit`。
