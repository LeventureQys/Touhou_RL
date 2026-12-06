# 索引 — v5.1.0 段长翻倍到 1,200 帧（LADDER-001，接手从这里开始）

> v5.1.0 只做一件事：**把段长从 300 决策（600 帧 = 10 s）翻倍到 600 决策（1,200 帧 = 20 s）**，
> 照 v4.4.0 的框架重跑，并按预注册**重测两条基线**（`C-fair` 1,200 episode、18 恒定动作 × 8 窗口 = 144 格）；
> 学习器 `--learner terminal`、起点 frame 8663、3 种子 × 4,000 episode、3 × 4 × 300 评测全部不变。
> 附带落实两处上游要求：`S-degenerate` 的**单位冻结**（batch / 500 episode / ≥10%）、标签视界比例下限（H ≥ 240）写进预注册。
> 运行器**一行未改**（`--decisions` 是已有开关，`DEFAULT_DECISIONS` 仍 300）。
> **结论：`S-floor` 触发 —— 1,200 帧上连随机基线的满段率都是 0/1,200，本轮没有训练、没有臂。**

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 六节：§0 一句话 → §2 判据表 → §3 有效性诊断 → §4 并排 → §5 能/不能声称 → §6 合规与冲突 |
| **要核某个数字** | [`evidence/LADDER/ANALYSIS.md`](evidence/LADDER/ANALYSIS.md) | 213 行；`cfair_1200.jsonl` 1,200 行 + `constants_1200.json` 144 格逐行/逐格重算，含「二值终点为什么不可用」的一般结论 |
| **要复跑实验** | [`evidence/LADDER/RUN.md`](evidence/LADDER/RUN.md) | 374 行；5 条命令 + 退出码 + 墙钟 + 12 条偏差 + 144 格原始返回表（§15 附录） |
| **要知道判据怎么定的** | [`PREREGISTRATION_LADDER_001.md`](PREREGISTRATION_LADDER_001.md) | 96 行（FROZEN，sha256 `008b2185d4b856e67b6aeb0c9b90e02f4f534ba7e5b66758a1df15ac0a09f35b`） |
| **要查基线** | [`cfair_1200.jsonl`](evidence/LADDER/cfair_1200.jsonl)（1,200 行 / 1,044,678 B）、[`constants_1200.json`](evidence/LADDER/constants_1200.json)（144 格） | 0/1,200 与 0/144；`constants_1200.json` 还含可部署/神谕/与 600 帧的确定性对比 |
| **要查停止条件与未产出** | [`evidence/LADDER/diagnostics.json`](evidence/LADDER/diagnostics.json)、[`manifest.json`](evidence/LADDER/manifest.json) | `stop.verdict = "S-floor"`；`missing_inputs` 6 条、`not_produced` 9 条、`checkpoints = []` |
| **要核对保真门** | [`evidence/LADDER/fidelity_v510.json`](evidence/LADDER/fidelity_v510.json) | 5/5 断言、前缀 2,165 / 0 不符、`R24` 18/18、`OK park=1 … frame=8663`、引擎 `691bfd77…` |
| **要机器可读的判定** | [`evidence/LADDER/analysis.json`](evidence/LADDER/analysis.json) | 754 行；`B_baselines_at_1200_frames` / `C_endpoint_resolution` / `D_endpoints` / `E_stop_conditions` |
| **要看跨轮并排** | [`../v5.2.0/evidence/XLADDER/CROSS_ROUND_5.md`](../v5.2.0/evidence/XLADDER/CROSS_ROUND_5.md) | 158 行（本批唯一跨轮文件；§5 把 v5.1.0 记为「没有臂，不存在可比值」） |
| **要看姊妹轮** | [v4.4.0](../v4.4.0/SUMMARY_FOR_DECISION.md) · [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) · [v4.8.0](../v4.8.0/SUMMARY_FOR_DECISION.md) · [v5.0.0](../v5.0.0/SUMMARY_FOR_DECISION.md) · [v5.2.0](../v5.2.0/SUMMARY_FOR_DECISION.md) | 终点化 RL / 单锚点监督 / 视界翻倍 / 回归目标 / 零训练外推 |

## 2. 三十秒版本

- **改动**：段长 **300 → 600 决策**（600 → 1,200 帧 = 20 s）；**基线必须重测**（段长变了，600 帧的 1.167% 与 0% 不能沿用）。
- **基线（本轮重测）**：`C-fair` **0/1,200 = 0.0000%**（CP95 上界 0.3069%，最长 **486/600**、均值 **74.8575**、中位数 **54**、max 486、distinct 195）；18 恒定动作 × 8 窗口 **0/144**（最长 **275/600**，池均值 **106.2569**，可部署 cand 12 的 dev 均值 172.25）。
- **`S-floor` 触发**：预注册 §2.3 的逐字条件「`C-fair` 成功数 = 0」被满足 ⇒ **停止**：没有训练 episode、没有 dev 评测、没有 checkpoint（`not_produced` **9** 条、`missing_inputs` **6** 条）。
- **所以 P1/P2/P3 是「无法判定」，不是 0**：臂侧不存在；把空的 1,200 帧列读成 0% 是错读。
- **本轮最有价值的结论是一般结论**：**「活满 1,200 帧」在 20 s 上对基线就是 0/1,200 与 0/144，没有分辨力**；以 0 为基线时池化率 > 0 只剩 1 bit，单侧 Fisher 的最小可分辨臂计数是 **5/1,200 = 0.4167%**（p = 0.03112）。
- **20 s 上可用的两个读数**：**均值 74.8575**（连续、基线非零）与**「达到 300 决策」15/1,200 = 1.2500%**（二值、基线非零、把老段长嵌进新预算）。
- **顺带的确定性检查**：144 格与冻结的 v4.3.2 600 帧表 **144/144 逐位相同**（所有恒定格都在决策 300 前死亡）⇒ `--decisions 600` 没改任何冻结算术。
- **一道已验收的口径**：`S-degenerate` 的 batch / 500 episode / ≥10% 已在 v4.4.0 的 600 帧训练数据上复现 **1/24 = 4.167%**；1,200 帧的读数仍未产出。

## 3. 证据一览（`evidence/LADDER/`，物理 **23** 个文件；`manifest.json` 登记 **20** 个）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）[`PREREGISTRATION_LADDER_001.md`](PREREGISTRATION_LADDER_001.md) | P1(a)(b)(c) / P2 / P3 / S-fork / **S-floor** / S-degenerate（块级）/ S-no-signal / S-ok |
| 基线（本轮重测） | `cfair_1200.jsonl`、`constants_1200.json`、`constants_train.jsonl`、`constants_dev.jsonl` | 1,200 条 `C-fair`（600 决策上限）；144 格 + train/dev 原始半区 |
| 保真门 D3 | `fidelity_v510.json` | 5/5 断言、前缀 2,165 / 0 不符、`R24` 18/18、`PARK frame=8663` |
| 诊断 | `diagnostics.json`、`diagnostics.py` | `S-floor` 结算、`missing_inputs`、`not_run`、600 帧参考重算、`block_table()` 的单位实现 |
| 统计 | `analysis.json`、`ANALYSIS.md` | 基线重算、144 格逐位对比、二值终点的分辨力论证、与 `RUN.md` 的 5 项核对 |
| 环境/合规 | `preflight.json`、`audio_cfg_audit_self.json`、`status.txt`、`status_first.txt`、`audit_audio_self.py` | 运行器/引擎 sha256、**13/13 muted**、两份进程快照（`th08-modern_mine` 都是 0） |
| 执行 | `commands.tsv`、`exec.sh`、`status.sh`、`preflight.py`、`build_constants.py`、`publish.py`、`make_run_md.py` | 逐条命令的退出码/墙钟/argv；`exec.sh` 还备着**未执行**的 `cfair-n <n>` 分支 |
| 清单 | `manifest.json` | 20 个文件的 sha256/字节数/源路径 + **`not_produced` 9 条** + `checkpoints = []` |
| 入口（同一版本目录） | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md)、[`README_INDEX.md`](README_INDEX.md) | 决策摘要（六节）+ 本索引；**在版本目录、不在本证据目录内** |

> 23 = 登记 20 + `analysis.json` + `ANALYSIS.md` + `manifest.json`。本次写作轮新增的两份
> （`SUMMARY_FOR_DECISION.md` / `README_INDEX.md`）放在**版本目录** `Document/Update/Alpha/v5.1.0/`，**不**计入 `evidence/LADDER/` 的 23。
> **9 个未产出文件不在表里**（它们按预注册就不该存在，`manifest.not_produced` 逐条写了原因）。

## 4. 复现命令（一条）

```powershell
python .tmp_analysis_48_52\analyze_48_52.py --only v510
```

脚本真实路径：`.tmp_analysis_48_52/analyze_48_52.py`（同目录还有 `common.py`、`r480.py`、`r500.py`、`r510.py`、`r520.py`、`cross5.py`、`outputs.sha256`、`README.md`、`run.log`）。
它**离线**运行（引擎启动 **0** 次），读 `cfair_1200.jsonl` / `constants_1200.json` 与 600 帧侧对照（v4.3.2 / v4.4.0 原始 JSONL）重算本摘要与 `ANALYSIS.md` 的数字；除 `created_utc` 外逐字节确定。
**三点必须说明**：(i) 该目录属 `.gitignore` 的临时目录，若已被清理则**只能读 `analysis.json`，不能声称重算过**；
(ii) **本次写作没有运行它**（重跑会覆盖 `analysis.json` / `ANALYSIS.md`）；
(iii) 扩 `C-fair` 的 n 是**另一条**命令（`bash .tmp_v510_ladder/exec.sh cfair-n 12000`），按当前的决策**不应**擅自执行（见摘要 §3.5）。

## 5. 范围与红线

- **未修改** `tools/rl/v432_fork_arm.py`（sha256 `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b`，**本轮一行未改**）、
  `touhou_rl/**`、`/root/Touhou_RL/third_party/**`、任何既有版本目录、任何预注册、任何既有 evidence JSON。
- **只写** `.tmp_v510_ladder/**` 与 `Document/Update/Alpha/v5.1.0/evidence/LADDER/**`；**checkpoint 无**（训练未执行，`manifest.checkpoints = []`）。
- **未触碰** `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、`/root/v400-data`（只读 symlink `th08.dat`/`thbgm.dat`）、引擎二进制（sha256 `691bfd77…`）。
- **音频**：本轮自有目录 **13/13 muted、0 audible**；审计脚本复用 `v431_audio_cfg_audit.py::decode` 但**不调用其 `main()`** ⇒ `v4.3.1/evidence/R14/audio_cfg_audit.json` 未被覆盖。
- **未** `git add` / `commit`，**未** `pkill -f`，**未**删除或移动任何资产；本轮引擎进程收尾 `th08-modern_mine = 0`（轮次进行中全机 14 个属另一代理的 `.tmp_v500_reg`，未被触碰）。
- **没有做的事**：P1/P2/P3 判定、Fisher/置换/区间、`S-degenerate` 的 1,200 帧读数、扩大 `C-fair` 的 n、1,800 帧预注册 —— 按任务书与预注册，这些分别属于分析侧和上游决定。
- **写作轮声明**：本文件与 `SUMMARY_FOR_DECISION.md` 由**纯写作轮**新增，没有启动引擎、没有改任何既有文件、没有 `git add/commit`。
