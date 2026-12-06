# 索引 — v5.7.0 反事实标签覆盖扩到 600 决策（CF600-001，接手从这里开始）

> v5.7.0 **只做一件事**：把反事实标签的覆盖从「**0–300 决策**」（5,166 状态、H=120）扩到「**600 决策**」——
> 用 `S` 自身再滚一段，对决策 **≥250** 且 episode 曾越过 300 的状态补 **18 候选、H=240** 的标签（**2,400 状态**），
> 与基础池 **1:1 每 epoch 混合**训练，仍在 **600 决策预算**、**dev 11/12/17/18**、**300 episodes/格** 下评测；
> 模型（`Policy(106,64,18)`）、优化器（Adam 1e-3 / batch 256 / 200 epoch）、评测协议**逐项冻结**。
> **实际被绑定的是「每 (窗口,种子) 200 状态」这个上限，不是 600 决策** ⇒ 新标签只覆盖 **250–449**，**450–599 没有任何监督**；单因子实际是「**0–300 → 0–449**」。
> **结论：P1（≥300 率）FAIL —— 7.1389% 只有冻结参照 14.0000% 的一半（双侧 Fisher p = 1.9930013602e-21）；P2（≥600 条数）PASS —— 14 对 5；P3（池化均值）PASS —— 140.309444（+12.446667，置换 p = 4.99975e-05）；判定 = `S-mixed`。P1 失败与 P2 通过是同一件事：生存曲线在 t ≈ 250 交叉，P(600 | 300) = 5.4475% 对 0.9921%，但条件集从 504 缩到 257。**

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 六节：§0 一句话 → §1 改了什么 → §2 判据表（含生存曲线）→ §3 有效性诊断 → §4 并排 → §5 能/不能声称 → §6 合规与冲突 |
| **要核某个数字** | [`evidence/CF600/ANALYSIS.md`](evidence/CF600/ANALYSIS.md) | 28,645 字节，517 行；逐行重算 3,600 主臂 + 3,600 基线 + 4×1,200 对照 |
| **要机器可读的判定** | [`evidence/CF600/analysis.json`](evidence/CF600/analysis.json) | 91,330 字节，schema `v570-cf600-analysis/1`，sha256 `e7a14776…`；`C_P1_reached_300` / `D_P2_reached_600` / `E_P3_mean` / `F_P4_descriptive` / `G_mixed_horizon` / `H_validity_discount` / `I_gate_and_labels` / `J_stop_conditions` / `K_claims` / `L_crosscheck` / `verdicts` |
| **要复跑实验** | [`evidence/CF600/RUN.md`](evidence/CF600/RUN.md) + [`commands.tsv`](evidence/CF600/commands.tsv) + [`exec.sh`](evidence/CF600/exec.sh) | RUN.md 33,522 字节，567 行；命令流水 13,748 字节（含退出码、墙钟、argv）；`exec.sh` 6,601 字节 |
| **要知道判据怎么定的** | [`PREREGISTRATION_CF600_001.md`](PREREGISTRATION_CF600_001.md) | 89 行，5,147 字节（FROZEN，sha256 `5bdd2a28b47a4f718b23e962138b7db1e153c8a5f234257b3637450bf77594b8`） |
| **要查标签池本身** | [`evidence/CF600/labels_stats.json`](evidence/CF600/labels_stats.json) + [`labels_extension.jsonl`](evidence/CF600/labels_extension.jsonl) + [`labeller_selfcheck.json`](evidence/CF600/labeller_selfcheck.json) | 8,902 B / 8,427,235 B（2,400 行，43,200 条标签）/ 15,321 B（18/18 @H=600） |
| **要查保真门（`S-fork`）** | [`evidence/CF600/fidelity_d3.json`](evidence/CF600/fidelity_d3.json) + [`preflight.json`](evidence/CF600/preflight.json) | 5 条断言 + `all_pass`；前缀 2,165 checkpoint、0 mismatch、末帧 8,663 |
| **要查两条内部对照** | [`evidence/CF600/controls.json`](evidence/CF600/controls.json) + [`control_eval.json`](evidence/CF600/control_eval.json) + `train_control_{base,new}.json` + `ckpt_control_{base,new}.pt` | 四臂描述性评测（各 1,200 条、**只有 seed 0**）；**不进 P1–P4** |
| **要查「混合视界为什么不可拆」** | [`evidence/CF600/analysis.json`](evidence/CF600/analysis.json) `G_mixed_horizon.decomposition` | 2×2 缺「新覆盖 + H=120」格；`coverage_leg`/`horizon_leg` = `cannot_be_determined` |
| **要查有效性折扣** | [`evidence/CF600/analysis.json`](evidence/CF600/analysis.json) `H_validity_discount` | `ICC(1)` 0.170433、`deff` 51.9596、`n_eff` 69.2846、12v4 p = 0.191209、符号 2/4、greedy −17.75 |
| **要查音频/进程合规** | [`evidence/CF600/audio_audit.json`](evidence/CF600/audio_audit.json) + [`verify_publish.json`](verify_publish.json) | **muted 71 / audible 0**；`own_engine_processes = 0` |
| **要查发布清单** | [`evidence/CF600/manifest.json`](evidence/CF600/manifest.json) | **35** 文件、`missing = []`、4 个 pin 全 match；`analysis.json`/`ANALYSIS.md` **不在其中**（分析轮另写） |
| **要横向看 14 轮** | [v5.9.0 综合报告](../v5.9.0/README_INDEX.md) | 跨轮综述（v4.4.0 → v5.7.0），只读核对 |
| **要看姊妹轮** | [v5.6.0](../v5.6.0/SUMMARY_FOR_DECISION.md) · [v5.2.0](../v5.2.0/SUMMARY_FOR_DECISION.md) · [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) · [v5.8.0](../v5.8.0/PREREGISTRATION_OBS48_001.md) | 直接前驱（奖励路线终点）/ `S` 的来源 / 5,166 基础标签的来源 / 后继方向（观测轴） |

## 2. 三十秒版本

- **只改标签覆盖**：基础 **5,166 状态（H=120）** 只读复用 + 新增 **2,400 状态（H=240，决策 250–449，窗口 13–16）**，**1:1 每 epoch** 混合（10,332 行 / 41 batch / 200 epoch）；模型与评测协议**冻结**。
- **P1 FAIL，且显著更低**：**257/3,600 = 7.1389%** vs 冻结参照 **504/3,600 = 14.0000%**（差 **−6.8611 pp**，率比 0.5099×，odds ratio 0.4722）；**CP95 [6.3190%, 8.0292%]** 整段在门下方；单侧 Fisher **p = 1.0**、**双侧 p = 1.9930013602e-21**。
- **P2 PASS**：满段 600 = **14 条** vs `S` 的 **5**（单侧 Fisher **p = 0.0316116**，odds ratio 2.8070；**双侧 p = 0.0632232 未达 0.05，须成对引**）。
- **P3 PASS**：均值 **140.309444 ≥ 127.8628**（**+12.446667**）；置换 20,000 次 **0/20,000 ⇒ p = 4.99975e-05**（MC 地板）；中位数 **88.0 vs 55.0**（同向，`R52` 未反向）。
- **P1 与 P2 是同一件事**：生存曲线在 **t ≈ 250 交叉**（50–200 每档更高、250–550 每档更低、**只在 600 翻回**）；**P(600 | 300) = 5.4475% vs 0.9921%（5.49×）**，**但条件集 257 vs 504** ⇒ 「更能从 300 撑到 600，更少打到 300」。
- **四条折扣口径一致**：`ICC(1)` **0.170433**、`deff` **51.9596**、`n_eff` **69.2846**；12v4 精确置换 **p = 0.191209**（+25.5961，348/1,820）；4 窗口符号 **2/4**（双侧 p = 1.0，**n = 4 最小可达 p = 0.125**）；greedy 12v4 **−17.75**（p = 0.624725）。
- **混合视界归因 = 无法判定**：缺「**新覆盖 + H=120**」格；`control_new`（只用 H=240 新池）**天花板 270、0/1,200 越过 300**，而均值 **134.7617 只比主臂低 5.5478** ⇒ **均值与 ≥300 率解耦**。
- **覆盖限制**：12/12 格都停在上限 **200 状态** ⇒ 新标签只覆盖 **250–449**，**450–599 无标签**（rollout 到 454–552，是标签预算先停）；**单因子实际是「0–300 → 0–449」**。
- **greedy 塌缩（描述性）**：`900/3,600 = 25.0000% → 0/3,600`，但池化均值只从 179.5 到 177.0；12 格全部落在 **38–233**（`S` 跨 31–397）⇒ 在 `S` 差的窗口更好、在 `S` 强的窗口更差。
- **训练侧的改善是 in-distribution 的**：1:1 混合在两个池上都降 BCE、升准确率（base −0.026726 / new −0.029353），**但这是被标注状态上的拟合指标，不是 dev 指标**。
- **判定**：**`S-mixed`**（P1 不成立 / P3 成立）；**P2 不在预注册 §2.1 的 `S-*` 阶梯里**，所以它的 PASS **不能**把判定提升为 `S-ok`。
- **合规**：标签器 18/18 @H=600、D3 保真全 true、音频 **71/71 muted / 0 audible**、本轮自有引擎进程 **0**、整轮 **≈1 h 40 min**（未动用 200 episodes/格 回退）、无 `git add`/`commit`。

## 3. 证据一览（`evidence/CF600/`）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）[`PREREGISTRATION_CF600_001.md`](PREREGISTRATION_CF600_001.md) | P1 ≥300 率 / P2 ≥600 条数 / P3 均值 / P4 描述；**S-label / S-fork / S-fail / S-ok / S-mixed** |
| 新增标签 | [`labels_extension.jsonl`](evidence/CF600/labels_extension.jsonl)（2,400 行）、[`labels_stats.json`](evidence/CF600/labels_stats.json)、[`collect_outcomes.json`](evidence/CF600/collect_outcomes.json) | 43,200 条标签、H=240、决策 250–449、`safe` 率 0.38713、73 个 episode 的逐条记录 |
| 门 | [`labeller_selfcheck.json`](evidence/CF600/labeller_selfcheck.json)、[`fidelity_d3.json`](evidence/CF600/fidelity_d3.json)、[`preflight.json`](evidence/CF600/preflight.json) | 18/18 @H=600（4,554 child frames / 2.175 s）；D3 五条断言；基线 `S` 的重数与前缀复核 |
| 训练 | `train_seed{0,1,2}.json`、`train_control_{base,new}.json`、`merge.json`、`ckpt_seed{0,1,2}.pt`、`ckpt_control_{base,new}.pt` | 200 epoch 曲线、双池指标、采样计划；5 个 ckpt（各 34,669 B） |
| 评测 | [`eval_stochastic.jsonl`](evidence/CF600/eval_stochastic.jsonl)（3,600 行）、[`eval_greedy.jsonl`](evidence/CF600/eval_greedy.jsonl)（3,600 行）、`eval_*_seed{0,1,2}.summary.json`、`eval_delegate_stochastic_seed{0,1,2}.json` | P1–P4 的唯一数据源；6 次委托评测的 `all_pass` 校验 |
| 对照 | [`controls.json`](evidence/CF600/controls.json)、[`control_eval.json`](evidence/CF600/control_eval.json) | base-only / new-only 两臂（训练侧 + **描述性** dev 四臂）；**不进 P1–P4** |
| 统计 | [`analysis.json`](evidence/CF600/analysis.json) + [`ANALYSIS.md`](evidence/CF600/ANALYSIS.md) | 逐行重算、`ICC`/`n_eff`、精确置换、符号检验、生存曲线、`RUN.md` 交叉核对、`cannot_be_determined` 归因 |
| 诊断 | [`diagnostics.json`](evidence/CF600/diagnostics.json)（27,713 B） | n / mean / median / max / ≥300 / ≥600 的原始读数（**不含检验**） |
| 执行 | [`RUN.md`](evidence/CF600/RUN.md)、[`commands.tsv`](evidence/CF600/commands.tsv)、[`exec.sh`](evidence/CF600/exec.sh) | 步骤 / 退出码 / 墙钟 / argv；4 条 `rc = 2` 的成因（train 早于 merge）已写清 |
| 音频合规 | [`audio_audit.json`](evidence/CF600/audio_audit.json) | 71 个 `th08.cfg`、71 muted、**0 audible**（只覆盖本轮自有目录） |
| 发布 | [`manifest.json`](evidence/CF600/manifest.json)、（上一级）[`verify_publish.json`](verify_publish.json) | 35 文件登记 + 35 文件校验；`problems = []`、`own_engine_processes = 0` |

## 4. 判据与停止条件（预注册 §2 / §2.1）

| 条目 | 条件 | 本轮结果 |
| --- | --- | --- |
| **P1（主）** | ≥300 率 **> 14.0000%**（+ 单侧 Fisher、CP95） | **FAIL**（7.1389%；双侧 p = 1.9930013602e-21；CP95 [6.3190%, 8.0292%]） |
| **P2** | ≥600 条数 **≥ 5** | **PASS**（14；单侧 Fisher p = 0.0316116） |
| **P3** | 池化均值 **≥ 127.8628** | **PASS**（140.309444；置换 p = 4.99975e-05） |
| **P4（描述）** | 中位数 / max / 逐种子 / 逐窗口 | **88.0 / 600 / 见 SUMMARY §2.4 / 见 SUMMARY §2.4**（≥300 有 80.2% 来自 w17） |
| `S-label` | 标签器 ≠ 18/18 或新增 < 800 | **未触发**（18/18 @H=600；2,400 ≥ 800） |
| `S-fork` | 保真门失败 | **未触发**（5 条断言 + `all_pass` 全 true） |
| `S-fail` | P1 **与** P3 都不成立 | **未触发**（P3 成立） |
| `S-ok` | P1 **与** P3 都成立 | **未触发**（P1 不成立） |
| **`S-mixed`** | 只有一条成立 | **触发**（P3 成立 / P1 不成立） |
| 备注 | **P2 不在该阶梯内** | P2 的 PASS **不能**提升为 `S-ok`（`J_stop_conditions.note`） |

## 5. 开放项（接手必须先决定的五件事）

1. **缺「新覆盖 + H=120」这一格** —— 这是拆分「覆盖扩大」与「视界 120 → 240」的唯一缺口（把 2,400 个新状态按 H=120 重标注）。**没做 ⇒ 两条腿的贡献都 `cannot_be_determined`。**
2. **200 状态/格 的上限把覆盖截在 449** —— 要真覆盖到 600，须把上限提到 **350/格（4,200 状态，1.75× 预注册的 ≈2,000）**或把起点前移；本轮**没有重标注任何状态**，**450–599 无监督**。
3. **两条对照只有 seed 0、且 `base` 池体积与 `S` 不同** —— 逐种子里只有 seed 0 是 seed-matched；本轮每种子用全部 5,166 行，`S` 用各种子累积行（1,302 / 2,092 / 1,772）⇒ **「覆盖」与「基础数据量」仍有真实混淆**，`control_base`（12.3333% ≥300）只是单种子参照。
4. **`S-mixed` 的处方方向相反、且未定优先级** —— 成立的是 P3（均值/中位/中段），不成立的是 P1（≥300 尾部）；预注册只写「按成立方向调整」，**没有规定先做哪个**。要补归因就先补第 1 项，要救尾部就先按 P1 调整。
5. **两处文档回填未完成（复核口径先定）** —— `analysis.json` 的 `K_claims.cannot_claim[1]` 仍写「没有 stochastic 单池对照 / `control_new` 从未评测」，`G_mixed_horizon.control_evaluation.note` 仍写「没有 controls.json 对应物」，而两者都已被后来的评测推翻；`controls.json` 同时写着 `train_only: true` 与整块 `descriptive_eval`。**引用对照数字请走 `controls.json` / `L_crosscheck`，不要引那两句旧话。**

## 6. 与相邻版本的关系

| 版本 | 与 v5.7.0 的关系 |
| --- | --- |
| [v5.6.0](../v5.6.0/SUMMARY_FOR_DECISION.md) | **直接前驱（奖励路线最后一轮）**。三轮奖励工程（v5.3.0 密集 → v5.5.0 阈值 → v5.6.0 课程）都没能动到零训练 `S` 的尾部，v5.7.0 因此**转回监督路线**：不动奖励，改**标签覆盖**。 |
| [v5.2.0](../v5.2.0/SUMMARY_FOR_DECISION.md) | **`S` 的生产者，本轮的冻结参照**。本轮 P1/P2/P3 的阈值全部抄自它（14.0000% / 5 / 127.8628），并从它自己的 3,600 行 JSONL **重算**而不是照抄预注册文字（`B_reference_recount.matches_prereg = true`）。 |
| [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) | **5,166 基础标签的来源**（H=120，DAgger 3 轮）。本轮只读复用，未重标注；`labels_round{0,1,2}.jsonl` 的 sha256 在每次训练前校验。 |
| [v5.8.0](../v5.8.0/PREREGISTRATION_OBS48_001.md) | **后继方向（观测轴）**：把「最近 12 个子弹」扩到 48 个（106 → 322 维），其余冻结；预注册已 FROZEN。它的理由段直接写「到 v5.7.0 为止……唯一在尾部领先的仍是 v4.5.0 的监督策略」。 |
| [v5.9.0](../v5.9.0/README_INDEX.md) | 跨轮综合报告（v4.4.0 → v5.7.0），含测量陷阱清单与来源冲突并列；**本目录不复制它的任何结论**。 |

## 7. 路径与复现约定

| 项 | 值 |
| --- | --- |
| 执行环境 | WSL，仓库 `/mnt/d/WorkShop/Touhou_RL`，引擎 `/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern`（sha256 `691bfd77…`），venv `/root/v400-venv/bin/python`（Python 3.10.12 / torch 2.14.1 / numpy 2.2.6） |
| 执行器 | `tools/rl/v570_cf600.py`（80,099 B，sha256 `5cf60d8e…`）；4 个被导入旧文件 pin 且 hash 全 match |
| 工作目录 | `.tmp_v570_cf600/`（不发布；含 `exec.sh`、逐种子 eval、对照评测原始行） |
| 分析复现 | `python .tmp_analysis_57/analyze_v570.py`（离线，不启引擎、不联网；Python 3.12 / numpy ≥ 2 / scipy ≥ 1.11） |
| 只读约束 | 本轮只新增 `tools/rl/v570_cf600.py` + `Document/Update/Alpha/v5.7.0/evidence/CF600/**` + `.tmp_v570_cf600/**`；`touhou_rl/**`、`tools/rl/v4*.py`、其它版本目录、`.tmp_v450_cf/**`、`.tmp_v520_x/**` **均未写**；**无 `git add`/`git commit`** |
| 音频 | 每次启动用新生成的静音 `th08.cfg`（`--inspect` 拒绝非静音）+ `SDL_AUDIODRIVER=dummy`；最终审计 **71/71 muted**、本轮自有引擎进程 **0** |
