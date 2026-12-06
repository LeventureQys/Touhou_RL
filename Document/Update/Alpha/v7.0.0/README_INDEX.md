# 索引 — v7.0.0 控制频率 1 / 2 / 4 帧每决策（CTRLFREQ-001，接手从这里开始）

> v7.0.0 **只做一件事**：把「每决策推进几帧」这个**从 v4.2.0 起就没动过的接口常数**（`DECISION_FRAMES = 2`）拆成 **1 / 2 / 4** 三档，在**统一 600 帧预算**下用 v4.5.0 `S` 的三个冻结 checkpoint **零训练**评测。
> 每档 3 种子 × 4 dev 窗口 × 300 条 = **3,600 episode**，三档共 **10,800 episode**；决策上限 = 600 / frames = 600 / 300 / 150；观测、模型、18 候选、死亡规则、RNG 规则**一行未动**。
> **结论：1 帧 382/3,600 = 10.6111%（均值 196.8917）、2 帧 484/3,600 = 13.4444%（均值 216.565）、4 帧 252/3,600 = 7.0000%（均值 203.9411）—— 2 帧（= 现协议）在均值与尾部都最高 ⇒ P1 与 P2 的点估计方向都不成立 ⇒ 控制频率不是瓶颈、本维度关闭。但预注册 §2.1 缺「基线自身最优」这一分支（`S-null` 要求 `|差| < 5 帧`，实测 19.67 / 12.62 帧），所以这是**意图**读法而不是字面裁决。**

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 六节：§0 一句话（含九件事）→ §1 改了什么 → §2 判据表（P1/P2/P3 + 逐种子逐窗口 + 判定边界）→ §3 有效性诊断 → §4 并排 → §5 能/不能声称 → §6 合规、开放项与八条冲突 |
| **要核某个数字** | [`evidence/CF/diagnostics.json`](evidence/CF/diagnostics.json) | 62,104 字节，sha256 `2ed0580f…`；`pooled_by_level` / `risk` / `per_seed_by_level` / `per_window_by_level` / `survival_frames_definition` / `risk_definition` / `inputs`；`problems = []`、`all_cells_present = true`、**无检验** |
| **要复跑实验** | [`evidence/CF/RUN.md`](evidence/CF/RUN.md) + [`commands.tsv`](evidence/CF/commands.tsv) | RUN.md 30,102 字节（sha256 `05e423e1…`）：17 步 + 退出码 + 墙钟 + §8 落盘清单 + §9 九条偏差；`commands.tsv` 7,510 B（**18 行 = 表头 + 17 条**，含 exit / wall_s / argv） |
| **要知道判据怎么定的** | [`PREREGISTRATION_CTRLFREQ_001.md`](PREREGISTRATION_CTRLFREQ_001.md) | 85 行，4,532 字节（FROZEN 2026-11-22，sha256 `dcf215fd…`）；P1 置换 / P2 Fisher+Holm / P3 描述；`S-fork` / `S-ab` / `S-null` / `S-ok` / `S-mixed` |
| **要查唯一代码改动的验收** | [`evidence/CF/ab_compare.json`](evidence/CF/ab_compare.json) + [`runner.diff`](evidence/CF/runner.diff) + [`runner_v432.diff`](evidence/CF/runner_v432.diff) + [`runner_v450.diff`](evidence/CF/runner_v450.diff) | A/B **60/60 与 240/240** 逐条相同（`s_ab = "PASS: 60/60 on both runners"`）；diff 含改前/改后 sha256 头 |
| **要查冻结对象** | [`evidence/CF/ckpt_assertions.json`](evidence/CF/ckpt_assertions.json) | 3 个 `round2.pt` **3/3 相符**（各 34,387 B）+ `recheck`（01:17:59）逐位相同 + 引擎 `691bfd77…` 不变 |
| **要查历史复现** | [`evidence/CF/eval_frames2_vs_v450_evidence.json`](evidence/CF/eval_frames2_vs_v450_evidence.json) | 2,816 字节：`frames=2` 与 v4.5.0 冻结证据 **3,600/3,600 行逐条相同、0 不匹配**（归一种子-窗口-episode） |
| **要查保真门（`S-fork`）** | [`evidence/CF/fidelity_d3.json`](evidence/CF/fidelity_d3.json) | 26,495 字节：5/5 断言（前缀 **2,165** / 末帧 8,663 / 18 个常数 18/18 / PARK）+ 第 8,664 帧复现 |
| **要查评测原始行** | [`eval_frames1_seed{0,1,2}.jsonl`](evidence/CF/eval_frames1_seed0.jsonl) / [`eval_frames2_seed{0,1,2}.jsonl`](evidence/CF/eval_frames2_seed0.jsonl) / [`eval_frames4_seed{0,1,2}.jsonl`](evidence/CF/eval_frames4_seed0.jsonl) + [`eval_summaries.json`](evidence/CF/eval_summaries.json) | 9 个文件 × 1,200 行 = **10,800 行**、`invalid = 0`；9 份逐格 summary（含 `decision_frames` / `decisions_cap` / `ckpt_sha256` / `cfg_muted`） |
| **要查音频/进程合规** | [`evidence/CF/audio_audit.json`](evidence/CF/audio_audit.json) | 6,288 字节：`scope = .tmp_v700_cf/work/data`，**57 个 cfg / 57 muted / 0 audible**、`all_muted = true`；本轮自有引擎进程 **0** |
| **要查发布清单** | [`evidence/CF/manifest.json`](evidence/CF/manifest.json) | 10,237 字节：`file_count = 36`、`gates`（D3 / S-ab / ckpt）、`checkpoints` **3 条**、`counts`、`no_statistics`、`problems = []`、`ok = true` |
| **要知道这份索引之外还有什么** | [v6.0.0](../v6.0.0/SUMMARY_FOR_DECISION.md) · [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) · [v5.7.0](../v5.7.0/SUMMARY_FOR_DECISION.md) · [v7.1.0](../v7.1.0/PREREGISTRATION_ADAPT_001.md) | 直接前驱（观测轴 `S-fail`）/ 本轮三个冻结 ckpt 与 `13.4444%` 的来源 / **不要混谈**（它用 1,200 帧预算）/ 后继预注册（跨窗口自适应） |

> **独立分析产物不存在（写作时刻实测）**：`evidence/CF/` 实测 27 个文件（另有 `scripts/` 11 个），**无** `analysis.json`、**无** `ANALYSIS.md`；`RUN.md` §7 与 `manifest.json::no_statistics` 都写明「**DESCRIPTIVE ONLY**，无检验、无 p 值、未裁决 `S-*`」。**本索引与 SUMMARY 里没有一个 p 值。**

## 2. 三十秒版本

- **只改执行粒度**：`--decision-frames` **1 / 2 / 4**（默认 2，即老行为）；**零训练**，三个冻结 `S` checkpoint 在开跑与收尾**两次**校验相符。
- **统一 600 帧预算**：决策上限 600 / 300 / 150；每档 3,600 条（3 种子 × 4 窗口 × 300），三档 **10,800 条**、`invalid = 0`。
- **2 帧（现协议）在均值与尾部都最高**：均值 **196.8917 / 216.565 / 203.9411**、中位 **109 / 106 / 108**（几乎不动）、活满 600 帧 **382 / 484 / 252**（10.6111% / 13.4444% / 7.0000%）。**中位数不动而尾部差 232 条 ⇒ 差别全在上尾。**
- **P1 不成立**：没有任何一档的池化均值 > 2 帧对照（1 帧 −19.6733、4 帧 −12.6239）。
- **P2 不成立**：没有任何一档的活满条数 > 2 帧对照（382 / 252 vs 484）；4 帧只有对照的 **52.07%**。
- **P3（描述性）**：每决策风险 **0.0037318 / 0.00666636 / 0.01757218**（单调上升），每帧风险 **0.0037318 / 0.00333875 / 0.00442229**（2 帧最低；1 帧 ×1.12、4 帧 ×1.32）⇒ 「决策数少了、单次更贵」，**不是更安全**。
- **第三次逐位复现**：`frames=2` 与 v4.5.0 冻结证据 **3,600/3,600 行逐条相同**（前两次：v6.0.0 的 9/9 checkpoint bit-identical、v6.0.0 的 K=12 eval 行 3,600/3,600 逐字段相同）。**测量链无问题。**
- **判定边界（最容易被误写的一条）**：预注册 §2.1 **没有「对照自身最优」这个分支**；`S-null` 的 `|差| < 5 帧` 不满足（19.67 / 12.62 帧），`S-ok` / `S-mixed` 都要求 P1 或 P2 成立 ⇒ **无分支字面命中**。准确表述是「**P1/P2 点估计不成立 ⇒ 控制频率不是瓶颈、维度关闭**（意图读法）」。
- **唯一的代码改动对默认路径零影响**：`v432` +43/−10、`v450` +28/−2；不传参数时 `v432 --mode cfair` **60/60**、`v450 --mode eval` **240/240** 逐条相同 ⇒ **S-ab PASS**；`collect` / `train` 仍按 2 帧。
- **合规**：D3 **5/5**、ckpt **3/3** + 收尾复检、音频 **57/57 muted / 0 audible**、自有引擎进程 **0**、`commands.tsv` **17 步 rc=0**、`manifest.json` `file_count = 36` / `problems = []` / `ok = true`；**无 `git add`/`commit`**，未删/移/覆盖任何资产。
- **不能做**：不能写「显著」（无检验）、不能写「触发 `S-null`」、不能把三档混进「学习进展」表（1 帧/4 帧是新实验条件、本轮零训练）、不能把 3,600 条当独立样本（12 格）、不能混用两种存活口径（差 0.89 / 1.27 / 2.32 帧）。

## 3. 证据一览（`evidence/CF/`，27 个文件 + `scripts/` 11 个）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）[`PREREGISTRATION_CTRLFREQ_001.md`](PREREGISTRATION_CTRLFREQ_001.md) | P1（某档池化均值 > 2 帧，置换 20,000 次）/ P2（某档活满 600 帧 > 2 帧，Fisher + Holm）/ P3（每决策存活率，描述）；`S-fork` / `S-ab` / `S-null` / `S-ok` / `S-mixed` |
| 评测 | 9 份 `eval_frames{1,2,4}_seed{0,1,2}.jsonl`（各 1,200 行）、[`eval_summaries.json`](evidence/CF/eval_summaries.json) | P1–P3 的唯一数据源；`decision_frames` / `decisions_cap` / `ckpt_sha256` / `cfg_muted` / gate 子断言逐格记录 |
| 诊断 | [`diagnostics.json`](evidence/CF/diagnostics.json) | 池化 / 逐种子 / 逐窗口的分布与分位、KM 风险、两种存活口径的差值、`inputs`（9 个 eval 文件的 sha256）；**无检验** |
| 门 1：保真 | [`fidelity_d3.json`](evidence/CF/fidelity_d3.json) | 5/5 断言、前缀 2,165、末帧 8,663、18 个常数候选、PARK |
| 门 2：A/B | [`ab_compare.json`](evidence/CF/ab_compare.json)、`ab_v432_{before,after}.jsonl`、`ab_v450_{before,after}.jsonl`、`runner.diff` / `runner_v432.diff` / `runner_v450.diff` | `v432` **60/60**、`v450` **240/240** 逐条相同（只归一化 `wall_s` / `spawn_ms` / `pid`）；diff 逐 hunk |
| 门 3：冻结 | [`ckpt_assertions.json`](evidence/CF/ckpt_assertions.json) | 3 个 ckpt 的 sha256/字节数 3/3 相符；`recheck` 逐位相同；引擎哈希前后一致 |
| 历史复现 | [`eval_frames2_vs_v450_evidence.json`](evidence/CF/eval_frames2_vs_v450_evidence.json) | **3,600/3,600 行逐条相同、0 不匹配**；汇总同为 484/3,600 = 13.4444%（**额外做的一项，不在任务清单里**） |
| 执行 | [`RUN.md`](evidence/CF/RUN.md)、[`commands.tsv`](evidence/CF/commands.tsv)、[`scripts/`](evidence/CF/scripts) | 17 步 / exit / 墙钟；§9 九条偏差（A/B 不是恰好 60 条、选 `--mode cfair`、多做两项、额外字段、并发、向后兼容、publish 不在 tsv、断言分两段落盘） |
| 音频合规 | [`audio_audit.json`](evidence/CF/audio_audit.json) | 57 个 `th08.cfg` 全 muted、**audible 0**、自有引擎进程 **0**；未触碰既有 audit JSON |
| 发布 | [`manifest.json`](evidence/CF/manifest.json) | `file_count = 36` + 3 个 ckpt + 三道门 + `no_statistics` + `problems = []` + `ok = true`（`created_at` `2026-11-22T01:18:28+0800`） |

## 4. 判据与停止条件（预注册 §2 / §2.1）

| 条目 | 条件 | 本轮结果 |
| --- | --- | --- |
| **P1（主）** | 存在某一档池化存活帧均值 **> 2 帧对照**（置换 20,000 次） | **点估计不成立**（最高档 = 对照自己 216.565；1 帧 −19.6733、4 帧 −12.6239）；**置换未做** |
| **P2** | 存在某一档活满 600 帧 **> 2 帧对照**（Fisher + Holm） | **点估计不成立**（382 / 484 / 252）；**Fisher 未做** |
| **P3** | 决策次数与每决策存活率（描述性） | **描述性成立**：每决策风险 0.0037318 → 0.00666636 → 0.01757218；每帧 0.0037318 / 0.00333875 / 0.00442229 |
| `S-fork` | 保真门失败 | **未触发**（5/5） |
| `S-ab` | 默认路径 A/B 不是 60/60 | **未触发**（60/60 与 240/240） |
| `S-null` | `|差| < 5 帧` **且** Fisher p > 0.2 全不显著 | **不满足**（差 19.6733 / 12.6239 帧；且无检验） |
| `S-ok` | 某一档的 P1 **与** P2 都成立 | **未命中**（两条都不成立） |
| `S-mixed` | 只有 P1 或只有 P2 成立 | **未命中**（两条都不成立） |
| **实际结果** | **对照（2 帧）自身在均值与尾部都最优** | **无分支覆盖** ⇒ 按**意图**判「控制频率不是瓶颈、该维度关闭」 |

> **这是本轮最需要写进下一份预注册的东西**：`S-null` 的门槛是「|差| < 5 帧」，而实际差是 12–20 帧却**没有任何一档更好** —— 判据在这条现实路径上没有出口。补法是显式加一条「若对照在所有终点上最优 ⇒ 判该维度不是瓶颈、关闭」。

## 5. 开放项（接手必须先决定的五件事）

1. **补「对照自身最优」分支** —— 见 §4 的边界说明；这是**判据工程**问题，不是数据问题。
2. **补检验** —— P1（置换 20,000 次）与 P2（Fisher + Holm）的数据都在 `eval_frames{1,2,4}_seed*.jsonl` 里，成本低；但要按 **12 格聚类**做，否则区间会被 3,600 条压窄。
3. **不要再往 5/6 帧推** —— 三档里 2 帧的每帧风险最低、均值与尾部都最高；预注册 §2.1 的处方是「此后不再动接口，转**动作集**（停火/纯聚焦、更细方向拆分）」。
4. **窗口 17 与窗口 11/18 的 10 倍差** —— 30.1111% vs 2.1–3.4%（同为 2 帧档）；这是比控制频率大一个量级的因子，但本轮没有跨窗口判据。
5. **零训练 ⇒ 没有新 checkpoint** —— `.tmp_v700_cf/` 下无 `ckpt/`；若下一轮按 `S-ok` 的处方在最优档位上重跑训练，才需要登记新 ckpt。

## 6. 与相邻版本的关系

| 版本 | 与 v7.0.0 的关系 |
| --- | --- |
| [v6.0.0](../v6.0.0/SUMMARY_FOR_DECISION.md) | **直接前驱（换轴的原因）**：观测 K=12 vs K=48 在完整 DAgger 管线上 ⇒ **P1/P2 不成立、P3 成立 ⇒ `S-fail`**，观测维度关闭。v7.0.0 因此转向**接口维度**（控制频率）。注意它的 K=48 实测是 **11.8333%**，而 v7.0.0 预注册 §0 转述为「≈12.5%」（SUMMARY §6.3 第 2 条）。 |
| [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) | **本轮三个冻结 ckpt、`13.4444%` 与 3,600 行冻结证据的来源**。本轮的 2 帧档与它**逐条相同**（不是「差不多」）。 |
| [v5.7.0](../v5.7.0/SUMMARY_FOR_DECISION.md) | **不要混谈**：它用 **1,200 帧预算**，本轮是 600 帧；它的冻结参照是 `14.0000% / 127.8628`，本轮是 `13.4444%`。 |
| [v7.1.0](../v7.1.0/PREREGISTRATION_ADAPT_001.md) | **后继预注册**（跨窗口自适应）：写作时刻该目录**只有预注册一个文件**（4,374 B），`evidence/` 与 `.tmp_v710_adapt/` **都不存在**；本索引不复制它的任何结论。 |
| [v5.9.0](../v5.9.0/README_INDEX.md) | 跨轮综合（v4.4.0 → v5.7.0），写于 **2026-11-21**；它的「每决策风险 0.0078–0.0153」被本轮预注册 §0 引用，但那个带与**朴素**口径（2 帧 **0.00793011**）自洽、与**KM** 口径（2 帧 **0.00666636**）不自洽（SUMMARY §6.3 第 5 条）。 |

## 7. 路径与复现约定

| 项 | 值 |
| --- | --- |
| 执行环境 | WSL，仓库 `/mnt/d/WorkShop/Touhou_RL`（Windows 侧 `D:\WorkShop\Touhou_RL`），venv `/root/v400-venv/bin/python`（Python 3.10.12、torch 2.14.1+cu130、numpy 2.2.6） |
| 引擎 | `/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern`，sha256 `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`（4,836,008 B；与两个 runner 的 `ENGINE_SHA256` 相符） |
| 被测策略 | `.tmp_v450_cf/ckpt/seed{0,1,2}/round2.pt`（各 34,387 B；sha256 `4abee069…` / `a93746bb…` / `c69960fc…`）—— **冻结、零训练** |
| 改动文件 | `tools/rl/v432_fork_arm.py`（`c018758b… → 33235506…`，+43/−10）、`tools/rl/v450_cf_label.py`（`978c7cca… → b7ab0ebe…`，+28/−2）；`--decision-frames` 默认 **2** |
| 工作目录 | `.tmp_v700_cf/`（不发布：`work/data/…` 私有引擎数据、`eval/`、`logs/`、`py/`、`smoke/`；**无 `ckpt/`** —— 本轮零训练） |
| 复跑入口 | `RUN.md` §4 的 9 条命令模板（`--decision-frames <1\|2\|4> --decisions <600\|300\|150>`）；门与 A/B 见 §2；`publish` 手工调用（`RUN.md` §9 第 8 条） |
| 只读约束 | 本轮只写两个 runner + `Document/Update/Alpha/v7.0.0/**` + `.tmp_v700_cf/**`；未触 `touhou_rl/**`、`third_party/**`、既有版本目录、预注册；**无 `git add`/`commit`**、**无 `pkill -f`**、未删除/移动/覆盖任何资产 |
| 音频（AGENTS.md §9） | 每次启动前 `v400_make_cfg.py --out` 重新生成静音 `th08.cfg`（四字段全 0，`--inspect` 不通过就**拒绝启动**）+ `SDL_AUDIODRIVER=dummy` + `unset DISPLAY WAYLAND_DISPLAY`；审计 **57/57 muted、0 audible**，本轮自有引擎进程 **0** |
| 不要做的事 | 不要写「显著」（无检验）；不要写「触发 `S-null`」；不要把 1 帧/4 帧放进「学习进展」表；不要把 3,600 条当独立样本（12 格）；不要混用两种存活口径（差 0.89 / 1.27 / 2.32 帧）；不要把 600 帧的成功率与 1,200/1,800 帧预算的结果混谈 |
