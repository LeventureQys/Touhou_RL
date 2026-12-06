# 索引 — v4.9.0 三监督种子的集成（ENS-001，接手从这里开始）

> v4.9.0 **不训练任何东西**：把 v4.5.0 的三个监督 `round2.pt` 的 18 维安全 logits **算术平均**（`z_ens = (z_0+z_1+z_2)/3`），
> 再分别用 argmax（greedy）与 `softmax(z_ens/1.0)`（stochastic）评测，检验「集成是否能同时改善刀刃性与成功率」。
> 只新增一个执行器 `tools/rl/v490_ens_eval.py`（sha256 `3588de46…`）；其余全部 import v4.5.0 / v4.3.2 的代码。

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 219 行（§0 一句话结论 + P1/P2 判据表 + 有效性诊断） |
| **要核某个数字** | [`evidence/ENS/ANALYSIS.md`](evidence/ENS/ANALYSIS.md) | 157 行（每个数字从 JSONL 重算） |
| **要复跑实验** | [`evidence/ENS/RUN.md`](evidence/ENS/RUN.md) | 367 行（步骤 / 退出码 / 墙钟 / 10 条偏差全列） |
| **要知道判据怎么定的** | [`PREREGISTRATION_ENS_001.md`](PREREGISTRATION_ENS_001.md) | 66 行（冻结，sha256 `cb21197b…`） |
| **要查集成规则与 ckpt** | [`evidence/ENS/ensemble_weights.json`](evidence/ENS/ensemble_weights.json) | 三个 ckpt 的 sha256（3/3 匹配）、平均方式、greedy 并列规则、采样器种子 −993 |
| **要核对 harness 可比** | [`evidence/ENS/control.json`](evidence/ENS/control.json) | seed0 单独走 v4.5.0 路径：102 / 300 / 300 / 32，**4/4** 匹配 |
| **要看成员不一致性** | [`evidence/ENS/disagreement.json`](evidence/ENS/disagreement.json) | **不是判据**（`status = "not a criterion"`）；`19,103 / 200,435 = 9.5308%` |
| **要看多轮合起来的对照** | [`evidence/ENS/CROSS_ROUND_4.md`](evidence/ENS/CROSS_ROUND_4.md) | 114 行（本批次唯一跨轮文件，就在本目录） |
| **要看父路线** | [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) | 三个成员就是 v4.5.0 的 ckpt |

## 2. 三十秒版本

- **零训练**：三个成员 = v4.5.0 的 `round2.pt` 逐位原样；集成只是**执行侧规则**（logits 算术平均 → argmax / softmax 采样）。
- **硬门**：D3 保真 **5/5**（前缀 2,165 / 0 不符）、三个 ckpt sha256 **3/3** 匹配 v4.5.0 `train_index.json`、harness 控制 **4/4**、音频 **31/31 muted**。
- **P1 不成立**：stochastic **141/1,200 = 11.7500%**（episode，CP95 [9.9818%, 13.7080%]）**没超过** v4.5.0 的 13.4444%（差 **-1.6944%**，0.8740×）。
- **P1 但区间包含阈值**：单侧 Fisher「v4.5.0 > 集成」**p = 0.0710025** ⇒ **不能说集成更差**。
- **P2 不成立**：greedy **0/4** 窗口（门槛 ≥3/4）；1,200 行 = **4 个**确定性结果，`n_eff = 4.0`，4 单位 CP95 [0.0000%, 60.2365%]。
- **落 `S-worse`**：P1 与 P2 都不成立 ⇒ 判「集成无效；下一轮回到单模型 + 数据/观测改进」。
- **机制逐窗口可见**：w12 集成 116 即死（成员 236/279/300）、w17 集成 36（成员 59/300/300）——正是 v4.5.0 唯一能走满的两个窗口；2/4 对 0/4 的 Fisher p = 0.0666667，配对符号检验最小 p = 0.0625。
- **成员很不一致**：200,435 个决策里三者 argmax 全一致只有 **19,103 = 9.5308%**；w17/w18 的 greedy 轨迹里 **0/11,100、0/9,600**。
- **两遍完整评测逐格同数**（脚本修订只差 disagreement 写入器与汇编器，决策路径未变），发布行全部来自第二遍。

## 3. 证据文件一览（`evidence/ENS/`，物理 12 个文件；`manifest.json` 登记 8 个）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）`PREREGISTRATION_ENS_001.md` | 冻结的 P1（stochastic > 13.4444%）/ P2（greedy 成功窗口 ≥3/4）/ S-fork / S-worse / S-ok |
| 保真门 D3 | `fidelity_d3.json` | 五条断言 5/5、前缀 2,165 / 0 不符、`R24` 18/18、PARK `pid=79033 frame=8663`、重复 spawn 18/18 逐位相同 |
| 评测（P2） | `eval_greedy.jsonl`（1,200 行） | 每窗 300 条、四窗 `distinct_returns = 1`；`return` 56 / 116 / 36 / 31 |
| 评测（P1） | `eval_stochastic.jsonl`（1,200 行） | 每窗 300 条；w11 6 / w12 54 / w17 75 / w18 6，池化 **141/1,200** |
| 集成定义 | `ensemble_weights.json` | 三 ckpt sha256 + `registered_in_sha256`、平均方式、`argmax_smallest` 说明、`generator = −993`、`policy_seed = -1` 哨兵 |
| 不一致性 | `disagreement.json` | 逐 (窗口, kind) 的决策数、三者一致数、两两一致率、argmax 直方图（`windows` / `by_kind` / `pooled_both_kinds`）；**非判据** |
| 控制 | `control.json` | seed0 greedy 四窗的 `return_decisions` 与 v4.5.0 §5.1 冻结值对照：**4/4** 匹配 |
| 合规 | `audio_audit.json` | **31/31 muted、0 audible**；`shared_audit_untouched = v4.3.1/evidence/R14/audio_cfg_audit.json` |
| 统计 | `analysis.json`、`ANALYSIS.md` | P1/P2 的 CP95、阈值包含判定、`n_eff`、分母敏感性、成员逐窗对照、disagreement 账目核查、与 RUN.md 的 3 处口径差异 |
| 跨轮 | `CROSS_ROUND_4.md` | 12 个臂并排、逐窗口 stochastic 并排、单位敏感性（distinct / n_eff）、判定汇总、均值 vs 成功率 |
| 执行 | `RUN.md` | 7 个编号步骤（3/4 各跑两遍完整评测）的 rc 与墙钟、D3 三次调用的说明、10 条偏差 |
| 清单 | `manifest.json`（8 条） | 本目录每个文件的 sha256、字节数、源路径与源 sha256 |

> 未列进 `manifest.json` 的 4 个文件：`analysis.json`、`ANALYSIS.md`、`CROSS_ROUND_4.md`（由**独立分析轮**写入）、`manifest.json` 自身。

## 4. 复现命令（一条）

```powershell
python .tmp_analysis_46_49\analyze_46_49.py
```

脚本真实路径：`.tmp_analysis_46_49/analyze_46_49.py`（7,062 B；同目录还有 `build_49.py`、`render_49.py`、`cross.py`、`arms.py`、`common.py`、`integrity.py`、`outputs.sha256`）。
它**离线**运行（引擎启动 **0** 次），读 `eval_greedy.jsonl` / `eval_stochastic.jsonl` 重算本摘要与 `ANALYSIS.md` 的全部数字，并**在本目录生成 `CROSS_ROUND_4.md`**；除 `created_utc` 外逐字节确定，哈希见 `.tmp_analysis_46_49/outputs.sha256`。
**两点必须说明**：(i) 该目录属 `.gitignore` 的临时目录，若已被清理则**只能读 `analysis.json`，不能声称重算过**；(ii) **本次写作没有运行它**（重跑会覆盖 `analysis.json` / `ANALYSIS.md` / `CROSS_ROUND_4.md`）。
**要重跑评测本身**（会启引擎）：步骤与命令原文见 `evidence/ENS/RUN.md` §1，入口是 `tools/rl/v490_ens_eval.py --mode {control,eval,assemble,audit,publish}`，
**必须先按 `AGENTS.md` §9.3 关声并核验 cfg**；D3 门由 `tools/rl/v432_fork_arm.py --mode fidelity --seeds 12` 独立跑，且必须**先 PASS 再评测**。

## 5. 范围与红线

- **未训练、未载入不同权重**：三个成员是 v4.5.0 的 `round2.pt` **逐位原样**（`policy.eval()`；`Policy` 无 dropout ⇒ logits 确定）；ckpt **只读**，从不复制进 `.tmp_v490_ens`。
- **新增路径只有**：`tools/rl/v490_ens_eval.py`、`Document/Update/Alpha/v4.9.0/evidence/ENS/**`、`.tmp_v490_ens/**`。
- **未修改** `touhou_rl/**`、`tools/rl/v43*.py`、`tools/rl/v45*.py`、其它 `Document/Update/Alpha/**`、`.tmp_v450_cf/**`、`/root/Touhou_RL/third_party/**`；`manifest.json` 的 **8/8** 条目仍等于清单值。
- **音频**：本轮私有目录 **31/31 muted、0 audible**；共享审计脚本（会写死 `v4.3.1/evidence/R14/audio_cfg_audit.json`）**未使用**。
- **未** `git add` / `commit`；**未** `pkill`；未对 `.tmp_v490_ens` 之外的任何进程发信号。
- **记录在案的两处缺口**（详见摘要 §6.1/§6.2）：本轮**没有**「属于 `.tmp_v490_ens` 的引擎进程数 = 0」的显式快照；`disagreement.json` 的逐决策 argmax **没有**落进公开 JSONL，外部只能核账目。
- **记录在案的环境**：本轮期间别的代理有 **93–99** 个 `th08-modern` 在跑（`.tmp_v480_hz`、`.tmp_v470_bcrl` …），**只影响计时**（greedy 两遍 187.5 s vs 231.8 s，同样的 1,200 条）。
