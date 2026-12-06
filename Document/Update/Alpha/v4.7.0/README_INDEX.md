# 索引 — v4.7.0 监督初始化 + 终点化 RL 微调（BCRL-001，接手从这里开始）

> v4.7.0 只改一件事：**把 v4.5.0 的监督权重当作 RL 的初始策略**（RL 种子 k 载入监督种子 k 的 `round2.pt`），
> 再用 v4.4.0 的 `--learner terminal` 微调 4,000 episode。奖励、模型、窗口、起点、样本量、学习率 **3e-3 全部不变**。
> **运行器一行未改**（`tools/rl/v432_fork_arm.py` sha256 `ae43ec9c…`，与 v4.4.0 收尾相同）；本轮只新增证据目录与 `.tmp_v470_bcrl/**`。

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 217 行（§0 一句话结论 + P1/P2/P3/P4 判据表 + 有效性诊断） |
| **要核某个数字** | [`evidence/BCRL/ANALYSIS.md`](evidence/BCRL/ANALYSIS.md) | 206 行（每个数字从 JSONL 重算） |
| **要复跑实验** | [`evidence/BCRL/RUN.md`](evidence/BCRL/RUN.md) | 468 行（17 条命令 + 退出码 + 墙钟 + 9 条偏差全列） |
| **要知道判据怎么定的** | [`PREREGISTRATION_BCRL_001.md`](PREREGISTRATION_BCRL_001.md) | 80 行（冻结，sha256 `2a670387…`） |
| **要核对「载入的真是那份 ckpt」** | [`evidence/BCRL/init_assertions.json`](evidence/BCRL/init_assertions.json) | A1–A8 × 3 种子、`max\|Δparam\| = 0.0`、3 条负对照 `rc=1` |
| **要机器可读的全部计数** | [`evidence/BCRL/diagnostics.json`](evidence/BCRL/diagnostics.json) | 训练 / dev / 零步控制 / 参考臂的来源 sha256 与逐格统计 |
| **要看命令原文** | [`evidence/BCRL/commands.tsv`](evidence/BCRL/commands.tsv) + `exec.sh` | 17 条命令的 tag / rc / 墙钟 / 完整参数 |
| **要看收尾快照** | [`evidence/BCRL/final_status.txt`](evidence/BCRL/final_status.txt) | `th08-modern_total = 59`、**`th08-modern_mine = 0`**、其它代理文件的 mtime 清单 |
| **要看多轮合起来的对照** | [`../v4.9.0/evidence/ENS/CROSS_ROUND_4.md`](../v4.9.0/evidence/ENS/CROSS_ROUND_4.md) | 114 行（本批次唯一跨轮文件） |
| **要看父路线** | [v4.4.0](../v4.4.0/SUMMARY_FOR_DECISION.md) · [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) | 终点化奖励（随机初始化）/ 反事实监督 |

## 2. 三十秒版本

- **改动**：初始化 = v4.5.0 的 `round2.pt`（三种子一一对应）；**其余全同 v4.4.0**（含 lr 3e-3，明确不降，避免多因子）。
- **硬门**：init 载入 A1–A8 **3/3 通过**（`max|Δparam| = 0.0`）+ 3 条负对照 **rc=1**（fail-closed）+ 3 条 `--episodes 0` 端到端复核 3/3；
  D3 保真 **5/5**（前缀 2,165 / 0 不符）；音频 **43/43 muted**。
- **P1 三条全失败**：dev 池化 **1/3,600 = 0.0278%**（CP95 [0.0007%, 0.1547%]）、**1/4** 窗口（w17）、**1/3** 种子（seed0）。
- **CP95 上界 0.1547% < `C-fair` 的 1.1667%** ⇒ 在这 12 个固定格上**可判定地**差于均匀随机。
- **落 `S-degrade`**：0.0278% < v4.4.0 的 4.4722% ⇒ **161×** 更差（相对下降 99.38%）。
- **零步控制把责任钉在 RL 步数上**：同一 runner、同一 ckpt，**0 步 436/3,600 = 12.1111%** → **4,000 步 1/3,600 = 0.0278%**（**436×**，单侧 p = 1.06142e-135）。
  但零步 436 ≠ v4.5.0 自报的 484（差 48 条，双尾 p = 0.0970414）⇒ **分布一致、RNG 流不同**。
- **本轮没有 greedy 臂**：3,600 行是抽样执行，**8/12 格 `distinct ≤ 4`、2 格 = 1**（seed1/w17 恒 36.0、seed1/w18 恒 31.0），池化 `distinct = 110`、`n_eff = 14.9303`。
- **collapse 可逐位复现**：seed1/w17 重跑 300/300 行相同（差异字段 `{}`）⇒ 是策略性质，不是运行时噪声。
- **训练 vs dev 267×**：890/12,000 = 7.4167% vs 1/3,600 = 0.0278%；训练块 13.47% → 最后一块 **1.00%**（seed1/seed2 最后 500 各 0/500）。

## 3. 证据文件一览（`evidence/BCRL/`，物理 38 个文件；`manifest.json` 登记 35 个）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）`PREREGISTRATION_BCRL_001.md` | 冻结的 P1(a)(b)(c) / P2 / P3 / P4 / S-init / S-fork / S-degrade / S-ok |
| 保真门 D3 | `fidelity_v470.json` | 五条断言 5/5、前缀 2,165 / 0 不符、`R24` 18/18、PARK `pid=502 frame=8663` |
| 初始化门 | `init_assertions.json`、`v470_init_assert.py` | 按路径 import 运行器的 `make_arm()`；逐张量 sha256 定义、A1–A8、`fresh`/`after_load`/`ckpt` 三种 `state_dict` 合并 sha256 |
| 负对照 | `make_negctl.py`、`negctl_logs.txt`、`run_negctl.sh` | 缺 ckpt / 形状错 / 多余键 → **全部 rc=1**（S-init 的 fail-closed 证据） |
| 端到端复核 | `run_e2e_init.sh` | `--episodes 0 --ckpt` 三次，容器 34,609 B，`max\|Δparam\| = 0.0` |
| 训练 | `train_seed{0,1,2}.jsonl`（各 4,000 行）、`run_train_all.sh` | 三种子 × 4,000 episode × 300 决策；890/12,000 = 7.4167% |
| 评测（P1） | `eval_armA_seed{0,1,2}.jsonl`（各 1,200 行）、`run_eval_all.sh` | 3 种子 × 4 dev 窗口 × 300 = 3,600；`invalid = 0` |
| 零步控制 | `zerostep_eval_seed{0,1,2}.jsonl`（各 1,200 行）、`run_controls.sh` | 同一 runner 直接评 v4.5.0 ckpt（0 步）：**436/3,600 = 12.1111%** |
| 确定性复算 | `detcheck_seed1_w17.jsonl`、`detcheck_compare.json`、`compare_det.py` | seed1/w17 的 300 条重跑：**300/300 逐条相同**，差异字段 `{}` |
| 统计 | `analysis.json`、`ANALYSIS.md`、`diagnostics.py` | P1–P4 与 S-*、CP95、`R75` 实际水平、伪重复（`n_eff`）、训练曲线分块、与 RUN.md 的 3 处口径差异 |
| 机器可读计数 | `diagnostics.json` | 训练 / dev / 控制 / 参考臂的逐格统计 + 每个来源文件的 sha256 |
| 合规 | `audio_cfg_audit_self.json`、`audit_audio_self.py` | **43/43 muted、0 audible、size_not_60 = 0**；只 import `decode`，不调用 `main()`（不覆盖 v4.3.1 的审计 JSON） |
| 执行 | `commands.tsv`、`exec.sh`、`progress.sh`、`final_status.txt` | 16 条命令的 tag / rc / 墙钟；收尾进程快照 `th08-modern_mine = 0` |
| 自检 | `verify_run_md.py`、`make_run_md.py` | RUN.md 的每个数字由脚本从原始产物生成（无手抄） |
| 清单 | `manifest.json`（35 条） | 本目录每个文件的 sha256 与字节数 |
| 跨轮 | （v4.9.0 下）`CROSS_ROUND_4.md` | 12 个臂并排、单位敏感性、判定汇总 |

## 4. 复现命令（一条）

```powershell
python .tmp_analysis_46_49\analyze_46_49.py
```

脚本真实路径：`.tmp_analysis_46_49/analyze_46_49.py`（7,062 B；同目录还有 `build_47.py`、`render_47.py`、`cross.py`、`arms.py`、`common.py`、`integrity.py`、`outputs.sha256`）。
它**离线**运行（引擎启动 **0** 次），读 `eval_armA_seed*.jsonl` / `zerostep_eval_seed*.jsonl` / `train_seed*.jsonl` / `detcheck_seed1_w17.jsonl` 重算本摘要与 `ANALYSIS.md` 的全部数字，并同时产出 `CROSS_ROUND_4.md`；除 `created_utc` 外逐字节确定。
**两点必须说明**：(i) 该目录属 `.gitignore` 的临时目录，若已被清理则**只能读 `analysis.json`，不能声称重算过**；(ii) **本次写作没有运行它**（重跑会覆盖 `analysis.json` / `ANALYSIS.md`）。
**要重跑实验本身**（会启引擎）：命令原文在 `evidence/BCRL/commands.tsv`（16 条）与 `exec.sh` / `run_train_all.sh` / `run_eval_all.sh` / `run_controls.sh` / `run_e2e_init.sh` / `run_negctl.sh`，
**必须先按 `AGENTS.md` §9.3 关声并核验 cfg**；记录中的实际入口是 `wsl` 下的 `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py …`。

## 5. 范围与红线

- **运行器一行未改**：`tools/rl/v432_fork_arm.py` sha256 `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b`，与 v4.4.0 收尾相同（`--learner terminal` 与 `--load-policy` 当时已存在；本轮也没加 `--init-assert` 开关）。
- **未修改** `touhou_rl/**`、`/root/Touhou_RL/third_party/**`、`Document/Update/Alpha/{v4.3.x,v4.4.0,v4.5.0,v4.6.0}/**`、任何预注册；**新增路径只有** `Document/Update/Alpha/v4.7.0/**` 与 `.tmp_v470_bcrl/**`。
- **未触碰** `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、`.tmp_v450_cf/**`（只读载入）、`/root/v400-data`、既有 ckpt 与引擎二进制（引擎 sha256 `691bfd77…`，运行器每次启动前校验）。
- **音频**：本轮私有目录 **43/43 muted、0 audible**；共享审计脚本（会写死 `v4.3.1/evidence/R14/audio_cfg_audit.json`）**未运行**。
- **未** `git add` / `commit`；**未** `pkill -f`；`th08-modern_mine = 0`（其余 59 个属于别的代理，未做任何操作）。
- **记录在案**：其余 59 个引擎进程属 `.tmp_v480_hz` 等其它代理；`final_status.txt` §3b 逐个列出了「晚于本轮开始时刻」的文件，其中没有一个路径属于本轮。
