# 索引 — v4.6.0 多锚点反事实监督（MA-001，接手从这里开始）

> v4.6.0 只做一件事：**把训练标签从「只有 frame 8663 一个起点」扩到「同一批磁带的 3 个锚点」**（7000 / 8000 / 8663），
> 评测协议**完全不变**（起点仍是 frame 8663、600 帧、4 个 dev 窗口、`R28` 冻结切分）。
> 引擎零改动；**只新增**一个执行器 `tools/rl/v460_ma_label.py`（sha256 `aea8000c…`），标签与评测全部 import v4.5.0 的代码。

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 212 行（§0 一句话结论 + P1/P2 判据表 + 有效性诊断） |
| **要核某个数字** | [`evidence/MA/ANALYSIS.md`](evidence/MA/ANALYSIS.md) | 203 行（每个数字从 JSONL 重算） |
| **要复跑实验** | [`evidence/MA/RUN.md`](evidence/MA/RUN.md) | 545 行（15 步 + 退出码 + 墙钟 + 11 条偏差全列） |
| **要知道判据怎么定的** | [`PREREGISTRATION_MA_001.md`](PREREGISTRATION_MA_001.md) | 99 行（冻结，sha256 `d8e87d17…`） |
| **要查标签本身** | [`evidence/MA/labels_stats.json`](evidence/MA/labels_stats.json) + `labels_round{0,1}.jsonl` | 574 状态 / 10,332 标签，逐格 stride 与成本 |
| **要查训练** | [`evidence/MA/train_index.json`](evidence/MA/train_index.json) + `train/seed{S}_round{R}.json` | 10 次训练（200 epoch、BCE、acc、ckpt sha256） |
| **要核对标签器** | [`evidence/MA/labeller_selfcheck.json`](evidence/MA/labeller_selfcheck.json) | H=600 的 18/18 逐位对照（4,554 child frame / 1.927 s） |
| **要看同种子对照** | [`evidence/MA/compare_v450.json`](evidence/MA/compare_v450.json) | 仅描述性计数（无检验、无区间、无判定） |
| **要看多轮合起来的对照** | [`../v4.9.0/evidence/ENS/CROSS_ROUND_4.md`](../v4.9.0/evidence/ENS/CROSS_ROUND_4.md) | 114 行（本批次唯一跨轮文件） |
| **要看姊妹轮** | [v4.5.0](../v4.5.0/SUMMARY_FOR_DECISION.md) · [v4.7.0](../v4.7.0/SUMMARY_FOR_DECISION.md) · [v4.9.0](../v4.9.0/SUMMARY_FOR_DECISION.md) | 单锚点监督 / BC 初始化 / 集成 |

## 2. 三十秒版本

- **改动**：训练锚点 1 → 3（7000/8000/8663，同一批磁带 13–16）；同时 DAgger 3 → **2 轮**、标签数据集在 5 个种子间**共享**、训练种子 3 → **5** ⇒ **不是单因子**。
- **标签**：**574 个状态 / 10,332 条候选标签**（= v4.5.0 的 5,166 / 92,988 的 **1/9.00**）；safe 率 59.2238%；
  **全 unsafe 83（14.46%）**、**全 safe 63（10.98%）** ⇒ **25.44%** 的状态零排序信号（v4.5.0 是 19.76%）。
- **硬门**：标签器自检 **18/18**（H=600 逐位等于 `R24`）、D3 保真 **5/5**（前缀 2,165 / 0 不符）、音频 **86/86 muted**、**15/15** 步 `rc=0`。
- **P1 失败两次**：greedy **1/20 = 5.0000%** 格（只有 seed3/w12）；**1/4** 窗口、**1/5** 种子 ⇒ **`S-no-cover` 触发**，判「多锚点覆盖不足以解决跨窗口泛化」。
- **greedy 的 6,000 行只有 20 个不同结果**（每格 300 行逐位相同）：`ICC = 1.0`、design effect **300**、`n_eff = 20`；格级 CP95 [0.1265%, 24.8733%] 是行池化宽度的 **22.0977 倍**。
- **stochastic**：**309/6,000 = 5.1500%**（C-fair 1.1667%，4.4142857143×，p = 2.84074e-12），**4/4 窗口、5/5 种子、20/20 格**都有成功——**到处有一点成功，但没有一处接近满段**。
- **数据量不是可声称的原因**：全 safe 占比涨到 9.95× 是「锚点前移」的直接后果；80/格上限**从未生效**（最大格 61）；轨迹早死才是状态少的原因。

## 3. 证据文件一览（`evidence/MA/`，物理 31 个文件；`manifest.json` 登记 28 个）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）`PREREGISTRATION_MA_001.md` | 冻结的 P1(a)(b)(c) / P2 / S-label / S-fork / S-no-cover / S-ok |
| 保真门 D3 | `fidelity_d3.json` | 五条断言 5/5、前缀 2,165/0 不符、`R24` 18/18、PARK `pid=1366 frame=8663`、`engine_sha256_match = true` |
| 标签器门 | `labeller_selfcheck.json` | H=600、window 12、`matched = 18`、`all_pass = true`、4,554 child frame / 1.927 s、`max_concurrent_children = 1` |
| 标签 | `labels_round0.jsonl`（264 行）、`labels_round1.jsonl`（310 行） | 每行 18 个 `safe` 与 `alive_frames` + `obs` + child 生命周期 + 逐帧 hash 走带记录 |
| 标签统计 | `labels_stats.json` | 逐轮/逐锚点/逐窗口的状态数、safe 率、全 unsafe / 全 safe、stride 计划、单状态成本（mean 1.0353 s / median 1.1528 s） |
| 采集结果 | `collect_outcomes.json` | 24 个 (轮, 窗口, 锚点) 单元的走带、PARK、死亡帧、`died = true` 全记录 |
| 训练 | `train/seed{0..4}_round{0,1}.json`、`train_index.json` | 10 次训练（200 epoch 曲线、最终 BCE、train acc、ckpt sha256、34,387 B） |
| 评测（P1） | `eval_greedy.jsonl`（6,000 行）、`eval_greedy_summary.json` | 5 种子 × 4 窗口 × 300；20/20 格 `distinct_returns = 1` |
| 评测（P2） | `eval_stochastic.jsonl`（6,000 行）、`eval_stochastic_summary.json` | 5 种子 × 4 窗口 × 300；格内 `distinct` 77–158 |
| 训练窗口诊断 | `eval_greedy_train.jsonl`（6,000 行）、`eval_greedy_train_summary.json` | **不属于 P1/P2**：训练窗口 13–16 上 600/6,000 = 10.0000% |
| 统计 | `analysis.json`、`ANALYSIS.md` | P1 三条款、P2 与 `R75` 实际水平/功效、伪重复（ICC / design effect / n_eff）、标签侧质量、与 RUN.md 的 3 处口径差异 |
| 同种子对照 | `compare_v450.json` | seeds 0/1/2 的 v4.5.0 vs v4.6.0 逐窗口裸计数（**无检验**） |
| 合规 | `audio_audit.json`、`env.json` | 86/86 muted、0 audible；引擎与 7 个模块的 sha256 |
| 自检 | `run_md_verification.txt` | RUN.md 每个计数的重新推导（90 项检查 / 0 失败） |
| 清单 | `manifest.json`（28 条） | 本目录每个文件的 sha256、字节数与源路径 |
| 跨轮 | （v4.9.0 下）`CROSS_ROUND_4.md` | 12 个臂并排、单位敏感性（distinct / n_eff）、判定汇总 |

## 4. 复现命令（一条）

```powershell
python .tmp_analysis_46_49\analyze_46_49.py
```

脚本真实路径：`.tmp_analysis_46_49/analyze_46_49.py`（7,062 B；同目录还有 `common.py`、`arms.py`、`cross.py`、`build_46.py`、`render_46.py`、`integrity.py`、`outputs.sha256`）。
它**离线**运行（引擎启动 **0** 次），读原始 JSONL/JSON 重算本摘要与 `ANALYSIS.md` 里的全部数字，并同时产出 `CROSS_ROUND_4.md`；除 `created_utc` 外逐字节确定，哈希见 `.tmp_analysis_46_49/outputs.sha256`。
**两点必须说明**：(i) 该目录属 `.gitignore` 的临时目录，若它已被清理则**只能读 `analysis.json`，不能声称重算过**；(ii) **本次写作没有运行它**（任务要求不改既有文件，重跑会覆盖 `analysis.json` / `ANALYSIS.md`）。

## 5. 范围与红线

- **未修改** `touhou_rl/**`、`tools/rl/v43*.py`、`tools/rl/v45*.py`、`Document/Update/Alpha/{v4.3.1,v4.3.2,v4.3.3,v4.4.0,v4.5.0}/**`、任何预注册；
  `v450_cf_label.py`（`b18ce904…`）与 `v432_fork_arm.py`（`ae43ec9c…`）的 sha256 与运行前相同。
- **本轮只新增** `tools/rl/v460_ma_label.py`、`Document/Update/Alpha/v4.6.0/evidence/MA/**`、`.tmp_v460_ma/**`；checkpoint 留在 `.tmp_v460_ma/ckpt/`（只登记 sha256，不进 `Document/`）。
- **未触碰** `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、`/root/v400-data`、既有 checkpoint 与引擎二进制（引擎 sha256 `691bfd77…`，每次启动前校验）。
- **音频**：本轮私有目录 **86/86 muted、0 audible**；共享审计脚本（会写死 `v4.3.1/evidence/R14/audio_cfg_audit.json`）**未运行**。
- **未** `git add` / `commit`；**未** `pkill`；`.tmp_v460_ma` 归属的 `th08-modern` 进程收尾为 **0**。
- **记录在案**：本轮进行中另一实验（`.tmp_v470_bcrl`，峰值约 27 个引擎进程）在跑，**只影响计时**。
