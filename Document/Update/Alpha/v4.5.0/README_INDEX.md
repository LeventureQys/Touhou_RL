# 索引 — v4.5.0 反事实标签监督（接手从这里开始）

> v4.5.0 只做一件事：**把「每决策选安全动作」变成有逐动作标签的监督问题**——
> 用 fork child 当标签器（每状态 18 个候选各推进 H=120 帧），再用 **DAgger 3 轮**把策略推到自己的状态分布上。
> 引擎零改动；本轮**只新增**一个执行器 `tools/rl/v450_cf_label.py`，其余全部 import 复用。

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 142 行 |
| **要核某个数字** | [`evidence/CF/ANALYSIS.md`](evidence/CF/ANALYSIS.md) | 187 行（每个数字从 JSONL 重算） |
| **要复跑实验** | [`evidence/CF/RUN.md`](evidence/CF/RUN.md) | 413 行（24 步 + 退出码 + 墙钟 + 偏差全列） |
| **要知道判据怎么定的** | [`PREREGISTRATION_CF_001.md`](PREREGISTRATION_CF_001.md) | 133 行（冻结） |
| **要查标签本身** | [`evidence/CF/labels_stats.json`](evidence/CF/labels_stats.json) | 每轮 / 每种子 / 每窗口计数 |
| **要查训练曲线** | [`evidence/CF/train_index.json`](evidence/CF/train_index.json) + `evidence/CF/train/*.json` | 9 次训练（200 epoch / BCE / acc / ckpt sha256） |
| **要核对标签器** | [`evidence/CF/labeller_selfcheck.json`](evidence/CF/labeller_selfcheck.json) | H=600 的 18/18 逐位对照 |
| **要看两轮合起来的对照** | [`evidence/CF/CROSS_ROUND.md`](evidence/CF/CROSS_ROUND.md) | 245 行（唯一一份，未复制到 v4.4.0） |
| **要看姊妹轮** | [`../v4.4.0/SUMMARY_FOR_DECISION.md`](../v4.4.0/SUMMARY_FOR_DECISION.md) | 终点化奖励（P1 3/3，S-2x 未跑） |

## 2. 三十秒版本

- **方法**：fork 标签器（H=120，`safe` = H 帧内没死）+ DAgger R0 随机 / R1 R0 策略 / R2 R1 策略；
  逐候选 BCE、Adam 1e-3、batch 256、200 epoch、无早停、dev 从不读。
- **标签**：**5,166 个状态 / 92,988 条候选标签**；**18.66% 的状态 18 个标签全 0**（零判别力），
  **1.10% 全 1**，真正有排序信号的 80.24%；H=120 只认证段长的 1/15。
- **硬门**：标签器自检 **18/18**（H=600 逐位等于 `R24`）、D3 保真 **5/5**、音频 **66/66 muted**、24/24 步 `rc=0`。
- **P1(a) 失败**：greedy 只解出 **3/12 格 = 2/4 窗口**（w12 300/900、w17 600/900；w11 与 w18 各 0/900）
  ⇒ **`S-no-signal` 触发**，判「本预算下不成立」。
- **greedy 的 3,600 行只有 12 个不同结果**（每格 300 行逐位相同）：`ICC = 1`、design effect **300**、**有效 n = 12**，
  行池化区间比格级区间窄 **18.10 倍**。
- **stochastic**：同一组 ckpt 下 **484/3,600 = 13.4444%**（C-fair 1.1667%，11.52×，p = 4.671e-46），4/4 窗口都有成功。
- **既不能说泛化成立，也不能说不成立**：2/4 的 CP95 [6.7586%, 93.2414%]，4 窗口下最小可达单侧 p = 0.0625。

## 3. 证据组一览

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | `PREREGISTRATION_CF_001.md` | 冻结的 P1(a)(b)(c) / P2 / S-label / S-fork / S-no-signal / S-2x |
| 标签器门 | `labeller_selfcheck.json` | H=600、frame 8663 的 18 个候选逐位等于 `R24`（18/18，`all_pass=true`，4,554 child frame / 1.520 s） |
| 保真门 D3 | `fidelity_d3.json` | role=shadow / threads=1 / 前缀 2,165 点 0 不符 / `R24` 18/18 / `PARK frame=8663` |
| 标签 | `labels_round0.jsonl`、`labels_round1.jsonl`、`labels_round2.jsonl` | 5,166 行，每行 18 个 `safe` 与 `alive_frames` + 观测 + child 生命周期 |
| 标签统计 | `labels_stats.json`、`collect_outcomes.json` | 每轮 / 每种子 / 每窗口的状态数、safe 率、全 unsafe / 全 safe、行为动作直方图 |
| 训练 | `train/seed{0,1,2}_round{0,1,2}.json`、`train_index.json` | 9 次训练：200 epoch 曲线、最终 BCE、train acc、ckpt sha256 |
| 评测 | `eval_greedy.jsonl`、`eval_stochastic.jsonl`、`eval_*_summary.json` | 各 3,600 条（`invalid = false` 全部）；greedy 每格 300 行逐位相同 |
| 统计 | `analysis.json`、`ANALYSIS.md` | P1 三条款、P2、`R75` 实际水平与功效、伪重复（ICC/design effect/n_eff）、标签侧质量 |
| 跨轮 | `CROSS_ROUND.md` | 7 个臂并排、单位敏感性、功效曲线、p 的 13 个格子 |
| 合规 | `audio_audit.json`、RUN.md §8 | 66 个 cfg 全 muted / 0 audible；`pgrep` 收尾为 0；共享审计脚本未被调用 |
| 执行 | RUN.md §1、`.tmp_v450_cf/logs/seed{0,1,2}_exit_codes.txt`（gitignored） | 24/24 步 `rc=0`；种子级墙钟 34–43 min；引擎时间 ≈115 min |
| 清单 | `manifest.json` | 本目录每个文件的 sha256 与源文件 sha256 |

## 4. 复现命令

**只读核对（不启引擎，安全）：**

```powershell
$env:PYTHONPATH='D:\WorkShop\Touhou_RL'
python -c "import json;d=json.load(open('Document/Update/Alpha/v4.5.0/evidence/CF/analysis.json',encoding='utf-8'));print(d['verdicts']['P1'], '|', d['verdicts']['S-no-signal'])"
python -c "import json;d=json.load(open('Document/Update/Alpha/v4.5.0/evidence/CF/eval_greedy_summary.json',encoding='utf-8'));print(d['pooled'])"
python -c "import json;d=json.load(open('Document/Update/Alpha/v4.5.0/evidence/CF/labels_stats.json',encoding='utf-8'));print(d['H'], [d['rounds'][r]['states'] for r in ('0','1','2')])"
```

**重算全部统计（离线，不启引擎）**：`ANALYSIS.md` §9 记录的命令是 `python .tmp_joint_analysis\analyze_joint.py`
（脚本在 gitignored 的临时目录；若该目录已不存在，只能读 `analysis.json`，不能声称重算过。
除 `created_utc` 外逐字节确定性，哈希见 `.tmp_joint_analysis/outputs.sha256`）。

**重跑实验（会启引擎，必须先按 `AGENTS.md` §9.3 关声并核验 cfg）：**

```powershell
# 命令原文与全部参数见 RUN.md §1；这里只列形态
python tools/rl/v450_cf_label.py --mode selfcheck --out .tmp_v450_cf/labeller_selfcheck.json
python tools/rl/v450_cf_label.py --mode collect --round 0 --behavior random --seed 0 --horizon 120 --tag prod-s0-r0
python tools/rl/v450_cf_label.py --mode train   --round 0 --seed 0
python tools/rl/v450_cf_label.py --mode eval    --mode-kind greedy     --seed 0 --episodes 300 --tag prod-s0-eg
python tools/rl/v450_cf_label.py --mode eval    --mode-kind stochastic --seed 0 --episodes 300 --tag prod-s0-es
python tools/rl/v450_cf_label.py --mode audit
```

实测墙钟：seed0 18:43:04 → 19:17:16，seed1 → 19:26:09，seed2 → 19:21:21（各 34–43 min，三路并发）；
采集单状态成本 0.727–1.012 s（中位 0.989 / 1.097 / 1.080 s，R0/R1/R2）。

## 5. 范围与红线

- **未修改** `touhou_rl/**`、`tools/rl/v43*.py`、`Document/Update/Alpha/v4.3.1|v4.3.2|v4.3.3/**`、任何预注册。
- **本轮只新增** `tools/rl/v450_cf_label.py`（sha256 `b18ce904…`）+ `Document/Update/Alpha/v4.5.0/evidence/CF/**` + `.tmp_v450_cf/**`。
- **记录在案**：`tools/rl/v432_fork_arm.py` 在本轮进行中被 **v4.4.0（另一个代理）** 改动（+238 行，新增 `--learner terminal`），
  **不是本轮改的**；本轮 import 的函数都在统一 +29 行偏移上，且本轮从不传 `--learner`（默认 `frozen`）。
- **未触碰** `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、`/root/v400-data`、既有 checkpoint 与引擎二进制；
  引擎 sha256 `691bfd77…`（自检文件与 D3 都记录 `engine_sha256_match = true`）。
- **音频**：本轮私有目录 **66/66 muted、0 audible**；共享审计脚本（会写 `v4.3.1/evidence/R14/audio_cfg_audit.json`）**未运行**。
- **未** `git add` / `commit`；checkpoint 留在 `.tmp_v450_cf/ckpt/`，只登记 sha256，不进 `Document/`。
