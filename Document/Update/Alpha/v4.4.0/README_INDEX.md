# 索引 — v4.4.0 终点化奖励（接手从这里开始）

> v4.4.0 只做一件事：**把奖励终点化**（每决策 `r=0`、走满 300 决策才 `r_T=1`），其余全部冻结。
> 没有改引擎，没有改 v4.3.1 / v4.3.2 / v4.3.3 的任何文件；唯一的代码改动是给既有 runner 加一个
> `--learner terminal` 开关（默认仍 `frozen`），并用双 A/B 证明 `frozen` / `repair` 逐条未变。

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 111 行 |
| **要核某个数字** | [`evidence/TERM/ANALYSIS.md`](evidence/TERM/ANALYSIS.md) | 213 行（每个数字从 JSONL 重算） |
| **要复跑实验** | [`evidence/TERM/RUN.md`](evidence/TERM/RUN.md) | 574 行（命令 + 退出码 + 墙钟 + A/B） |
| **要知道判据怎么定的** | [`PREREGISTRATION_TERM_001.md`](PREREGISTRATION_TERM_001.md) | 90 行（冻结） |
| **要查原始计数** | [`evidence/TERM/diagnostics.json`](evidence/TERM/diagnostics.json) | 只计数、无检验、无判定 |
| **要看两轮合起来的对照** | [`../v4.5.0/evidence/CF/CROSS_ROUND.md`](../v4.5.0/evidence/CF/CROSS_ROUND.md) | 245 行（唯一一份，未复制进本目录） |
| **要看实现** | [`evidence/TERM/v432_fork_arm.diff`](evidence/TERM/v432_fork_arm.diff) + `tools/rl/v432_fork_arm.py` | +249 / −11 |
| **要看上一轮** | [`../v4.3.3/SUMMARY_FOR_DECISION.md`](../v4.3.3/SUMMARY_FOR_DECISION.md) · [`../v4.3.2/SUMMARY_FOR_DECISION.md`](../v4.3.2/SUMMARY_FOR_DECISION.md) | 111 / 138 行 |

## 2. 三十秒版本

- **单因子**：`r_t = 0`（所有决策都不给），走满 300 决策才 `r_T = 1`；returns-to-go / 逐 episode 标准化 / 熵 β=0.01 /
  Adam 3e-3 / clip 1.0 **全部复用 repair**，观测、模型、18 候选、窗口、样本量全冻结。
- **P1 三条全中**：4/4 窗口（15 / 56 / 71 / 19）、3/3 种子（53 / 77 / 31）、池化 **161/3,600 = 4.4722%** > C-fair **1.1667%**。
- **均值 89.3356**（C-fair 72.2875，+23.58%）——首次与成功率**同向**；率比 **3.8333×**，单侧 Fisher **p = 3.908e-09**。
- **退化计数有歧义**：episode 级 **11,089/12,000 = 92.408%**，批级（500/块）**1/24 = 4.17%**；
  采批级读法 ⇒ **S-degenerate 不触发**；真事实是**只有 7.59% 训练 episode 提供逐决策信用**。
  批级读数随块大小变（100 条/块 → **13.33%**，200 → **10.00%**，见摘要 §1.2）。
- **S-2x（1,200 帧）应做未做** ⇒ 结论上限 600 帧，不能以「已验证」结项。
- **门全绿**：D3 保真 5/5、D4 144/144 逐位相同、frozen/repair 双 A/B 各 **60/60** 逐条相同、离线数学 **82/82**、
  音频 **39/39 muted**、属于自己的引擎进程 **0**。

## 3. 证据组一览

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | `PREREGISTRATION_TERM_001.md` | 冻结的 P1 / P2 / S-*（含 S-2x） |
| 保真门 D3 | `fidelity_v440.json` + RUN.md §2 | role=shadow、threads=1、前缀 **2,165 点 / 0 不符**、R24 **18/18**、`PARK frame=8663` |
| 确定性 D4 | `d4_constants_train.jsonl`、`d4_constants_dev.jsonl`、`d4_constants_compare.json` | 用**改动后的** runner 在真实引擎上重跑 144 格，与 v4.3.2 `constants.json` 逐位对照（16/16 主表 + 144/144） |
| A/B 等价 | `ab.tsv`、`ab.sh`、`ab_compare.json`、`v432_fork_arm.before.py`、`v432_fork_arm.after.py`、`.diff` | frozen / repair 各 60 条训练 episode：整条相同 60/60、权重最大差 0.0000 |
| 训练 | `train_seed0.jsonl`、`train_seed1.jsonl`、`train_seed2.jsonl` | 3 策略种子 × 4,000 episode 的逐 episode 记录（`invalid = 0`） |
| 评测 | `eval_armA_seed0.jsonl`、`eval_armA_seed1.jsonl`、`eval_armA_seed2.jsonl` | 3 × 4 dev 窗口 × 300 = 3,600 条（`invalid = 0`） |
| 原始计数 | `diagnostics.json`、`diagnostics.py` | dev/train 成功数、形态、两种退化计数（含 24 块 × 500 的批级表）、参照臂 |
| 统计 | `analysis.json`、`ANALYSIS.md` | P1 / P2 / S-*、CP 区间、`R75` 实际水平与功效、灵敏度、ICC / design effect |
| 离线数学 | `test_terminal_math.py`、`terminal_math_selfcheck.json` | 82 项：闭式 `γ^{T−t}`、ddof=1 手算、EMA 递推、`(G−b)/(b(1−b)+1e-8)`、真实反传的损失/梯度 |
| 合规 | `final_status.txt`、`footprint.txt`、`audio_cfg_audit_self.json`、`audit_audio_self.py`、`mtime_check.sh` | 音频 39/39、引擎进程 mine=0、本轮实际写过的路径白名单 |
| 执行 | `commands.tsv`、`exec.sh`、`run_train_all.sh`、`run_eval_all.sh`、`status.sh`、`make_run_md.py`、`verify_run_md.py`、`final_report_data.py` | 11 条命令 + 4 条 A/B 的退出码与墙钟；RUN.md 由脚本生成、无手抄 |
| 发布 | `MANIFEST.json`、`publish.py` | 正式证据的 sha256 清单（源文件在 `.tmp_v440_term/`） |

## 4. 复现命令

**只读核对（不启引擎，安全）：**

```powershell
$env:PYTHONPATH='D:\WorkShop\Touhou_RL'
python -c "import json;d=json.load(open('Document/Update/Alpha/v4.4.0/evidence/TERM/analysis.json',encoding='utf-8'));print(d['verdicts']['P1'], '|', d['verdicts']['S-2x'])"
python -c "import json;d=json.load(open('Document/Update/Alpha/v4.4.0/evidence/TERM/diagnostics.json',encoding='utf-8'));print(d['dev']['pooled']['success_survived_flag'], d['dev']['pooled']['return']['mean'], d['training']['pooled']['degenerate_fraction'])"
```

**重算全部统计（离线，不启引擎）**：ANALYSIS.md §11 记录的命令是 `python .tmp_joint_analysis\analyze_joint.py`
（脚本在 gitignored 的临时目录里；该目录若已不存在，只能读 `analysis.json`，不能声称重算过。
除 `created_utc` 外逐字节确定性，已用两次独立进程对比）。

**重跑实验（会启引擎，必须先按 `AGENTS.md` §9.3 关声并核验 cfg）**：

```powershell
# 命令原文见 RUN.md §1（commands.tsv），这里只列形态
python tools/rl/v432_fork_arm.py --learner terminal --mode train --seeds 13,14,15,16 --policy-seed 0 `
  --episodes 4000 --decisions 300 --work-dir .tmp_v440_term/work --out .tmp_v440_term/train_seed0.jsonl `
  --ckpt .tmp_v440_term/term_seed0.pt --tag v440-train-seed0
```

实测墙钟（RUN.md §1.1）：训练 3 种子并行 **1,748.508 s**、dev 评测 3 种子并行 **330.180 s**、
D3 单次 3.726 s、D4 两批 sweep 35.150 s；`commands.tsv` 全部命令之和 5,921.786 s（含并行重复计）。
复跑 `frozen` / `repair` 的等价性：RUN.md §4 的 4 条 A/B 命令（两侧共用同一 `--tag`，唯一变量是那个文件）。

## 5. 范围与红线

- **未修改** `third_party/**`、`touhou_rl/**`、`Document/Update/Alpha/v4.3.1|v4.3.2|v4.3.3/**`、任何预注册。
- **唯一被修改的既有代码**：`tools/rl/v432_fork_arm.py`（`d68bfb10…` → `ae43ec9c…`，+249 / −11），改动全部围绕新开关
  `--learner terminal`，默认仍 `frozen`；`run_episode()` 一行未改。
- **未触碰** `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、`/root/v400-data`、既有 checkpoint、引擎二进制；
  引擎仍为 `691bfd77…`（RUN.md §14 的启动前校验值），`third_party/**` 零改动。
- **音频**：本轮私有目录 `th08.cfg` **39/39 muted、0 audible**；全局 `pgrep` 里出现的其它引擎进程属另一代理的
  v4.5.0 CF 采集，本轮**未触碰**。
- **未** `git add` / `commit`；`.tmp_v440_term/**` 与 `.pt` checkpoint 不进 `Document/`（checkpoint 只登记 sha256）。
