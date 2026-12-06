# v4.3.3 REPAIR-001 — 独立统计分析（offline，从原始 JSONL 重算）

- schema: `v433-repair-analysis/1`
- created_utc: 2026-11-21T07:38:20Z（本文件唯一非确定性字段）
- 预注册: `Document/Update/Alpha/v4.3.3/PREREGISTRATION_REPAIR_001.md` sha256 `43b2009539a99b11e4fa129883f174be19bd05847b0ad29933d26abbd4a2776f`
- 生成: `python .tmp_v433_analysis\analyze_repair.py`（不启引擎；只读输入，全部 sha256 见 `analysis.json::inputs_sha256`）

## §0 一句话结论

**学习器修复确实移除了 v4.3.2 的恒定动作塌缩——但这不是靠 D1 证明的：D1 未触发（0/12 个格子单值），可同一判据回溯套到 v4.3.2 也只有 5/12（0.4167，同样低于 75% 门槛），真正的证据是 D2 指纹：v4.3.2 单候选精确率 100%/98.08%/99.08%，本轮最佳仅 10.67%（<< 95%，即不再等价于任何恒定动作），且每格 modal share 由 0.96–1.00 降到 ≤0.4567。但修复并没有让臂 A 变好：P1 只有 3/4 个 dev 窗口为正（不成立），P2 单侧置换检验 p = 0.0986（状态 valid，差值 +2.8147，区间跨 0），P3 池化均值 75.102222 远低于 172.25（不成立，比 v4.3.2 的 132.8008 还低）；唯一明显变化的是本判据下的 600 帧任务成功率：A 145/3600 = 4.0278% vs C-fair 14/1200 = 1.1667%（Fisher 单侧 A>C p = 1.14e-07），代价是死亡者死得更早（65.66 vs 69.60）。因此按预注册 §4.4「三条同时成立」，最终判定是 **不成功（否定）**，失败条款为 2_P1_4_of_4_windows_positive、3_P3_pooled_mean_gt_172.25。**

> 注意用词：以上是「4 个 dev 窗口、600 帧段、严格存活判据」下的任务成功率，**不是**「学会了躲弹幕」；均值与 C-fair 接近也**不等于**等同（见 §2.1 的差值与区间）。

## §1 诊断（先于任何均值判断）

### §1.1 D1 塌缩

- 判据：每个 `(policy_seed, dev 窗口)` 统计不同 `return_decisions` 取值数；**≥ 75% 的格子只有 1 个取值** ⇒ 触发 `S-collapse-again`。
- 结果：**0/12 个格子单值**，比例 0.0000 < 0.75 ⇒ **NOT triggered**。

| seed | window | n | distinct | mode | mode_share |
| --- | --- | --- | --- | --- | --- |
| 0 | 11 | 300 | 101 | 43 | 0.0533 |
| 0 | 12 | 300 | 79 | 29 | 0.2300 |
| 0 | 17 | 300 | 48 | 41 | 0.2700 |
| 0 | 18 | 300 | 98 | 42 | 0.0400 |
| 1 | 11 | 300 | 46 | 42 | 0.0900 |
| 1 | 12 | 300 | 69 | 30 | 0.1267 |
| 1 | 17 | 300 | 94 | 39 | 0.0567 |
| 1 | 18 | 300 | 45 | 29 | 0.1000 |
| 2 | 11 | 300 | 44 | 40 | 0.1767 |
| 2 | 12 | 300 | 53 | 31 | 0.4067 |
| 2 | 17 | 300 | 79 | 300 | 0.2833 |
| 2 | 18 | 300 | 36 | 30 | 0.4567 |

- **必须写明的效力问题（D1 在本轮几乎没有判别力）**：把同一条 D1 规则回溯套到 v4.3.2 的原始 dev JSONL 上，得到 **5/12**（比例 0.4167），**同样低于 75% 门槛** ⇒ 即使 v4.3.2 已经塌成恒定动作，D1 也不会触发。所以「D1 未触发」**本身不能**证明塌缩被修好。
- **真正有判别力的是 modal share 与 D2**：v4.3.2 的每格 modal share 为 0.96–1.00，`>= 0.95` 的格子 **12/12**；本轮为 0.0400–0.4567，`>= 0.95` 的格子 **0/12**。
- 说明：Evaluation samples from the categorical distribution (not argmax), so any non-degenerate policy produces many distinct returns. Because the same rule does not trigger on v4.3.2 either, D1 is treated here as a necessary-not-sufficient screen; D2 carries the substantive claim.

### §1.2 D2 指纹（是否等价于某个恒定动作）

- 判据：`(window, return_decisions, frames, first_death_offset)` 与 `constants.json` 的 18×8 逐格比对；单候选命中率 **≥ 95%** 才算「等价于该恒定动作」。
- 结果：三个种子的最匹配候选命中率分别为 seed0: cand 2 = 51/1200 = 4.2500%、seed1: cand 11 = 36/1200 = 3.0000%、seed2: cand 12 = 128/1200 = 10.6667%；跨种子最高 10.6667% < 95% ⇒ **不再等价于恒定动作**。

| seed | best cand | hits/n | rate | matches some cand | matches none |
| --- | --- | --- | --- | --- | --- |
| 0 | 2 | 51/1200 | 4.2500% | 122 | 1078 |
| 1 | 11 | 36/1200 | 3.0000% | 123 | 1077 |
| 2 | 12 | 128/1200 | 10.6667% | 171 | 1029 |

- v4.3.2 对照（同口径精确率）：seed0 = cand 4 精确 1.0000、seed1 = cand 12 精确 0.9808、seed2 = cand 3 精确 0.9908。本轮最佳只到 10.6667%，远低于 95%；且本轮 seed0/seed1 的最匹配候选都不是 cand 12（可部署恒定动作）。
- **判定：不再等价于恒定动作**（D2 阈值 95% 未接近）。这是「塌缩被移除」的主要证据。

### §1.3 D3 保真门五条

| 门 | 内容 | 结果 | 证据 |
| --- | --- | --- | --- |
| §2.1 | HELLO role=shadow | PASS | `"OK hello proto=1 harness=1 role=shadow frames=0"` |
| §2.2 | DEBUG threads=1 before and after PARK | PASS | `{"threads_before": "1", "threads_after": "1"}` |
| §2.3 | prefix 2,165 checkpoints, 0 mismatches | PASS | `{"checkpoints_compared": 2165, "mismatches": 0, "final_frame": 8663}` |
| §2.4 | R24 18/18 first_death_offset | PASS | `{"matched": 18, "candidates": 18}` |
| §2.5 | PARK frame=8663 | PASS | `{"frame": "8663", "expected": 8663}` |

- `all_pass` = True；assertions 存在 5/5；engine sha256 `691bfd77b7eca336…` match=True；deviations = []。
- **PASS**（任一失败才是 `S-fork` 整轮作废；此处不触发）。

### §1.4 D4 确定性复算

- 判据：cand 12 与 cand 15 × 8 窗口 = 16 格，必须与 v4.3.2 `constants.json` 逐位相同（`return_decisions` / `frames` / `first_death_offset`）。
- 结果：**16/16 全等**（16 相同 / 0 不同）；顺带全网格 144/144 也全等。
- 生产方记录 `diagnostics_d4.json`：primary 16/16，full True；与我的独立重算一致 = True。
- **PASS**（`S-drift` 不触发，环境/二进制未漂移）。

## §2 终点

### §2.1 P1（主终点，窗口级方向一致性）

- 判据：4 个 dev 窗口上 `A 的 3 种子合并均值 − C-fair 该窗口均值` **4/4 同号且为正**。

| window | A seed0 | A seed1 | A seed2 | A 3-seed | C-fair | diff | 符号 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 99.4833 | 47.4500 | 62.6900 | 69.8744 | 66.4667 | +3.4078 | + |
| 12 | 74.6133 | 51.5600 | 79.1800 | 68.4511 | 73.8633 | -5.4122 | - |
| 17 | 54.3867 | 66.4700 | 172.9433 | 97.9333 | 93.6800 | +4.2533 | + |
| 18 | 112.2867 | 39.8400 | 40.3233 | 64.1500 | 55.1400 | +9.0100 | + |

- 符号计数：**3/4 为正**；exact sign test 单侧助 p = 0.312500（双侧 0.625000）。
- **n=4 时最小可达单侧 p = 0.0625（2^-4）**，结构上不可能到 0.05；按预注册 §4.1 这**不是显著性检验**，只是方向一致性判据。
- **DOES NOT HOLD (3/4 positive)**。

池化差（描述性，含区间）：

- `mean(A)` = **75.102222**，`mean(C-fair)` = **72.287500**，差值 **+2.814722**。
- bootstrap 95% 区间（**只对 C-fair 的抽样有效**，A 侧视为固定）：[-0.135319, +5.633910]，B=20000，rng seed 0。
- 两侧都 bootstrap 的模型化区间（**乐观/不成立的前提**：把 A 的 300 条当成同一策略的 iid 抽样）：[-0.663069, +6.236174]。
- 读法：差值小、区间跨 0，但**不能说「完全等同」**——它们只是均值接近，见 §3.2–§3.3 的形状差异。

### §2.2 P2（条件判定，episode 级置换检验）

- 判据：池化 `mean(A) − mean(C-fair)` 的单侧置换检验（20,000 次，seed 0）；**只有 D1 未触发时才可作为证据**。
- D1 触发？`False` ⇒ P2 状态 **`valid`**（不记 `void`）。
- 观测差 **+2.814722**；计数 #1971/20000 ≥ 观测值 ⇒ **单侧 p = 0.098595**（双侧 p = 0.200040）。
- 蒙特卡洛误差：20,000 次抽样的 p 估计标准误 ≈ 0.002108；独立代码路径（`rng.choice` + 求和代数）得 p = 0.096245（在 MC 误差内一致 = True）；正态近似（仅校验用）z = 1.3004，p = 0.096738。
- α=0.05 下是否拒绝零假设：**False**。
- **p = 0.0985951, does not reject H0 at alpha=0.05 (descriptive only under the caveats)**
- 用白话说：P2 的 p = 0.0986 > 0.05，**不构成 A 优于 C-fair 的证据**；同时点估计是正的（+2.8147），所以也**不能**说两者完全等同。正确表述是「差异未超过噪声，区间覆盖 0」。
- 有效性限制（必须与 p 一起读）：
  - A's 3,600 episodes are not 3,600 independent draws: within a (seed, window) cell the same deterministic policy is sampled 300x from the same PARK state.
  - The permutation test as specified in §4.2 pools episodes and therefore treats them as exchangeable; that inflates the effective n. The p-value is reported exactly as preregistered and should be read with that caveat.
  - C-fair's 1,200 episodes are reused from v4.3.2 (prereg §1), not re-measured.

### §2.3 P3（对照基线判据 `S2`）

- 自己重算 cand 12 的 dev 各窗口：w11 = 258、w12 = 180、w17 = 221、w18 = 30 ⇒ dev 均值 **172.250000**（`constants.json` 声明 172.250000，一致 = True）。
- `mean(A)` = **75.102222** vs 阈值 **172.25** ⇒ 差 **-97.147778**。
- **DOES NOT HOLD => S2 still triggers (state arm not better than the deployable constant action under this budget)**

### §2.4 §4.4 成功定义（三条同时成立）

| # | 条款 | 是否成立 | 数字 |
| --- | --- | --- | --- |
| D1 未触发（有逐决策变化） | 1_D1_not_triggered | **成立** | D1 0/12 cells single-valued (threshold 75%) -> not triggered；注意同一规则套在 v4.3.2 上也只有 5/12，故本条通过不等于已修复 |
| P1 成立（4/4 窗口为正） | 2_P1_4_of_4_windows_positive | **不成立** | 3/4 dev windows positive |
| P3 成立（池化均值 > 172.25） | 3_P3_pooled_mean_gt_172.25 | **不成立** | pooled mean(A) = 75.102222 vs 172.25 (gap -97.147778) |

- **最终判定：NOT SUCCESS (negative): failing clause(s) = 2_P1_4_of_4_windows_positive, 3_P3_pooled_mean_gt_172.25**
- 停止条件状态：
  - `S-fork`：not triggered: D3 PASS (5/5 gates)
  - `S-drift`：not triggered: D4 16/16 primary and 144/144 full grid identical
  - `S-collapse-again`：not triggered under §3 D1, BUT this clause has almost no discriminating power: the same rule also does not trigger on v4.3.2 (5/12). The collapse evidence comes from D2 and modal share, not from D1.
  - `S2`：triggered: P3 does not hold, so the pixel arm is NOT started

## §3 存活率与形状

### §3.1 存活计数与检验

- A：**145/3600** = 4.0278%
- C-fair：**14/1200** = 1.1667%
- 比率 = 3.452；率差 = +2.8611%
- Fisher 精确（表 `[[145, 3455], [14, 1186]]`，顺序 A / C）：单侧 A>C p = **1.13558e-07**，单侧 A<C p = 1.000000，双侧 p = **1.94922e-07**。
- 独立校验：用超几何上尾直接求和得 1.13558e-07（与 `scipy.stats.fisher_exact` 一致），见 `.tmp_v433_analysis/crosscheck_survival.py`。

Clopper-Pearson 95% 区间：

| 组 | k/n | 率 | 双侧 95% CI | 单侧 95% 上界 |
| --- | --- | --- | --- | --- |
| A | 145/3600 | 4.0278% | [0.034092, 0.047223] | 0.046091 |
| C-fair | 14/1200 | 1.1667% | [0.006393, 0.019497] | 0.018179 |

A 的每个 `(seed, window)` 存活计数：

| seed | 11 | 12 | 17 | 18 |
| --- | --- | --- | --- | --- |
| 0 | 4/300 | 2/300 | 0/300 | 12/300 |
| 1 | 0/300 | 0/300 | 0/300 | 0/300 |
| 2 | 10/300 | 29/300 | 85/300 | 3/300 |

### §3.2 形状（min / Q1 / median / Q3 / max / 均值 / 标准差）

| 组 | n | min | Q1 | median | Q3 | max | mean | sd(pop) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A 池化 | 3600 | 28 | 36.00 | 43.00 | 83.00 | 300 | 75.1022 | 68.4791 |
| C-fair 池化 | 1200 | 28 | 39.00 | 53.00 | 83.00 | 300 | 72.2875 | 52.8171 |
| A 存活者 | 145 | 300 | 300.00 | 300.00 | 300.00 | 300 | 300.0000 | 0.0000 |
| A 死亡者 | 3455 | 28 | 36.00 | 43.00 | 75.00 | 299 | 65.6637 | 51.7146 |
| C-fair 存活者 | 14 | 300 | 300.00 | 300.00 | 300.00 | 300 | 300.0000 | 0.0000 |
| C-fair 死亡者 | 1186 | 28 | 39.00 | 53.00 | 82.00 | 298 | 69.5995 | 46.9389 |

### §3.3 「均值几乎相同但尾部不同」——用数字判断

- 均值差：+2.814722（约 3.89% 的相对差）。只凭这个差**不能**称两组「相同」，也**不能**称 A「更好」。
- 中位数：A 43.0 vs C-fair 53.0（A 比 C-fair **低** 10.0）；Q1：36.00 vs 39.00；Q3：83.00 vs 83.00。
- 离散度：A sd = 68.4791，C-fair sd = 52.8171（A 的 sd 高 29.7%）。
- 两端质量：A 落在 300 的比例 4.0278% vs C-fair 1.1667%。
- 两样本 KS（补充，**非预注册**）：D = 0.1931，p = 8.834e-30 ⇒ 分布本身显著不同，与「均值接近」并不矛盾。

混合分解（关键）：

| 组 | 存活率 | 存活者占总决策比例 | 存活者均值 | 死亡者均值 | 总决策数 |
| --- | --- | --- | --- | --- | --- |
| A | 4.0278% | 16.0892% | 300.00 | 65.6637 | 270368 |
| C-fair | 1.1667% | 4.8418% | 300.00 | 69.5995 | 86745 |

- The pooled mean is a two-component mixture (300-decision survivors + first-death episodes). A has ~3.5x C-fair's survivor rate and therefore earns a much larger top-tail mass, yet its mean is NOT higher, because its non-survivors die earlier than C-fair's non-survivors.

- **它意味着什么（只写这一步能支持的）**：A 在本判据（600 帧段、严格存活）下的任务成功率约是 C-fair 的 3.45 倍，但池化均值没有更高，因为存活者均值固定为 300（上限）而**A 的死亡者死得更早**（65.66 vs C-fair 69.60）。用分布语言说：A 更分散（sd 高 29.7%）、上尾更重（300 处质量 4.03% vs 1.17%），但中位数更低（43 vs 53）。**这不能写成「A 学会了躲弹幕」**，也不能写成「A 与 C-fair 等价」——两者都超出了数据。

## §4 与 v4.3.2 的并排（描述性，不做因果断言）

| 指标 | v4.3.2 (frozen) | v4.3.3 (repair) | C-fair |
| --- | --- | --- | --- |
| 臂 A 池化均值 | 132.800833 | 75.102222 | 72.287500 |
| 单值格子数（D1 口径，12 格） | 5/12 | 0/12 | — |
| modal share >= 0.95 的格子数 | 12/12 | 0/12 | — |
| 池化不同 return 取值数 | 25 | 229 | 178 |
| survived（率） | 0/3600 (0.0000%) | 145/3600 (4.0278%) | 14/1200 (1.1667%) |

每窗口均值：

| window | v4.3.2 A | v4.3.3 A | C-fair |
| --- | --- | --- | --- |
| 11 | 151.1422 | 69.8744 | 66.4667 |
| 12 | 158.6822 | 68.4511 | 73.8633 |
| 17 | 163.3444 | 97.9333 | 93.6800 |
| 18 | 58.0344 | 64.1500 | 55.1400 |

训练侧（末 300 条的 distinct 与均值）：

| seed | v4.3.3 distinct(last300) | v4.3.3 mean(last300) | v4.3.3 distinct(all 4000) | v4.3.2 distinct(last300) | v4.3.2 mean(last300) |
| --- | --- | --- | --- | --- | --- |
| 0 | 49 | 90.5367 | 241 | 5 | 120.6167 |
| 1 | 101 | 97.5067 | 270 | 6 | 185.7467 |
| 2 | 112 | 89.9200 | 268 | 5 | 135.2033 |

- v4.3.2 的 5/6/5 对照：v4.3.3 为 [49, 101, 112]。训练期存活 episode 总数：v4.3.3 = 420，v4.3.2 = 651。
- **口径警告**：两轮**学习器不同**（frozen vs repair = returns-to-go + 逐 episode 标准化 + 熵项 β=0.01 + 去掉 EMA baseline）。因此上表的差异**不能单独归因于「熵项」或「returns-to-go」**，只能作为**两套配置的经验对照**。

## §5 能声称 / 不能声称

**能声称：**

- The repair learner no longer behaves like a constant action on the 4 dev windows: the best single-candidate fingerprint hit rate is 10.67% (v4.3.2: 100%/98.08%/99.08%) and no cell has a modal share >= 0.95 (v4.3.2: 12/12). The preregistered D1 screen is NOT triggered (0/12) but it also does not trigger on v4.3.2 (5/12), so D2 and modal share carry this claim, not D1.
- The frozen fork path reproduces v4.3.2's 144 constant cells bitwise (16/16 primary, 144/144 full), so the round is not contaminated by environment drift.
- In this round, under this segment length and this criterion, arm A's 600-frame task success rate is 145/3600 vs C-fair's 14/1200 (Fisher one-sided A>C p = 1.14e-07).
- Arm A's pooled dev mean is 75.102222 vs C-fair's 72.287500 and vs the deployable constant's 172.250000.

**不能声称：**

- Cannot claim the arm learned to dodge bullets; the only supportable statement is the 600-frame task success rate on 4 dev windows.
- Cannot claim A is better than C-fair: the pooled difference is +2.814722 with a permutation p of 0.0986 and the direction is only 3/4 at window level.
- Cannot claim the round succeeded under §4.4: the failing clause(s) are 2_P1_4_of_4_windows_positive, 3_P3_pooled_mean_gt_172.25.
- Cannot claim the mean is 'identical' to C-fair: the difference and its interval are reported; near-equality of means coexists with a materially different distribution (survivor mass, KS test).
- Cannot attribute any v4.3.2 -> v4.3.3 difference to the entropy term or to returns-to-go individually: the learner changed as a bundle (single factor block, not a single term).
- Cannot treat C-fair as an independent re-test (reused from v4.3.2).
- Cannot claim pixel-arm conclusions (state arm only).

## §6 复现

```powershell
cd D:\WorkShop\Touhou_RL
python .tmp_v433_analysis\analyze_repair.py
```

确定性校验（跑两遍，除 `created_utc` 外逐字节比较）：

```powershell
python .tmp_v433_analysis\verify_determinism.py
```

结果落在 `.tmp_v433_analysis/determinism/verify_result.txt`。本轮已实测：两次独立进程运行得到的 `analysis.json` / `ANALYSIS.md` / `analysis.log`，在剔除 `created_utc` 行后 sha256 相同（`created_utc` 本身两次不同）。

- 环境：python 3.12.10，numpy 2.5.4，scipy 1.18.1
- 不启引擎；所有数字均来自 `.tmp_v433_repair/*.jsonl`、`diagnostics*.json`、`fidelity_v433.json`、`v4.3.2/evidence/FORK/{eval_cfair.jsonl,constants.json,eval_armA_seed*.jsonl,train_seed*.jsonl}`。

### §6.1 完整性（E）

- 条数：train 3×4000 = 12000；eval A 3×1200 = 3600；C-fair = 1200。
- invalid 合计：A 0、train 0、C-fair 0。
- 判定：`{"counts_match_prereg": true, "no_invalid": true, "episode_continuity": true, "frames_rules_hold": true, "window_assignment": true, "baseline_frame_8663": true, "v432_baseline_unmodified": true}`
- frames 规则：frames == first_death_offset + 1 and first_death_frame == 8664 + offset always; first_death_offset itself is 2*decisions (death on the last stepped frame) or 2*decisions+1. Both variants also occur in v4.3.2's constants.json (75x '2d', 69x '2d+1' over 144 cells), so the '+1' is not a v4.3.3 defect.
- **只读基线未被改动**：v4.3.2 `evidence/FORK/` 的 8 个输入与 v4.3.2 自己 `analysis.json` 记录的 sha256 比对 = **8/8**（`all_match = True`）。
- **与生产方清单一致**：`evidence/REPAIR/SHA256SUMS` 中与本轮输入同名的条目 **10/10** 与本脚本重算值相同；发布副本与 `.tmp_v433_repair/` 工作副本 **10/10** 逐字节相同。
  - 清单中缺少：`diagnostics_d4.json`（该文件未出现在发布清单里，但不影响本分析）。
  - 注意：该 `SHA256SUMS`（28 条）生成于本文件落盘之前，因此**未包含** `analysis.json` / `ANALYSIS.md`；据它执行 `sha256sum -c SHA256SUMS` 仍可通过。
- 预注册 sha256：`43b2009539a99b11e4fa129883f174be19bd05847b0ad29933d26abbd4a2776f`（7460 bytes，FROZEN（文件头声明）；本轮未修改该文件）。

### §6.2 输入 sha256

| 文件 | bytes | sha256 |
| --- | --- | --- |
| `.tmp_v433_repair/train_seed0.jsonl` | 3462132 | `66b9696e99d5b45863db1f62b2e5f65bedaf1e28c472cb3a0d2c6e11953302e1` |
| `.tmp_v433_repair/train_seed1.jsonl` | 3450304 | `614985b44d43459c29b016fdc722bed38c2d2ad6159d5a09ac0e11a543c2f2a4` |
| `.tmp_v433_repair/train_seed2.jsonl` | 3419407 | `d8967c5c4f9cf5a1f9b59718f285fb0157b3b2fd9b912a047177f930068157de` |
| `.tmp_v433_repair/eval_armA_seed0.jsonl` | 1036373 | `17f1bf857bec8c153c429cea3808746564785b2b12e62e67acb0d57b15df732a` |
| `.tmp_v433_repair/eval_armA_seed1.jsonl` | 1040113 | `74bda6ee7528df5a13a7eda5e51ae28108cd696e6efbc3a7784b73d4b5ecb4df` |
| `.tmp_v433_repair/eval_armA_seed2.jsonl` | 1006364 | `0e403dca6a7e558da52b27b90688fb515d6cd49ec26eacf0baa2edd0a64a110e` |
| `.tmp_v433_repair/diagnostics.json` | 70462 | `2e1bff74f434e4ce4584204823151c0493ceea6d1dd2cbac63192cfcbd3c6f97` |
| `.tmp_v433_repair/diagnostics_d4.json` | 60693 | `ffd70bb15b35b1a3b02ba1e947ddc30fdff64a8a1987616206a05bac9f05d19f` |
| `.tmp_v433_repair/fidelity_v433.json` | 26411 | `e9653dbaad18f23da1d187aad511b22bde04289971902f2d3df77a4d8daf7690` |
| `.tmp_v433_repair/d4_constants_train.jsonl` | 65709 | `f1ef3b42f623cd7e29355ac3059d176953ec12943a6e3ca27c132eaca7798c8e` |
| `.tmp_v433_repair/d4_constants_dev.jsonl` | 65770 | `f062c5766dc0a4e5b2895fd7d0d3b298def3f9269acb1d46c41f163247a7d2d6` |
| `Document/Update/Alpha/v4.3.2/evidence/FORK/eval_cfair.jsonl` | 1039718 | `1330fb1074622d435e048112e91d200163915c058e5f0a428698487cf84601fe` |
| `Document/Update/Alpha/v4.3.2/evidence/FORK/constants.json` | 60979 | `3313129d942ca199c6d5ba5abde76210230ab0f83c061d2a252346feac1a2890` |
| `Document/Update/Alpha/v4.3.2/evidence/FORK/eval_armA_seed0.jsonl` | 1041724 | `c43926e067bef48ccc3b077ea8bb3aba771e5f85e29fe014e2f09b0165fcc961` |
| `Document/Update/Alpha/v4.3.2/evidence/FORK/eval_armA_seed1.jsonl` | 1043259 | `2c90be5f556d108ac6b2ea1c6506b2e14307a03a456c01ac10814bc3f2992fa1` |
| `Document/Update/Alpha/v4.3.2/evidence/FORK/eval_armA_seed2.jsonl` | 1043866 | `9af59ea5a56484cffa723ed11614023ea26e4f895b5268508f47b1944044df20` |
| `Document/Update/Alpha/v4.3.2/evidence/FORK/train_seed0.jsonl` | 3326630 | `1b05c7e19a08648649eb898de3101b250c2482f38d6af70949378028ad466988` |
| `Document/Update/Alpha/v4.3.2/evidence/FORK/train_seed1.jsonl` | 3473638 | `8a2840bd8dd8bb08fa3c0ee957b808fec48c5f5832dd2981b8c0073d019d3f98` |
| `Document/Update/Alpha/v4.3.2/evidence/FORK/train_seed2.jsonl` | 3492669 | `f36ae3a68314f5ce925a2ae1a99239aad13952ba5147cd0cc4d1460b9992c7cb` |

### §6.3 与预注册不一致处

- **evidence location（已核对，不构成偏差）**：预注册说 §6 规定 evidence/REPAIR/{train_seed*,eval_armA_seed*}.jsonl 等；实际 生产方的 publish.py 已把这些文件复制到 Document/Update/Alpha/v4.3.3/evidence/REPAIR/ 并写了 SHA256SUMS；本分析读取 .tmp_v433_repair/ 的同名文件，两者已逐字节比对相同（见 E_integrity.producer_manifest_crosscheck）；影响：无；只是读取副本而非发布副本，字节相同且 sha256 与生产方清单一致。
- **D2 fingerprint width**：预注册说 §3 calls it a triple but lists four fields；实际 all four fields used (window, return_decisions, frames, first_death_offset), matching v4.3.2's distinct_fingerprint；影响：more strict than a 3-field match; no false equivalence。
- **frames rule**：预注册说 no explicit frames rule；实际 frames == first_death_offset + 1; offset is 2*decisions or 2*decisions+1 (same in v4.3.2 constants: 75x/69x)；影响：integrity check documents the real invariant instead of assuming 'always 2d+1'。
- **P2 significance**：预注册说 §4.2 conditional on D1；实际 D1 not triggered -> P2 is valid and reported; its one-sided p is 0.0986, i.e. above 0.05 (the Monte-Carlo standard error of that estimate is 0.0021), so it does not reject H0; the episode-level independence the pooled test assumes does not hold either；影响：P2 is reported as descriptive-with-caveats, not as proof that A > C-fair。
- **D1 判据的判别力（预注册本身的效力问题，最重要的一条）**：预注册说 §3 D1 用「≥75% 的格子只有 1 个 distinct return_decisions」来识别「未学到逐决策策略」，并作为 §4.4 第 1 条；实际 把同一条规则回溯套到 v4.3.2（已被证明塌成恒定动作）的原始 dev JSONL，得到 5/12（0.4167），同样低于 75% ⇒ D1 不会触发；影响：§4.4 第 1 条按字面判为「成立」，但它几乎不提供信息；「塌缩被移除」的证据必须来自 D2 指纹与 modal share。这一点不改变 §4.4 的最终判定（P1/P3 已足以否决），但会改变对「D1 通过」的解读方式。

### §6.4 学习器数学审计（核对 `--learner repair`）

- 常量：{"GAMMA": 0.99, "ENTROPY_BETA": 0.01, "GNORM_EPS": 1e-08, "GNORM_STD_UNBIASED": true, "LR": 0.003, "CLIP": 1.0, "BASELINE_DECAY": 0.95, "DECISION_FRAMES": 2, "DEFAULT_DECISIONS": 300, "N_CAND": 18, "HIDDEN": 64}
- `learn_repair` 体检查：{"uses_returns_to_go": true, "uses_normalise_returns": true, "policy_term": true, "entropy_term": true, "no_ema_baseline_read": true, "no_baseline_decay": true, "grad_clip_CLIP": true}
- 数值核对：6 个用例，`returns_to_go` 与闭式最大误差 4.263e-14，标准化最大误差 1.554e-15 ⇒ PASS。
- 未修改 `tools/`：审计读取的 runner sha256 `d68bfb103b1579d1a8efbefad20873fe9b8b8aa7721d27bef12e8a82e916bd40` 与生产方发布的快照 `Document/Update/Alpha/v4.3.3/evidence/REPAIR/v432_fork_arm.after.py` 相同 = **True**。
- **PASS: repair path == prereg §2 (returns-to-go gamma=0.99, per-episode standardisation with unbiased std + 1e-8, entropy beta=0.01, no EMA baseline, Adam lr=3e-3, clip 1.0)**

