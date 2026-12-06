# v7.1.0 ADAPT-001 — 运行记录（RUN.md）

**预注册**：[`../../PREREGISTRATION_ADAPT_001.md`](../../PREREGISTRATION_ADAPT_001.md)（2026-11-22 冻结，本目录所有数据都在冻结之后产生）。
**执行者**：`tools/rl/v710_adapt.py`（新增，1,4xx 行）。`tools/rl/v432_fork_arm.py`、`tools/rl/v450_cf_label.py`、`tools/rl/v431_arm_a.py`、`touhou_rl/v420/contracts.py` **只 import，未改动**（§10 有 start/final 两次 sha256 证明）。
**运行窗口**：2026-11-22T01:23:56+08:00 → 01:34:58+08:00（三段实验本体 01:24:18 → 01:30:11，**5 min 53 s**；含预检与对照共 **11 min 2 s**）。
**引擎**：`/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern`，sha256 `691bfd77…68ef6`（start/final 相同）。

> ## 结论速览（只报计数，不做检验）
>
> | 块 | 成功（走满 300 决策） | 成功率 | 均值（决策） | 中位数 |
> | --- | --- | --- | --- | --- |
> | 零样本（100/格） | **133 / 1,200** | 11.08% | 105.08 | 54.0 |
> | 自适应（200/格，**带在线更新**） | 87 / 2,400 | 3.62% | — | — |
> | 自适应后（100/格） | **12 / 1,200** | 1.00% | 79.13 | 44.0 |
>
> 池化差：**−121 条 / −10.08 pp**（纯算术差，**不是检验**）。
> 弱窗口 w11/w18：零样本 16/600 = 2.67% → 自适应后 **0/600 = 0.00%**。
> 自适应曲线（每 50 条的存活均值）：106.91 → 72.23 → 80.44 → 76.44；同期的策略熵 2.06 → 1.10 nats（均匀分布为 ln 18 = 2.890）。
>
> **按预注册 §2.1 的阈值表，本轮的描述统计落在 `S-degrade`（自适应后 < 零样本 − 3 pp）**——这只陈述计数落在哪一档，**本轮没有跑任何显著性检验**（P1/P2/P3 的符号检验、精确置换、Fisher 全部留给分析环节）。
> 机制上最直接的伴随证据：自适应过程中策略熵整体下降（块均值 2.06 → 1.10 nats，单块均值最低 0.08，单条最低 0.044），即策略在 200 次在线更新后接近确定性；见 §6。
>
> **这不是零样本泛化的测量**（预注册 §1 明确要求分开写）：自适应后的 4 个窗口正是自适应用的窗口。

---

## 1. 协议（预注册 §1，逐项对照实现）

| 预注册项 | 实现位置（`tools/rl/v710_adapt.py`） | 实际值 |
| --- | --- | --- |
| 初始策略 = v4.5.0 `S` 的三个 ckpt | `FROZEN_ROUND2_SHA256` + `--ckpt` | `.tmp_v450_cf/ckpt/seed{0,1,2}/round2.pt`，sha256 全部命中 |
| 每 (种子,窗口)：100 → 200 → 100，顺序固定 | `episode_offsets()` / `--mode eval --stage`、`--mode adapt` | 索引 `[0,100)` → `[100,300)` → `[300,400)` |
| 自适应信号 = 存活时长（无标签） | `run_episode` 的 `rewards`（每走一步 +1，死亡那步 0）；`make_adapt_update` | 与 `--learner repair` 同构 |
| γ=0.99、逐 episode 标准化 | `v432.returns_to_go` / `v432.normalise_returns`（import） | γ=0.99，`(G−mean)/(std+1e-8)`，无偏 std |
| Adam 3e-3、熵 β=0.01 | `torch.optim.Adam(lr=3e-3)`、`β = v432.ENTROPY_BETA` | lr=0.003，β=0.01，grad clip 1.0 |
| 评测预算 300 决策 / 600 帧 | `--decisions 300 --decision-frames 2` | 2 帧/决策 ⇒ 600 帧 |
| 起点 frame 8663；窗口 11/12/17/18；3 种子 | `DEV_WINDOWS`、`start_parent`（PARK） | 每窗口每次调用都重走 2,165 checkpoint 前缀，0 mismatch |
| 采样：`softmax(z/1.0)`、每 (种子,窗口) 独立 RNG 流 | `v450.policy_action(..., "stochastic", gen)` | `torch.multinomial(softmax(z/1.0))`，T=1.0 |

**RNG 流规则**（`stream_seed`）：沿用 v4.5.0 的形状 `seed*1000 + 常数`，再把窗口与段折进去：

```
stream = window * 1_000_000 + seed * 1000 + 700 + stage_code
stage_code: zero=1, adapt=2, post=3        (v4.5.0 用 seed*1000+7)
例：s0/w11/zero = 11 000 701；s0/w11/adapt = 11 000 702；s0/w11/post = 11 000 703
```

因此 36 条流（3 种子 × 4 窗口 × 3 段）两两不同，且与 v4.5.0 的 `seed*1000+7`（≤2007）在数值上不可能相同（最小 11 000 701）。

## 2. 执行清单

| # | 步骤 | 命令（见 `scripts/exec.sh`） | exit | 墙钟 |
| --- | --- | --- | --- | --- |
| 0 | 更新算子等价性自检（无引擎） | `v710_adapt.py --mode selftest` | 0 | 3.689 s |
| 1 | D3 保真门 | `v432_fork_arm.py --mode fidelity --seeds 12` | 0 | 4.846 s |
| 2 | ckpt 断言（start） | `v710_adapt.py --mode assert-ckpt --phase start` | 0 | 0.392 s |
| 3 | 零样本（3 种子并行） | `v710_adapt.py --mode eval --stage zero --seed k` | 0, 0, 0 | 83.2 / 92.4 / 98.3 s |
| 4 | 自适应（3 种子并行） | `v710_adapt.py --mode adapt --seed k` | 0, 0, 0 | 167.0 / 170.5 / 170.6 s |
| 5 | 自适应后（3 种子并行） | `v710_adapt.py --mode eval --stage post --seed k` | 0, 0, 0 | 63.2 / 63.8 / 72.1 s |
| 6 | 音频审计（自己的目录） | `v450_cf_label.py --mode audit --work-dir .tmp_v710_adapt/work` | 0 | 0.508 s |
| 7 | 本轮引擎进程残留 | `v710_adapt.py --mode process-audit` | 0 | 0.100 s |
| 8 | 诊断（离线） | `v710_adapt.py --mode diagnostics` | 0 | 0.198 s |
| 9 | 对照 1：零样本重跑（不算入任何数） | `v710_adapt.py --mode eval --stage zero`（同参数） | 0, 0, 0 | 78.1 / 88.1 / 93.5 s |
| 10 | 对照 2：后段协议 + **冻结** ckpt | `v710_adapt.py --mode eval --stage post --ckpt round2.pt` | 0, 0, 0 | 78.5 / 91.0 / 92.7 s |
| 11 | 对照汇总 | `v710_adapt.py --mode control-report` | 0 | 0.195 s |
| 12 | ckpt 断言（final） | `v710_adapt.py --mode assert-ckpt --phase final` | 0 | 0.337 s |

逐条 argv 与时间戳：`commands.tsv`；每个进程的完整 stdout：`logs/*.out`。

## 3. D3 保真门（`fidelity_d3.json`）

五条全 PASS（`logs/d3-fidelity.out`）：

| # | 断言 | 结果 |
| --- | --- | --- |
| 1 | `HELLO` → `role=shadow` | PASS |
| 2 | `DEBUG` `threads=1`（PARK 前/后） | PASS |
| 3 | 走到 frame 8,663 命中 **2,165/2,165** 个记录哈希 | PASS（0 mismatch） |
| 4 | 18 个常量候选重放 R24 的 `first_death_offset` | PASS（**18/18**：195,124,58,306,286,201,315,310,176,256,118,60,361,286,269,520,391,304） |
| 5 | `PARK` → `frame=8663` | PASS |

`all_pass = true`，`deviations = []`。另外**每个窗口、每一段**在 `start_parent` 里又独立重走了 2,165 个哈希：15 次运行 × 4 窗口 + 保真门 1 次 = **61 次前缀走查**，日志里 61 次全部 `2165/2165 checkpoints, 0 mismatches`（`grep` 结果，无一条 mismatch）。

## 4. ckpt 断言（`ckpt_assertions.json`）

| seed | 期望 sha256 | 实测 | |
| --- | --- | --- | --- |
| 0 | `4abee069d087872e0a2d726cc975850d760e90a705ddcbee60ea91268e5e61dc` | 同 | ✅ |
| 1 | `a93746bb5d123165e77e0271edfc1efcdb21931e9e2d706e5a22d613c5476ca4` | 同 | ✅ |
| 2 | `c69960fcbbd888e9b252d3fa685c22a6730f8dd637dcfc9edab45491d218fa01` | 同 | ✅ |

`phases.start.all_pass = true`，`phases.final.all_pass = true`，`all_unchanged = true`
（引擎、3 个 round2.pt、4 个受保护源文件在 start 与 final 完全一致）。

## 5. 零样本块（`eval_zero_seed{0,1,2}.jsonl`）

每 (种子,窗口) 100 条，episode 索引 `[0,100)`，RNG 流 `window*1e6 + seed*1e3 + 701`。

| seed | w11 | w12 | w17 | w18 | 小计 | 均值 / 中位数 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 3/100 | 26/100 | 36/100 | 3/100 | 68/400 = 17.00% | 116.43 / 68.0 |
| 1 | 3/100 | 8/100 | 24/100 | 2/100 | 37/400 = 9.25% | 91.27 / 50.0 |
| 2 | 2/100 | 4/100 | 19/100 | 3/100 | 28/400 = 7.00% | 117.98 / 55.0 |
| **池化** | **8/300** | **38/300** | **79/300** | **8/300** | **133/1,200 = 11.08%** | **105.08 / 54.0** |

- 弱窗口 w11+w18：**16/600 = 2.67%**（均值 56.79，中位数 38.0）
- 强窗口 w12+w17：**117/600 = 19.50%**（均值 153.37，中位数 130.5）
- 结构上与 v7.0.0 的画像一致（w11/w18 极低、w12/w17 高），但**量级不能与 v4.5.0 的 484/3,600 = 13.4444% 对比**：本轮只有 100 条/格（v4.5.0 是 300 条/格）、RNG 流也不同。**本轮不构成对 13.4444% 的复现**。
- 逐格明细见 `diagnostics.json → per_cell`。

## 6. 自适应块（`adapt_seed{0,1,2}.jsonl`）

每 (种子,窗口) 200 条，episode 索引 `[100,300)`，RNG 流 `+702`，**每条 episode 结束后更新一次**（共 2,400 次更新）。
奖励：每决策 +1（dense），γ=0.99，逐 episode 标准化；Adam 3e-3；熵 β=0.01；无 EMA baseline。
更新算子与 `v432 --learner repair` **逐位等价**：`selftest_update.json` 用同一份权重 + 同一合成 episode（37 决策、36 存活）分别跑 `v432.make_arm(learner="repair")["learn"]` 与本文件的 `make_adapt_update`，**max_abs_diff = 0.0，全部参数 bitwise 相同**。

### 6.1 每 50 条的存活均值（池化 12 个格子）

| 块 | episode 索引 | 条数 | 存活均值（决策） | 成功率 | 策略熵（nats） |
| --- | --- | --- | --- | --- | --- |
| 0 | [100,150) | 600 | **106.91** | 8.33% | 2.06 |
| 1 | [150,200) | 600 | **72.23** | 2.83% | 1.67 |
| 2 | [200,250) | 600 | **80.44** | 2.33% | 1.30 |
| 3 | [250,300) | 600 | **76.44** | 1.00% | 1.10 |

自适应段整体：**87/2,400 = 3.62%** 走满 300 决策；弱窗口 13/1,200 = 1.08%，强窗口 74/1,200 = 6.17%。
自适应用的是**无标签信号**（只用了“走了多少决策”），没有用到任何 safe/death 标签。

### 6.2 逐格曲线（存活均值，括号内为该块平均策略熵）

| 格 | 块 0 | 块 1 | 块 2 | 块 3 |
| --- | --- | --- | --- | --- |
| s0_w11 | 62.34 (H 1.87) | 52.56 (H 1.02) | 80.48 (H 0.83) | 62.56 (H 0.76) |
| s0_w12 | 206.34 (H 2.12) | 88.88 (H 2.16) | 50.64 (H 1.48) | 42.10 (H 0.95) |
| s0_w17 | 88.90 (H 1.74) | 69.58 (H 1.13) | 79.54 (H 0.40) | 86.46 (H 1.13) |
| s0_w18 | 40.12 (H 2.07) | 46.54 (H 2.02) | 119.82 (H 1.86) | 179.38 (H 0.89) |
| s1_w11 | 108.46 (H 1.90) | 64.02 (H 1.70) | 114.42 (H 1.01) | 126.20 (H 0.88) |
| s1_w12 | 144.60 (H 2.04) | 96.76 (H 1.46) | 29.80 (H 0.40) | 29.28 (H 0.08) |
| s1_w17 | 160.08 (H 2.36) | 102.60 (H 2.17) | 110.14 (H 1.93) | 79.86 (H 1.87) |
| s1_w18 | 60.30 (H 2.26) | 33.78 (H 2.20) | 59.74 (H 2.19) | 45.28 (H 2.00) |
| s2_w11 | 66.58 (H 2.03) | 57.90 (H 1.81) | 92.36 (H 1.89) | 50.86 (H 1.60) |
| s2_w12 | 172.64 (H 1.84) | 129.56 (H 1.59) | 104.34 (H 1.42) | 101.02 (H 1.54) |
| s2_w17 | 114.42 (H 2.17) | 90.48 (H 1.15) | 93.92 (H 0.68) | 83.70 (H 0.55) |
| s2_w18 | 58.12 (H 2.35) | 34.16 (H 1.57) | 30.06 (H 1.50) | 30.64 (H 0.99) |

熵从 2.06 降到 1.10 是**策略在自我收紧**；最低的单块均值 0.08 nats（s1_w12 块 3），单条 episode 最低 0.0439 nats ≈ 确定策略（2,400 次更新里 entropy 的范围是 0.0439 – 2.7235，后者 ≈ ln 18 = 2.890 的近似均匀）。
这不是数值爆炸：12 个自适应 ckpt 的每个张量都 `isfinite`，没有 NaN/Inf；2,400 次更新里 loss / policy_loss / g_mean / g_std 全部有限。权重确实动了，但幅度有限——相对各自 `round2.pt` 的 **max|Δw| = 0.119 – 0.194**（12 格）。记录到的**裁剪前**梯度范数最大 1.849（clip = 1.0，即少数更新触发了裁剪），中位数量级远低于 1。
自适应后的 ckpt：`.tmp_v710_adapt/ckpt/seed{k}/w{window}.pt`（12 个），sha256 登记在 `ckpt_manifest.json`。

## 7. 自适应后块（`eval_post_seed{0,1,2}.jsonl`）

同协议：100/格、索引 `[300,400)`、RNG 流 `+703`、300 决策、`softmax(z/1.0)`；策略换成 `ckpt/seed{k}/w{window}.pt`。

| seed | w11 | w12 | w17 | w18 | 小计 | 均值 / 中位数 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0/100 | 0/100 | 0/100 | 0/100 | 0/400 = 0.00% | 90.40 / 46.0 |
| 1 | 0/100 | 0/100 | 12/100 | 0/100 | 12/400 = 3.00% | 75.17 / 41.0 |
| 2 | 0/100 | 0/100 | 0/100 | 0/100 | 0/400 = 0.00% | 79.13 / 44.0 |
| **池化** | **0/300** | **0/300** | **12/300** | **0/300** | **12/1,200 = 1.00%** | **79.13 / 44.0** |

**弱窗口单独一组（预注册 P3 关心的格子）**

| 组 | 零样本 | 自适应 | 自适应后 |
| --- | --- | --- | --- |
| w11+w18（6 格 × 100） | **16/600 = 2.67%**（均值 56.79，中位数 38.0） | 13/1,200 = 1.08%（均值 69.86，中位数 40.0） | **0/600 = 0.00%**（均值 85.76，**中位数 45.0**） |
| w12+w17（6 格 × 100） | 117/600 = 19.50%（均值 153.37） | 74/1,200 = 6.17%（均值 98.15） | 12/600 = 2.00%（均值 72.50） |

弱窗口的“均值反而变高、成功率却为 0”来自一个具体形态：s0_w18 的自适应后均值 203.27 / 中位数 224.0 决策、却 **0/100 成功**——即策略能活很久但走不完 300 决策；该格 `first_death_offset` 中位数 448 帧 = 224 决策。逐格可见 `diagnostics.json → per_cell`。

## 8. 零样本 vs 自适应后：原始计数并排（不做检验）

| seed | 窗口 | 零样本 | 零样本 n | 自适应后 | 自适应后 n | Δ 条数 | Δ pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | w11 | 3 | 100 | 0 | 100 | −3 | −3.00 |
| 0 | w12 | 26 | 100 | 0 | 100 | −26 | −26.00 |
| 0 | w17 | 36 | 100 | 0 | 100 | −36 | −36.00 |
| 0 | w18 | 3 | 100 | 0 | 100 | −3 | −3.00 |
| 1 | w11 | 3 | 100 | 0 | 100 | −3 | −3.00 |
| 1 | w12 | 8 | 100 | 0 | 100 | −8 | −8.00 |
| 1 | w17 | 24 | 100 | 12 | 100 | −12 | −12.00 |
| 1 | w18 | 2 | 100 | 0 | 100 | −2 | −2.00 |
| 2 | w11 | 2 | 100 | 0 | 100 | −2 | −2.00 |
| 2 | w12 | 4 | 100 | 0 | 100 | −4 | −4.00 |
| 2 | w17 | 19 | 100 | 0 | 100 | −19 | −19.00 |
| 2 | w18 | 3 | 100 | 0 | 100 | −3 | −3.00 |
| — | **池化** | **133** | **1,200** | **12** | **1,200** | **−121** | **−10.08** |

12 个 (种子,窗口) 里 **12 个方向为负、0 个为正**（符号计数，**不是符号检验**）。按预注册 §2.1 的阈值表：自适应后池化 1.00% < 零样本 11.08% − 3 pp ⇒ 描述统计落在 **`S-degrade`**。
**本轮不计算 p 值**：预注册 §2 的 P1（符号检验 + 精确置换）、P2（单侧 Fisher）、P3（Fisher）全部留给分析环节。

## 9. 对照（都不算入 §5–§8 的任何数）

这两个对照不在预注册 §1 的三段里，只为排除“协议/工具本身有问题”这一解释。

**对照 1 — 零样本重跑（确定性）**：用与 §5 **完全相同**的 argv 再跑一遍（同 ckpt、同流、同索引），逐 episode 比较 `survived / return_decisions / first_death_offset / decisions_executed / frames`：

| seed | 比较条数 | 完全一致 |
| --- | --- | --- |
| 0 | 400 | **400** |
| 1 | 400 | **400** |
| 2 | 400 | **400** |

⇒ 评测路径确定性成立（1,200/1,200）。文件：`repro_zero_seed{0,1,2}.jsonl`。

**对照 2 — 后段协议 + 冻结 ckpt**：用 §7 的协议（同样的流 `+703`、同样的索引 `[300,400)`）但加载**冻结的 `round2.pt`**：

| seed | 冻结 ckpt + 后段协议 | 自适应后（真） | 零样本 |
| --- | --- | --- | --- |
| 0 | **73/400 = 18.25%** | 0/400 = 0.00% | 68/400 = 17.00% |
| 1 | **47/400 = 11.75%** | 12/400 = 3.00% | 37/400 = 9.25% |
| 2 | **42/400 = 10.50%** | 0/400 = 0.00% | 28/400 = 7.00% |
| 池化 | **162/1,200 = 13.50%** | 12/1,200 = 1.00% | 133/1,200 = 11.08% |

⇒ 后段协议本身在冻结策略上给出与零样本同量级的水平（13.50% vs 11.08%），所以 §7 的下降**不是采样协议/shape 造成的**，而是 200 条在线自适应改变了权重造成的。
文件：`control_postfrozen_seed{0,1,2}.jsonl`，汇总 `control_checks.json`。

## 10. 完整性与不重叠保证

### 10.1 三段 episode 为什么不可能重叠（四重保证）

1. **索引区间互斥**：每格的 `episode` 字段来自 `[0,100)`（零样本）、`[100,300)`（自适应）、`[300,400)`（自适应后）三个半开区间，`episode_offsets()` 由自适应预算一次性算出，`diagnostics.json → per_cell[*].episode_index_ranges` 逐格复核（12/12 与上述区间一致）。
2. **RNG 流互斥**：`stream = window*1_000_000 + seed*1000 + 700 + stage_code`，`zero=701 / adapt=702 / post=703`；每格三条流不同，且与 v4.5.0 的 `seed*1000+7` 数值上不可能相同。
3. **进程隔离**：三段是三次独立进程；自适应后段通过 `--ckpt-dir` 读取自适应段写出的 ckpt，没有任何进程内状态可以跨段携带（`diagnostics.json → per_cell[*].ckpt_chain` 逐格为 `adapt_in == zero_ckpt`、`post_ckpt == adapt_out`，`integrity.ckpt_chain_all_ok = true`）。
4. **每 episode 都是新 SPAWN**：episode 之间没有环境状态累积（PARK 模板只读），一条 episode 的结束不影响下一条。

`diagnostics.json → integrity.episode_indices_all_disjoint = true`：12 格里零/自适应/后三组索引集合两两无交集。

### 10.2 文件与 sha256（全部见 `manifest.json`：**62 个文件**，`manifest.json` 自身不计入；总字节数见 `manifest.json.total_bytes`）

| 文件 | 字节 | sha256 |
| --- | --- | --- |
| `eval_zero_seed0.jsonl` | 327,457 | `26e09f1f72de590b1f2b5a68b078bfb53a2b94691f8685f05c0c9ea781f6d868` |
| `eval_zero_seed1.jsonl` | 327,610 | `9d95aaccdeb6ad40256b86553bdce7aa12b1c5b847392422f9773da27d3e3957` |
| `eval_zero_seed2.jsonl` | 327,852 | `00fe67fb28e8deda37a6b55a70cf7f273b514a23124c3dc87a3816e2a307d04a` |
| `adapt_seed0.jsonl` | 919,798 | `69dea9e77648a114db5bee6938603ec22097f7c10d5158b3c6d92dc20bc46f5f` |
| `adapt_seed1.jsonl` | 920,129 | `a1535b733d88f2ee28c50acb3420bb295ed65027385b776e8a995a38495a8a65` |
| `adapt_seed2.jsonl` | 919,519 | `f46bc01bb92f0dcddc4d84b5d3fd8884859484cf3a48733dbc49369f15ee25ec` |
| `eval_post_seed0.jsonl` | 329,242 | `94064532dafb6a4f8aa68308034047e3997a0b7ad00c91ffd62e0fca3022c3fd` |
| `eval_post_seed1.jsonl` | 329,113 | `a4e31773a04f0dcdedb6eb9face769b47b25eabcf77172a9b13605b8d5a92922` |
| `eval_post_seed2.jsonl` | 329,178 | `ba99223cf98d84851acf6cf17796d081920a0ec05a359144bd7b1c58e09d2eb0` |
| `repro_zero_seed0.jsonl` | 327,429 | `47235edcfcb2e1400f672a969cf1f70c9b2319a9004e964b00ead8e793ee5aa1` |
| `repro_zero_seed1.jsonl` | 327,574 | `b3d79c81ca7a1abc224b3278b5e91ecc3a765b0cc630bc0a7691502439d509dc` |
| `repro_zero_seed2.jsonl` | 327,835 | `8f87c3c83040b2a86a55ff568ad76f7a001be72e84bb4ae2a2a4ddfab0d27d7f` |
| `control_postfrozen_seed0.jsonl` | 328,769 | `a8d0ae423fed8bd521915bba32f08c9af4e5edc8cba5d5a6c4cef77f7790741a` |
| `control_postfrozen_seed1.jsonl` | 328,892 | `9ea0e545d58c1b70488b008c5dbb9e933c7f64e1812b57d882619de127f85ac3` |
| `control_postfrozen_seed2.jsonl` | 329,081 | `ad20fb64b2dcdf35b2db5e6a29005125516ed8b6fe9fc34df1c703643825e151` |
| `diagnostics.json` | 126,789 | `ad28d2763236468991adcf0ecd4b6b701f6f58d538996d428b9eb17df38bc0ee` |
| `control_checks.json` | 6,045 | `6c0901bded179535858eb72b6731312f7f03894125d98d459edcebab248e0846` |
| `ckpt_assertions.json` | 5,687 | `3e2c4affb09d488769c7d568d87581cada9a37ea983a47ffd93d6741c348309d` |
| `ckpt_manifest.json` | 1,745 | `8ce75ba309184dd0240e0cf8d3a0637cc0d97378a4956b14712800c81e230e3a` |
| `fidelity_d3.json` | 26,509 | `bd69bc128b176e042b67a7dc9b7fd2abbbfac4dc85c7c6c27e14068f0234776a` |
| `selftest_update.json` | 1,447 | `2eea4008531ca682986bb6691119be2600a45cd1a6bb17761afdc67f38029392` |
| `audio_audit.json` | 6,663 | `29f14b3a5ce76c68771609510e918826a09225d3d046f7649463c51fc9819709` |
| `process_residue.json` | 501 | `ec1263dfec87ddc642b6f46b3c87abc1f725cf960753d024bc302d4a1db2f36c` |
| `commands.tsv` | 11,192 | `800a80ea6a08d3281d503ec1feef05cf2b84914ca6d11e9e1dfb64dcc50905cb` |

`*.summary.json`（9 个）与 `logs/*.out`、`scripts/*` 的 sha256 见 `manifest.json`。
**发布校验**：33 个核心文件逐个与 `.tmp_v710_adapt/` 的源文件做字节比对，**33/33 一致**（`all_match = true`，脚本 `scripts/verify_publish.py` 的记录随本轮留在 `.tmp_v710_adapt/publish_verification.json`）。

**自适应 ckpt（留在 `.tmp_v710_adapt/ckpt/`，12 个，共 412,284 字节；`ckpt_manifest.json` 有全部 sha256）**

| seed | w11 | w12 | w17 | w18 |
| --- | --- | --- | --- | --- |
| 0 | `301449b9…` | `001a174d…` | `d6171110…` | `68913b30…` |
| 1 | `3cb624a9…` | `adbc5fff…` | `ce5dbaeb…` | `4e2ecdd4…` |
| 2 | `4a8fead0…` | `1e77810c…` | `e05dc285…` | `d56df8aa…` |

### 10.3 音频（AGENTS.md §9.3）

- 运行环境：`SDL_AUDIODRIVER=dummy`、`DISPLAY`/`WAYLAND_DISPLAY` 未设置（每份 summary 的 `launch_env` 都记了 `null`）。
- 每个私有 data 目录启动引擎前都由 `v432_fork_arm.build_private_data_dir` 用 `tools/rl/v400_make_cfg.py --out` 重新生成 `th08.cfg` 并 `--inspect`，四字段必须全 0，否则**拒绝启动**；**61 次启动全部通过**（61 个私有 data 目录 = 61 个 cfg = 61 次引擎会话 = 61 次前缀走查，四个数字互相吻合）。
- 跑完审计**自己的目录**（`audio_audit.json`）：`cfg_files = 61`、`decoded = 61`、**`muted = 61`、`audible = 0`**（`all_muted = true`，by_root 覆盖 `v710-{zero,adapt,post,repro,control}-s*` 与 `v710-fidelity`）；未触碰任何既有 audit JSON（`shared_audit_untouched` 字段记录）。

### 10.4 引擎进程残留（`process_residue.json`）

`pgrep -af th08-modern` 后按本轮 `--data-dir`（`/mnt/d/.../.tmp_v710_adapt/work/data/`）过滤：**`matching = 0`**，`all_pass = true`。没有使用 `pkill -f`。

### 10.5 受保护文件未改动

`ckpt_assertions.json → phases.{start,final}.protected` 与 `unchanged_between_phases`：

| 文件 | sha256（start = final） |
| --- | --- |
| `tools/rl/v432_fork_arm.py` | `33235506077308549f7657e359381d8c38b1bf45ba4ede0d802448f2dbf0cede` |
| `tools/rl/v450_cf_label.py` | `b7ab0ebeee38df4fcbb5bbbdf5e453edc8e5547abb702473b0c09cb4e90d9947` |
| `tools/rl/v431_arm_a.py` | `96923930fed5d1df6ea398e858aa9fb123ed39a455c3ad7e2706230432445503` |
| `touhou_rl/v420/contracts.py` | `1357c69c32a74fda20553a3e6b290ca2102b7cc5c52e47e9fdc6eb9e08c946c1` |

（前两个与 v7.0.0 final 断言的 sha256 相同，即 v7.0.0 之后没再动过。）没有 `git add`/`commit`；没有删除/移动/覆盖既有资产。

## 11. 偏差清单

1. **本轮新增 runner 在轮内被改过两次**（`phases.start.runner.sha256 = 406f816f…`，`phases.final.runner.sha256 = 280943e0…`）。
   两次哈希之间的改动**只在离线/对照/簿记侧**：新增 `--mode control-report`、给 `diagnostics` 的曲线加 `entropy_mean` 列、注册这两个入口、`manifest` 不把自己的哈希写进自己。
   `mode_eval`、`mode_adapt`、`make_adapt_update`、`episode_offsets`、`stream_seed` **一行未动**；**对照 1 就是用改后的 runner 重跑零样本段并逐条复现了改前的 1,200/1,200 条记录（400/400 × 3 种子，逐字段）**，这就是“改动没有触碰评测路径”的直接证据。受保护文件（v432/v450/v431/contracts）的 sha256 在 start/final 相同。
2. **发布步骤一度覆盖了零样本文件**：第一版 `scripts/exec.sh publish` 把 `repro/eval_zero_seed*.jsonl` 以同名拷进证据目录，覆盖了 `eval_zero_seed*.jsonl`。发现后把对照改名为 `repro_zero_seed*.jsonl` / `control_postfrozen_seed*.jsonl` 并重新发布，且新增逐文件字节比对（33/33 一致）与 `manifest.json` 交叉校验。**当前发布的 `eval_zero_seed*.jsonl` 与 `.tmp_v710_adapt/zero/` 的源文件字节相同**（sha256 见表）；`diagnostics.json` 的 pooled 133/1,200 与这些文件一致。
3. **两个对照不属于预注册 §1 的三段**，任何池化数字都没有把它们计入（`control_checks.json → note` 已写明）。
4. **`--mode adapt` 用 `mode="train"` 调用 `v432.run_episode`**：该参数唯一作用是让它读 `HAZARDS`（`needs_observation`），记录里同时保留 `mode="train"` 与 `stage="adapt"` 两个字段，便于核对；除此之外没有分支读它。
5. **自适应预算未减半**：预注册 §1 是 200 条/格，本轮就是 200 条/格（总时长 11 min，远低于 2 h 上限），所以“自适应预算减半”的替代判据**不适用**。
6. 没有统计推断：`diagnostics.json` 里没有 p 值、没有检验统计量；§8 的 Δpp 是纯算术差。

## 12. 不能声称什么（预注册 §5，逐条遵守）

- 不能把 §7 的 1.00% 当成“零样本泛化”：自适应后的 4 个窗口就是自适应的训练窗口。
- 不能声称像素臂结论（本轮只有 state 臂；PARK 在 GL 路径下会拒绝）。
- 不能把 12 个 (种子,窗口) 的确定性结果当独立样本（对照 1 已证明评测是确定性的：同参数重跑 1,200/1,200 完全相同）。
- 不能把本轮 300 决策预算的结果外推到 600/900 决策。
- 不能把本轮零样本的 133/1,200 说成 v4.5.0 的 484/3,600 的复现（100 条/格 vs 300 条/格，流也不同）。
- **本轮不判定 P1/P2/P3 是否成立**：没有做符号检验、精确置换或 Fisher；只给出计数与算术差，以及计数落在预注册 §2.1 哪一档（`S-degrade`）。

## 13. 复现

```bash
cd /mnt/d/WorkShop/Touhou_RL
export PYTHONPATH=$PWD SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
bash Document/Update/Alpha/v7.1.0/evidence/ADAPT/scripts/exec.sh preflight
bash Document/Update/Alpha/v7.1.0/evidence/ADAPT/scripts/exec.sh fidelity
bash Document/Update/Alpha/v7.1.0/evidence/ADAPT/scripts/exec.sh zero
bash Document/Update/Alpha/v7.1.0/evidence/ADAPT/scripts/exec.sh adapt
bash Document/Update/Alpha/v7.1.0/evidence/ADAPT/scripts/exec.sh post
bash Document/Update/Alpha/v7.1.0/evidence/ADAPT/scripts/exec.sh audit
bash Document/Update/Alpha/v7.1.0/evidence/ADAPT/scripts/exec.sh diagnostics
bash Document/Update/Alpha/v7.1.0/evidence/ADAPT/scripts/exec.sh final
# 对照（可选，不计入任何数）
bash Document/Update/Alpha/v7.1.0/evidence/ADAPT/scripts/exec.sh repro
bash Document/Update/Alpha/v7.1.0/evidence/ADAPT/scripts/exec.sh control
bash Document/Update/Alpha/v7.1.0/evidence/ADAPT/scripts/exec.sh control-report
bash Document/Update/Alpha/v7.1.0/evidence/ADAPT/scripts/exec.sh publish
```

工作目录 `.tmp_v710_adapt/`（数据目录、日志、12 个自适应 ckpt）按 AGENTS.md §8.1 留在本机、不入 Git。
