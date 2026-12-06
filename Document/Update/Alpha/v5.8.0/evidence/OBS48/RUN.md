# v5.8.0 OBS48-001 运行记录（RUN）

- **预注册**：[`PREREGISTRATION_OBS48_001.md`](../../PREREGISTRATION_OBS48_001.md)（FROZEN，2026-11-21）
- **执行器**：`tools/rl/v580_obs48.py`（新文件；**未改** `v431_arm_a.py` / `v450_cf_label.py` / `v432_fork_arm.py`）
- **执行窗口**（Asia/Shanghai）：2026-11-22 00:02:15 → 00:23:00，**总墙钟 20 min 45 s**（预注册 §3 估算 1.2–1.5 h；远低于 2.5 h，因此**没有**把每格 300 降到 200，P1 的 n 仍为 3,600）
- **引擎**：`/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern`，sha256 `691bfd77…68ef6`（`check_engine` 校验通过）
- **复用件 sha256（全部匹配，任一不符即拒跑）**：
  - `tools/rl/v450_cf_label.py` `978c7cca…4eb9420`
  - `tools/rl/v432_fork_arm.py` `c018758b…b1fb10d`
  - `tools/rl/v431_arm_a.py` `96923930…42445503`
  - `tools/rl/v431_dense_driver.py` `1079d93a…fb4f25`
- **音频（AGENTS.md §9.3）**：`SDL_AUDIODRIVER=dummy`、`DISPLAY`/`WAYLAND_DISPLAY` 已 unset；本轮 43 个私有 `th08.cfg` 全部四字段为 0（muted 43 / audible 0）；结束前按 `--data-dir` 过滤的**本轮引擎进程数 = 0**。

---

## 1. 步骤、退出码与墙钟

`commands.tsv`（本目录）是机器可读的原件。

| # | 步骤 | 命令要点 | exit | 墙钟 |
| --- | --- | --- | --- | --- |
| 1 | preflight | `v580 --mode preflight` | 0 | 1.5 s |
| 2 | **D3 保真门** | `v432 --mode fidelity --seeds 12` | 0 | 5.1 s |
| 3 | **标签器自检 + K=12 等价自证** | `v580 --mode selfcheck`（H=600；`--equiv-rows 240`） | 0 | 14.3 s |
| 4 | 采集冒烟 | `v580 --mode collect --windows 13 --limit-states 2` | 0 | 5.6 s |
| 5 | **采集**（4 窗并行，各 1 进程） | `v580 --mode collect --windows {13,14,15,16} --states-per-window 600` | 0 / 0 / 0 / 0 | 478.9 / 484.2 / 492.2 / 499.1 s |
| 6 | 池化 | `v580 --mode merge` | 0 | 1.7 s |
| 7 | **训练** K=12 × 3 种子 | `v580 --mode train --k 12 --seed {0,1,2}` | 0 / 0 / 0 | 4.2 / 3.7 / 3.6 s |
| 8 | **训练** K=48 × 3 种子 | `v580 --mode train --k 48 --seed {0,1,2}` | 0 / 0 / 0 | 3.8 / 3.8 / 3.8 s |
| 9 | 训练汇总 | `v580 --mode train-summary` | 0 | 0.4 s |
| 10 | **评测** K=12 stochastic（3 种子） | `--k 12 --mode-kind stochastic --episodes 300 --decisions 300` | 0 / 0 / 0 | 458.9 / 465.6 / 470.7 s |
| 11 | **评测** K=48 stochastic（3 种子） | `--k 48 --mode-kind stochastic` | 0 / 0 / 0 | 460.1 / 454.9 / 465.2 s |
| 12 | **评测** K=48 greedy（3 种子） | `--k 48 --mode-kind greedy` | 0 / 0 / 0 | 358.0 / 658.3 / 508.8 s |
| 13 | 池化评测 | `v580 --mode eval-merge` | 0 | 0.9 s |
| 14 | 诊断（离线） | `v580 --mode diagnostics` | 0 | 0.3 s |
| 15 | 音频/进程审计 | `v580 --mode audit` | 0 | 0.7 s |

**全部 28 个 runner 调用 exit code 均为 0**（publish 之后为 29 个，见 `commands.tsv`）。

---

## 2. 门

### 2.1 D3 保真门（`fidelity_d3.json`）

`v432_fork_arm.py --mode fidelity --seeds 12`，**5 条断言全 PASS**：

| 断言 | 结果 |
| --- | --- |
| 1 HELLO `role=shadow` | PASS |
| 2 DEBUG `threads=1`（PARK 前后） | PASS |
| 3 prefix **2,165/2,165** 个记录哈希，0 不匹配，final frame 8663 | PASS |
| 4 R24 的 18 个常量（`first_death_offset`） | PASS |
| 5 PARK 停在 frame 8663 | PASS |

### 2.2 标签器自检（H = 600，`labeller_selfcheck.json`）

18/18 与 R24 逐位相同：

```
195 124 58 306 286 201 315 310 176 256 118 60 361 286 269 520 391 304
```

### 2.3 K = 12 特征等价自证（≥ 200 行，`labeller_selfcheck.json` + `selfcheck_equiv_rows.jsonl`）

在 **240 个活状态**（window 12，frame 8663 起，`random.Random(0)` 行为）上，同时用
`v431_arm_a.build_features`（冻结参考）与 `v580.build_features_k(k=12)` 计算：

| 检查 | 结果 |
| --- | --- |
| `np.array_equal` 逐元素相等 | **240 / 240** |
| `features_sha256` 相等 | **240 / 240** |
| K=12 维度 = `v431.feature_dim()` = 106 | 240 / 240 |
| 经**落盘往返**（`obs` JSON → `rebuild_hazards` → 重算）后 K=12 位相等 | **240 / 240** |
| 经落盘往返后 K=48 复现（322 维） | **240 / 240** |

`equiv_rows.jsonl` sha256 `02c61819…9a7f273`。

**第二条更强证据（在 2,400 行上）**：采集时每行都同时记录
`features_sha256_k12_ref`（**用 `v431.build_features` 现算**）与
`features_sha256_k12`（`build_features_k(12)`）。采集器在**每行**校验二者相等，否则拒标
（详见 §3）；训练时再从落盘 `obs` 重算并与两者比对 —— 2,400/2,400 全部复现
（`train_k12.json` 的 `features.reference_sha256_reproduced = 2400`）。

---

## 3. 采集（`labels_obs.jsonl`，`labels_stats.json`，`merge.json`）

- 协议：4 个训练窗口（13/14/15/16）× 600 状态 = **2,400 状态**，锚点 frame 8663，18 候选，**H = 120**；
  行为 = **均匀随机** `random.Random(seed=0)`（每决策 1 次 `randrange(18)`）；决策死亡即重启新 episode
  （warm RESET + 2,165 哈希前缀走查）；每窗口 5 个 episode 填满 600 状态。
- 标签：`safe = (alive_frames == 120)`，与 `alive_frames` 的一致性**逐候选**校验。
- 标签成本：mean **0.786 s**/状态（median 0.888，0.058–1.198）；采集墙钟 478–499 s/窗（4 窗并行）。

| 窗口 | 状态数 | episodes | 墙钟 (s) | safe 率 |
| --- | --- | --- | --- | --- |
| 13 | 600 | 5 | 491.6 | 0.5451 |
| 14 | 600 | 5 | 478.2 | 0.4825 |
| 15 | 600 | 5 | 483.6 | 0.5040 |
| 16 | 600 | 5 | 498.6 | 0.5983 |
| **合计** | **2,400** | 20 | — | **0.5325** |

- 候选级 safe：23,003 / 43,200 = **0.5325**；全安全状态 23（1.0%）；全不安全状态 464（19.3%）。
- `alive_frames`：mean 91.73，median 120，min 0，max 120。
- **原始子弹保存（预注册 §1 的关键要求）**：

| 项 | 值 |
| --- | --- |
| 每状态保存上限 | 64（按到玩家距离升序） |
| 实际保存数 | **64 个：2,390 状态；63 个：10 状态**（min 63，max 64，median 64） |
| 引擎帧内 *live* 子弹数 | mean 166.1，median 171，**min 63**，max 231 |
| 引擎 `HAZARDS nb`（冻结的 globals 项） | mean 173.9，median 180，min 86，max 239 |
| 可用子弹 ≥ 48 的状态 | **2,400 / 2,400** |
| `rows_received < bullet_count`（引擎截断行）的状态 | **0**（每帧行数 ≥ 计数，未发生行截断） |

  > 即：**每个状态都真的有 ≥ 48 个 live 子弹**，K=48 的 48 个槽位是靠数据而不是补零填出来的。

---

## 4. 训练（`train_k12.json` / `train_k48.json`）

同数据（2,400 状态 × 18 候选）、同超参：BCE、Adam 1e-3、batch 256、**200 epoch**、无早停、
每 epoch 一次 `numpy default_rng(seed)` 置换；**唯一差别是 K（12 vs 48）→ 特征维度 106 vs 322**。

| K | 种子 | loss (epoch 1 → 200) | 训练集 BCE | 训练集 acc |
| --- | --- | --- | --- | --- |
| 12 | 0 | 0.6809 → 0.4118 | 0.4118 | 0.806 |
| 12 | 1 | 0.6896 → 0.4143 | 0.4137 | 0.806 |
| 12 | 2 | 0.6823 → 0.4176 | 0.4168 | 0.803 |
| 48 | 0 | 0.6709 → 0.2963 | 0.2968 | 0.863 |
| 48 | 1 | 0.6683 → 0.2959 | 0.2947 | 0.865 |
| 48 | 2 | 0.6720 → 0.2978 | 0.2971 | 0.864 |

`features_sha256` 复现：K=12 2,400/2,400（含 v431 参考哈希），K=48 2,400/2,400。

---

## 5. 评测（3 × 4 窗 × 300 episode，**300 决策上限**，dev 11/12/17/18）

每格 300 条；9 个 runner（3 K/模式 × 3 种子）并行，**0 invalid**，`decisions_cap` 全为 300。

### 5.1 池化（各 3,600 条）

| 臂 | 成功（`return_decisions==300`） | 成功率 | 均值 | 中位数 | 不同取值数 |
| --- | --- | --- | --- | --- | --- |
| **K=12 stochastic** | 38 / 3600 | **1.0556%** | 132.4992 | 143.0 | 221 |
| **K=48 stochastic** | 91 / 3600 | **2.5278%** | 129.4397 | 141.0 | 222 |
| **K=48 greedy** | 600 / 3600 | **16.6667%** | 161.8333 | 148.0 | 8 |

### 5.2 按窗口（stochastic，每窗 900 条）

| 窗口 | K=12 成功/900 | K=12 率 | K=48 成功/900 | K=48 率 | 差（K48−K12） |
| --- | --- | --- | --- | --- | --- |
| 11 | 5 | 0.5556% | 19 | 2.1111% | +1.5556 pp |
| 12 | 1 | 0.1111% | 4 | 0.4444% | +0.3333 pp |
| 17 | 5 | 0.5556% | 1 | 0.1111% | −0.4445 pp |
| 18 | 27 | 3.0000% | 67 | 7.4444% | +4.4444 pp |

### 5.3 按种子（stochastic，每种 1,200 条）

| 种子 | K=12 成功 | K=12 率 | K=48 成功 | K=48 率 |
| --- | --- | --- | --- | --- |
| 0 | 5 | 0.4167% | 35 | 2.9167% |
| 1 | 9 | 0.7500% | 26 | 2.1667% |
| 2 | 24 | 2.0000% | 30 | 2.5000% |

### 5.4 K=48 greedy 的 12 个 (种子, 窗口) 格

**2 / 12 格成功**（格内 300 条全成功，每格只有 1 个不同取值）：

| 格 | 成功/300 | 均值 |
| --- | --- | --- |
| s1_w18 | **300** | 300.0 |
| s2_w11 | **300** | 300.0 |
| 其余 10 格 | 0 | 36.0–256.0 |

---

## 6. 与 v4.5.0 `S` 并排（只列数据，**不做检验**）

| | v4.5.0 `S` | v5.8.0 K=12（内部对照） | v5.8.0 K=48 |
| --- | --- | --- | --- |
| 训练数据 | 5,166 状态（DAgger 3 轮，H=120） | **2,400 新状态**（随机行为，H=120） | 同左（同一批 2,400） |
| 观测 | 近 12 弹 × 6 = 72 | 同（106 维） | **近 48 弹 × 6 = 288（322 维）** |
| stochastic 池化成功率 | **13.4444%**（484/3600） | 1.0556%（38/3600） | 2.5278%（91/3600） |
| 与 `S` 的差 | — | −12.3888 pp | **−10.9166 pp** |
| greedy 成功格 | **3 / 12** | 未测 | **2 / 12** |
| greedy 池化 | 25.0000%（900/3600） | 未测 | 16.6667%（600/3600） |

`S` 的数字取自 `Document/Update/Alpha/v4.5.0/evidence/CF/eval_{stochastic,greedy}_summary.json`
（本轮 preflight 重新核对过：stochastic 484/3600、greedy 900/3600）。

---

## 7. 判据现状（仅陈述本轮数据，不下结论）

| # | 判据 | 本轮 | 成立？ |
| --- | --- | --- | --- |
| **P1** | K=48 stochastic 池化成功率 **> 13.4444%** | 2.5278% | **否** |
| **P2** | K=48 greedy 成功格 **> 3**（共 12 格） | 2 | **否** |
| **P3** | 同数据 **K=48 − K=12 > 0** | +1.4722 pp（91 vs 38 条） | **是** |

按预注册 §2.1，这一形状对应 **S-partial**（“观测有增益但不足以弥补数据差异”）；
P1 的单侧 Fisher + CP95、P3 的检验与区间属于独立分析轮，本文件不做。

---

## 8. 偏差清单（如实记录）

1. **采集按窗口并行**：4 个进程各跑 1 个窗口（每进程 `random.Random(0)` 独立起流），
   而不是 v4.5.0 那种「单进程、4 窗顺序、一条 RNG 流」。窗口顺序与「每窗 600 状态」不变，
   但 4 个窗口的行为动作序列不再是单流连续；**RNG 语义因此与 v4.5.0 采集不完全一致**。
   预注册 §1 只固定了「锚点 8663、均匀随机 `random.Random(seed)`、4×600」，未固定进程拓扑。
2. **episode 终止处理**：`_terminal_of` 返回非 `engine_dead` 的 terminal（如 stage_clear）时，
   本轮把该 episode 也结束并重启（v4.5.0 的 collect 会继续在同一 parent 上走）。本轮 20 个
   episode 里 **16 个以 `first_death` 结束、4 个在状态数达到 600 时被正常截断（无 terminal）**，
   非死亡 terminal 分支**一次也没有被触发**。
3. **自检额外产物**：`--mode selfcheck` 额外把 240 行等价性证据落盘为
   `selfcheck_equiv_rows.jsonl`（预注册未要求，作为可复核证据附上）。
4. **源 cfg 仍是可出声的**：`/root/v400-data/game/th08.cfg` 解码为
   `musicMode=1 playSounds=1 musicVolume=39 sfxVolume=36`（AGENTS.md §9.2 记录的缺口未修）。
   本轮**不修改**该只读源：每个私有 data 目录都用 `v400_make_cfg.py --out` 重新生成
   muted cfg 并 `--inspect` 四字段全 0 后才启动引擎（43/43 muted），且启动环境
   `SDL_AUDIODRIVER=dummy`。**本轮没有任何可出声的 cfg**。
5. 没有把每格 300 降到 200（总墙钟 20 min 45 s ≪ 2.5 h）。
6. 未做任何统计检验 / 置信区间 / p 值（按任务要求）。

---

## 9. 不能声称什么（预注册 §5 原文）

- 不能声称「学会了 20 s 躲弹幕」（本轮评测仍在 300 决策上限）；
- 不能把 K=48 与 v4.5.0 的差异全归给观测（有数据差异；用 §1 的内部对照拆开）；
- 不能声称像素臂结论；不能把 12 格 greedy 当独立样本；
- 不能把 300 决策预算的结果外推到 600/900 决策。

---

## 10. 落盘

证据目录 `Document/Update/Alpha/v5.8.0/evidence/OBS48/`（逐文件 sha256 见同目录 `manifest.json`）：

| 文件 | 说明 |
| --- | --- |
| `labels_obs.jsonl` | 2,400 行标签 + **每行原始观测**（≤64 子弹 / 4 敌 / laser / state / 引擎计数） |
| `labels_stats.json` | safe 率、原始子弹保存分布、标签成本 |
| `merge.json` | 池化与逐窗 sha256 |
| `labeller_selfcheck.json` | H=600 的 18/18 + K=12 等价自证（含逐行 compare） |
| `selfcheck_equiv_rows.jsonl` | 240 行 K=12/K=48 等价性证据 |
| `fidelity_d3.json` | D3 五条断言 |
| `preflight.json` | pins、维度、v4.5.0 `S` 复核、源 cfg 解码 |
| `audio_audit.json` | 43 个私有 cfg 全 muted；本轮引擎进程 0 |
| `train_k12.json` / `train_k48.json` | 各 3 种子的 loss/acc/ckpt sha256 |
| `train_k12_seed{0,1,2}.json` / `train_k48_seed{0,1,2}.json` | 逐种子训练报告 |
| `eval_k12_stochastic.jsonl` / `eval_k48_stochastic.jsonl` / `eval_k48_greedy.jsonl` | 各 3,600 条评测原始行 |
| `eval_*.summary.json` | 逐 (K, 模式, 种子) 汇总 |
| `eval_merge.json` | 池化与 sha256 |
| `diagnostics.json` | 逐 (种子, 窗口)/池化的成功率、均值、中位数、不同取值数；K12/K48 并排 |
| `commands.tsv` | 每个 runner 的 exit / 墙钟 / argv |
| `manifest.json` | 本目录所有文件的 sha256 + ckpt 的路径与 sha256 |
| `RUN.md` | 本文件 |

ckpt 留在 `.tmp_v580_obs48/ckpt/k{12,48}/seed{0,1,2}/model.pt`（**不复制进 Document**），
路径与 sha256 登记在 `manifest.json` 的 `checkpoints` 字段。
