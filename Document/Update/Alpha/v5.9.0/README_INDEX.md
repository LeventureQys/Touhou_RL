# README_INDEX — v5.9.0 跨轮综合报告入口

- 主交付：[`SYNTHESIS_2026-11-21.md`](SYNTHESIS_2026-11-21.md)（14 轮 · v4.4.0 → v5.7.0）
- 本目录**只有这两个文件**；这两个文件之外的一切内容都在历次版本轮自己的目录里，本目录不复制任何证据。
- 写法：中文、结论先行、表格为主。**只读核对，未启引擎、未改任何既有文件、未 `git add`/`commit`。**

---

## 1. 30 秒认路

| 你想要 | 直接跳 |
| --- | --- |
| 一句话结论 + 三档能力（10 s / 20 s / 30 s） | [SYNTHESIS §0](SYNTHESIS_2026-11-21.md#§0-一句话总账) |
| 14 轮的判据结果一张表 | [SYNTHESIS §1](SYNTHESIS_2026-11-21.md#§1-全部-14-轮的判据结果) |
| 「到底哪条臂在哪一个读数上最好」 | [SYNTHESIS §2.2](SYNTHESIS_2026-11-21.md#22-均值--150--300--600-满段是五个不同读数)（五个读数给三个不同冠军） |
| 「离通关还差多远」 | [SYNTHESIS §2.4](SYNTHESIS_2026-11-21.md#24-到-g410-2-的距离粗算含公式与不确定性)（含公式、三档外推、所需降幅 9×–59×） |
| 哪些事实已经钉死 | [SYNTHESIS §3](SYNTHESIS_2026-11-21.md#§3-已确立的事实每条带出处与数字)（15 条，每条带 n） |
| 哪些事本轮系列**判不了** | [SYNTHESIS §4](SYNTHESIS_2026-11-21.md#§4-尚未确立--无法判定每条说明为什么)（9 条，每条给原因） |
| 测量陷阱（写新预注册前必读） | [SYNTHESIS §5](SYNTHESIS_2026-11-21.md#§5-方法学教训测量陷阱清单可复用)（8 条，每条带当时实例与数字） |
| 下一条该跑什么 | [SYNTHESIS §6](SYNTHESIS_2026-11-21.md#§6-下一步的三条路线按证据强度排序)（三条路线 + 成本 + 判据 + 失败结论） |
| 两处来源打架时看什么 | [SYNTHESIS §8](SYNTHESIS_2026-11-21.md#§8-来源冲突清单两侧并列不裁决)（15 条，两侧并列） |
| 合规与资产核对 | [SYNTHESIS §7](SYNTHESIS_2026-11-21.md#§7-合规与资产逐项核对含本次实测) |

---

## 2. 按目的分流

### 2.1 「我要判断下一步跑哪条路线」

读三节，按顺序：**[§0.1 能力阶梯](SYNTHESIS_2026-11-21.md#01-能力阶梯三档)** → **[§2.4 到 G410-2 的距离](SYNTHESIS_2026-11-21.md#24-到-g410-2-的距离粗算含公式与不确定性)** → **[§6 三条路线](SYNTHESIS_2026-11-21.md#§6-下一步的三条路线按证据强度排序)**。

判决性句：`S` 的三档 `≥300` 率是 **13.4444% / 14.0000% / 13.7222%**，全部训练侧改动的最好值是 **4.4722%**；要把每决策风险从 **0.01526** 压到 **0.00170**（1% 目标）或 **0.000257**（50% 目标）。

### 2.2 「我要复核某个数字」

先看 [§1 表的「来源」列](SYNTHESIS_2026-11-21.md#§1-全部-14-轮的判据结果)，它给出该轮的 `analysis.json` 短标签；再到本文件 §3 的表把短标签换成长路径与 sha256；最后用 §4 的命令重算。

### 2.3 「我要写下一轮的预注册」

必读三节：**[§5 八条陷阱](SYNTHESIS_2026-11-21.md#§5-方法学教训测量陷阱清单可复用)**（尤其 ① 确定性伪重复、② 簇级 vs episode 级、⑦ 基线不可达、⑧ 并发写入）→ **[§4](SYNTHESIS_2026-11-21.md#§4-尚未确立--无法判定每条说明为什么)**（哪些洞还没填）→ **[§6](SYNTHESIS_2026-11-21.md#§6-下一步的三条路线按证据强度排序)**（哪条路线的判据在现有单位下可达）。

必须先解决的两个预注册缺口（都有出处）：

1. `S-sparse` 的分母是 dev 还是训练流——`v5.6.0` 两种读法**结论相反**（68.6944% 触发 vs 11.5500% 不触发，`CURR/A` §6.1）。
2. `S-sparse` 与 `S-mixed` 的**优先级**——预注册未定义，两条处方互相冲突（`CURR/A` §10）。

---

## 3. 证据地图（14 轮 → 主文件 → 体量 → sha256）

| 轮 | 主文件（该轮自己的重算） | 字节 | sha256（前 16 位） | 该轮的叙述层文件 |
| --- | --- | ---: | --- | --- |
| v4.4.0 | [`TERM/analysis.json`](../v4.4.0/evidence/TERM/analysis.json) | 37,365 | `64f9e17797c0c445` | `SUMMARY_FOR_DECISION.md`、`ANALYSIS.md`、`RUN.md` |
| v4.5.0 | [`CF/analysis.json`](../v4.5.0/evidence/CF/analysis.json) | 44,791 | `aa608cf6507fd945` | 同上 + `CROSS_ROUND.md` |
| v4.6.0 | [`MA/analysis.json`](../v4.6.0/evidence/MA/analysis.json) | 95,288 | `3db054cd91817216` | 同上 |
| v4.7.0 | [`BCRL/analysis.json`](../v4.7.0/evidence/BCRL/analysis.json) | 67,212 | `dc817c87972cc695` | 同上 |
| v4.8.0 | [`HZ/analysis.json`](../v4.8.0/evidence/HZ/analysis.json) | 39,572 | `a993cc74e2665860` | 同上 |
| v4.9.0 | [`ENS/analysis.json`](../v4.9.0/evidence/ENS/analysis.json) | 34,244 | `61ef52c781e18aa0` | 同上 + `CROSS_ROUND_4.md` |
| v5.0.0 | [`REG/analysis.json`](../v5.0.0/evidence/REG/analysis.json) | 41,619 | `a5a371d9e3f630b7` | 同上 |
| v5.1.0 | [`LADDER/analysis.json`](../v5.1.0/evidence/LADDER/analysis.json) | 25,695 | `3d5700e916aebcc4` | 同上 |
| v5.2.0 | [`XLADDER/analysis.json`](../v5.2.0/evidence/XLADDER/analysis.json) | 61,056 | `36be028a5514bafd` | 同上 + `CROSS_ROUND_5.md` |
| v5.3.0 | [`T20/analysis.json`](../v5.3.0/evidence/T20/analysis.json) | 73,810 | `99ccf854c5a6c4a1` | 同上 |
| v5.4.0 | [`XL30/analysis.json`](../v5.4.0/evidence/XL30/analysis.json) | 125,763 | `574623c1ae0cc1d0` | 同上 |
| v5.5.0 | [`THRESH/analysis.json`](../v5.5.0/evidence/THRESH/analysis.json) | 63,350 | `d96f15bb73d88647` | **只有 `ANALYSIS.md` + `RUN.md`**（无 `SUMMARY_FOR_DECISION.md`） |
| v5.6.0 | [`CURR/analysis.json`](../v5.6.0/evidence/CURR/analysis.json) | 74,723 | `922dfce16d1e129f` | 同上 |
| v5.7.0 | [`CF600/analysis.json`](../v5.7.0/evidence/CF600/analysis.json) | 63,283 | `44c45be3bf28ef78` | **只有 `analysis.json` + 预注册**（写作时无 `ANALYSIS/RUN/SUMMARY`） |

**前史基线**（不是 14 轮之一，但每次都要引）：[`v4.3.1/SUMMARY_FOR_DECISION.md`](../v4.3.1/SUMMARY_FOR_DECISION.md)、[`v4.3.2/CORRECTION_R32_R33.md`](../v4.3.2/CORRECTION_R32_R33.md)（更正 fork 门）、[`v4.3.2/SUMMARY_FOR_DECISION.md`](../v4.3.2/SUMMARY_FOR_DECISION.md)、[`v4.3.3/SUMMARY_FOR_DECISION.md`](../v4.3.3/SUMMARY_FOR_DECISION.md)。

**预注册（判据的法律文本）**：每轮顶层一个 `PREREGISTRATION_*.md`；`v5.8.0` 目前**只有**预注册（[`PREREGISTRATION_OBS48_001.md`](../v5.8.0/PREREGISTRATION_OBS48_001.md)），无任何证据。

---

## 4. 如何复算（全部离线，不需要引擎）

### 4.1 复算某一轮的统计（先看该轮有没有自带分析器）

`v5.5.0` / `v5.6.0` 各有一个**纯离线**分析器，可直接重跑（这是最省事的一档）：

```powershell
cd D:\WorkShop\Touhou_RL
python .tmp_analysis_55\analyze_thresh.py      # v5.5.0 / THRESH
python .tmp_analysis_56\analyze_curr.py        # v5.6.0 / CURR
python .tmp_analysis_56\determinism_check.py   # 连跑两次、抹掉 created_utc 后比 sha256
```

两轮都把生成器的 sha256 写进了产物（`THRESH` = `32ad7bd411bb6f46…`、`CURR` = `4e09c91cdb3e7a78…`），重跑后可在 `analysis.json` 的 `generator` 字段对照。

### 4.2 复算「跨轮并排」的那几个数

`v5.5.0` / `v5.6.0` 的 `ANALYSIS.md` 都明写「参考臂的每个数字都由本轮从它们自己的原始 JSONL 重算」，并给出了核对表（`CURR/A` §9 的 16 行 `全一致 = True`、`THRESH/A` §10 的 9 项 `all_agree = True`）。要独立复核，读这些原始 JSONL：

| 臂 | 原始文件 | 行数 |
| --- | --- | ---: |
| `C-fair`（600 决策） | [`v5.1.0/evidence/LADDER/cfair_1200.jsonl`](../v5.1.0/evidence/LADDER/cfair_1200.jsonl) | 1,200 |
| `T` / `S`-stochastic / `S`-greedy（600 决策） | [`v5.2.0/evidence/XLADDER/`](../v5.2.0/evidence/XLADDER/) 的 9 份 `eval_*.jsonl` | 10,800 |
| `C-fair`（900 决策）/ `T` / `S`（900 决策） | [`v5.4.0/evidence/XL30/`](../v5.4.0/evidence/XL30/) 的 `cfair_1800.jsonl` + 9 份 `eval_*.jsonl` | 8,412 |
| v5.3.0 / v5.5.0 / v5.6.0 / v5.7.0 的 arm | 各轮 `evidence/*/train_seed*.jsonl`、`eval_armA_seed*.jsonl` | 15,600 / 15,600 / 15,600 / 7,200 |

### 4.3 复算 §2.4 的外推（一条命令）

```powershell
cd D:\WorkShop\Touhou_RL
python -c "
import math
T=2700; m=127.8628                      # S 的删失均值（XLADDER/aj）
q=m/(1+m); print('A:', q, q**T)          # 7.3e-10
p300,p600=504/3600,5/3600                # XLADDER/aj
qc=(p600/p300)**(1/300); print('B:', qc, p300*qc**(T-300))   # 1.3e-17
p3,p6=494/3600,4/3600                    # XL30/aj
qd=(p6/p3)**(1/300); print('B2:', qd, p3*qd**(T-300))        # 2.5e-18
print('need 1%:', 0.01**(1/T), ' need 50%:', 0.5**(1/T))     # 0.9982958 / 0.9997433
"
```

### 4.4 复核合规三件（只读）

```powershell
# 资产校验：应得 125 OK / 1 FAILED（v4.2.0/journal.jsonl 是已知活文件）
wsl -e bash -lc "cd /mnt/d/WorkShop/Touhou_RL && sha256sum -c ASSET_SYNC.sha256 2>&1 | grep -vc ': OK'"

# 引擎 sha256：应为 691bfd77…
wsl -e bash -lc "sha256sum /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern"

# 残留引擎进程（写作时刻为 22，全部属 .tmp_v570_cf600）
wsl -e bash -lc "pgrep -af th08-modern | head"
```

---

## 5. 冲突速查（完整 15 条见 SYNTHESIS §8）

最容易被误引的五条，先记这一版：

| 项 | 一侧 | 另一侧 |
| --- | --- | --- |
| 前缀校验点 | **2,165**（`TERM/aj`、`4.3.2/S`） | **2,166**（`4.3.2/CR` §4，含 frame 8664 那一点） |
| `v4.8.0` 就绪否 | **未就绪**（`MA/S`、`BCRL/S`、`ENS/S` 的并排表） | **284/3,600 = 7.8889%**（`HZ/aj`） |
| `v450_cf_label.py` 改动归属 | **外部改动**（`REG/S` §6.3-3） | **v5.2.0 自己**（`XLADDER/S` §6.3-4 + diff） |
| `v5.2.0 T` 执行口径 | **greedy/argmax**（`XLADDER/R`、`T20/R`） | **采样**（`XLADDER/aj` `t_arm_is_sampled_not_greedy`，distinct 42–137） |
| `≥150` 的 8.7% vs 8.6667% | **8.7000%**（`CURR/R` §0） | **8.6667% = 104/1,200**（`CURR/R` §6、`CURR/A` §3） |

---

## 6. 写作时刻的环境快照（供事后判定「哪个字节」）

| 项 | 值 |
| --- | --- |
| `git HEAD` | `7ec767473a72651959e756dfe00c36ac61938be4` |
| `tools/rl/v432_fork_arm.py` 现盘 sha256 | `c018758b0ecdb8510067bcedb2d0dd543d0e89cf19476d560dfbd3fedb1fb10d`（121,327 B）——与 `ae43ec9c…`（14 轮所用）和 `cf8d38a4…`（`v5.4.0` 记录的外部重写）都不同 |
| `v5.7.0/evidence/CF600/analysis.json` | 18 分钟内被重写一次：**69,335 B → 63,283 B**，判词未变 |
| `.tmp_v580_obs48` | 只有一个空的 `py/` 子目录（无标签、无评测） |
| WSL 引擎进程 | **22** 个，全部属 `.tmp_v570_cf600` |
| `ASSET_SYNC.sha256` | 126 行 / **125 OK / 1 FAILED**（`v4.2.0/journal.jsonl`，已知活文件） |

---

## 7. 本文件不含什么

- 不含新实验、不含新数字（所有数字都能在 §3 的主文件里找到）。
- 不含对冲突的裁决（§5 / SYNTHESIS §8 一律两侧并列）。
- 不含 G410-2 的通行判定（该门在 [`v4.1.0/state.json`](../v4.1.0/state.json) 里仍是 `not_started`）。
- 不含像素臂的新结论（只复核「结构上不可 fork」这一既有事实）。
