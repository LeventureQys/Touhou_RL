# LONG_01_BATCH_C — 开发根 A 筛选（冻结权重，2026-11-29）

工单 [`TRAINING_HOST_REQUEST_LONG_01_TO_05.md`](TRAINING_HOST_REQUEST_LONG_01_TO_05.md) / **LONG-01 批次 C（筛选）** ·
预注册 [`LONG_01_PREREG.md`](LONG_01_PREREG.md) · 前置：[批次 A](LONG_01_BATCH_A.md) · [批次 B](LONG_01_BATCH_B.md)

## 0　标识

| 项 | 值 |
| --- | --- |
| 批次 | **LONG-01 / c**（开发根 A 筛选，**不训练**，冻结权重评测） |
| 开发根 A | `9200–9231`（**32 根**，首次打开；此前无任何批次用过） |
| 主机 | `Windows-11-10.0.26300-SP0`，Python 3.12.10，torch 2.14.1+cu132，numpy 2.5.4，`torch_threads=1` |
| 冻结配置 | `configs/v900/long01/c.json`，SHA-256 `cf1a749d63eeeb6a89d18eac4cc4a09f24b77705e8f5b1549291bc4ce7326d27` |
| 实际命令 | `python -B tools/rl/v900_long01.py run --config configs/v900/long01/c.json --out .tmp_v900_LONG_01_c/long01_c.json --run-dir .tmp_v900_LONG_01_c --stage main`（第一次，缺 wiring）与 `--stage main_run2`（修正后） |
| 报告生成 | 2026-11-29T02:27:xxZ（run1，见 `run1/long01_c_run1.json`）与 **2026-11-29T02:32:13Z**（run2，当前 `long01_c.json`） |
| 权重来源 | `.tmp_v900_LONG_01_b/freeze/`（9 项，SHA 由 `load_freeze` 与 `verify` 双重复核） |
| 证据 | `.tmp_v900_LONG_01_c/long01_c.json`、`cells/*.json`、`reference/*.json`、`ledger.json`、`verify.json`、`run1/`（第一次运行的完整副本） |
| 真实引擎 | **0 局** |
| 预算实耗 | **104,007 / 120,000**（86.7%）：第一次运行 51,865 + 第二次运行 52,142 |
| 退出码 | `run` 0（两次）· `verify` **0**（36 项检查 0 失败） |

## 1　结论（筛查判据：通过，动用复验组一次）

- **筛查通过**。预注册 §8 的停止规则为「若没有任何初始化满足 `Σ(history4 − dup4) ≥ 0`（holdout 族）则停止、开发根 B 保持未开」。
  实测三次初始化分别为 **+3 / +1 / 0**，**三个都 ≥ 0**，故按预注册**冻结候选并动用开发根 B 一次**。
- **开发根 A 上四帧历史仍只领先一点点**：holdout 均值 `history4` **1.33/32**、`dup4` **0.00/32**、
  `base74` **0.33/32**；同规则 `history4` 20.00、`base74` 23.67、`dup4` 18.67。
- **教师在新根上仍然可解**：`geometry_no_goal` **32 / 32**（train）、**31 / 32**（holdout）；
  `geometry_full` 27 / 28。⇒ 新根不是"不可解"，学生与教师之间的差距是真实能力差距。

## 2　主表（开发根 A `9200–9231`，每格 /32）

| 臂 | init 0 | init 1 | init 2 | 均值 train | 均值 holdout |
| --- | --- | --- | --- | ---: | ---: |
| `base74`（74 维当前帧，原策略） | 23 / 0 | 28 / 0 | 20 / 1 | **23.67** | **0.33** |
| `dup4`（当前帧 ×4，主对照） | 17 / 0 | 17 / 0 | 22 / 0 | 18.67 | **0.00** |
| **`history4`（4 帧真实历史，候选）** | **21 / 3** | **25 / 1** | **14 / 0** | **20.00** | **1.33** |

（每格为 train / holdout；分母 32 + 32；同一根两族配对。）

## 3　双向翻转（holdout 族，32 根）

| 对照 | init 0 | init 1 | init 2 |
| --- | --- | --- | --- |
| `history4 − dup4` | **+3**（3 胜 0 负 29 平，`stable_positive`） | **+1**（1/0/31，`stable_positive`） | **0**（0/0/32，`no_change`） |
| `history4 − base74` | **+3**（3/0/29，`stable_positive`） | **+1**（1/0/31，`stable_positive`） | **−1**（0/1/31，`stable_negative`） |

- **无任何一局出现"历史臂失败而对照成功"的 holdout 反例**（相对 `dup4`：losses = 0 / 0 / 0）。
  但由于分母 32 且差值只有 0–3 局，**这不是显著收益**——G1 的自助下界在复验组上很可能仍跨 0。

## 4　一次配置缺项、两次运行的确定性复现（如实登记）

1. **第一次运行（stage `main`，51,865 决策）**：`c.json` **漏写 `wiring_audit` 块**，
   代码回退到单根 `[9000]`，导致 `episode_reset` 检查因"只有 1 个根"而无法执行 →
   `wiring_audit_passed = false`。**臂、根、权重、评测数值全部正常**，仅接线审计少一项。
2. **修正**：给 `c.json` / `c2.json` 补上 `wiring_audit`（`roots [9000, 9100]`，与 a/b 完全相同），
   并在配置里写入 `amendments` 说明「未改动臂、初始化、根、预算或门阈值」。新 SHA 见 §0。
3. **第二次运行（stage `main_run2`，52,142 决策）**：`wiring` 5/5 通过；
   **九个 cell 的逐根成功/帧数/逐决策动作序列与第一次运行逐位相同**（下表），
   面板决策数完全相同（仅接线审计从 2 局变 4 局，多 277 决策）。

| 检查 | 结果 |
| --- | --- |
| `run1.table == run2.table` | **true** |
| 9 × (train 逐根 `(root, success, frames)`) | **全部 identical** |
| 9 × (holdout 逐根 `(root, success, frames)`) | **全部 identical** |
| 9 × (逐决策动作序列) | **全部 identical** |

- 第一次运行的完整副本保留在 `.tmp_v900_LONG_01_c/run1/`（报告、9 个 cell、接线审计、roots、账本快照），
  **两次结果一并公开，未挑选**。

## 5　预算（全部入账）

| stage | 决策 | 局数 |
| --- | ---: | ---: |
| `main`（缺 wiring 的第一次运行） | 51,865 | 711 |
| `main_run2`（修正后正式运行） | 52,142 | 717 |
| **合计** | **104,007** | 1,428 |

阶段明细（第二次运行，决策）：9 次 64 局面板 **37,796**；`geometry_no_goal` 6,901；`geometry_full` 6,532；
等价性 420；接线审计 434。上限 120,000，余 15,993。

## 6　交付与下一步

**已取得**：`dev_a` 首次打开、三臂 × 三初始化的 32×2 配对结果、双向翻转、教师在新根上的可解性、
两次运行逐位一致、`verify` 36 项检查 0 失败。

**下一步（已授权、且只做一次）**：按预注册以**同一批冻结权重**打开开发根 B（`9232–9263`，32 根），
按 G1/G2/G3 裁决能力门；`open_once` 标记 `dev_b_opened.json` 保证**不会第二次打开**。
