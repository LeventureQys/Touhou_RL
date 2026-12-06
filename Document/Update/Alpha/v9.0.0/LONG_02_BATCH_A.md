# LONG_02_BATCH_A — 失败分解、目标字段可观测性与 b8 基线复现（2026-11-29）

工单 [`TRAINING_HOST_REQUEST_LONG_01_TO_05.md`](TRAINING_HOST_REQUEST_LONG_01_TO_05.md) / **LONG-02 批次 A** ·
预注册 [`LONG_02_PREREG.md`](LONG_02_PREREG.md)

## 0　标识

| 项 | 值 |
| --- | --- |
| 批次 | **LONG-02 / a**（失败分解 + 可观测性 + 基线复现；40,000 决策上限） |
| 主机 | `Windows-11-10.0.26300-SP0`，Python 3.12.10，torch 2.14.1+cu132，numpy 2.5.4，`torch_threads=1` |
| 工具 | `tools/rl/v900_long02.py`（`run` / `verify` / `book` / `audit-roots`） |
| 用例 | `tests/test_v900_long02.py`（**16 passed**） |
| 冻结配置 | `configs/v900/long02/a.json`，SHA-256 见 `long02_a.json` 的 `config.sha256` |
| 证据 | `.tmp_v900_LONG_02_a/`：`long02_a.json`、`observability.json`、`cells/base74w_{0,1,2}.json`、`reference/*.json`、`roots.json`、`ledger.json`、`verify.json` |
| 实际命令 | `python -B tools/rl/v900_long02.py run --config configs/v900/long02/a.json --out .tmp_v900_LONG_02_a/long02_a.json --run-dir .tmp_v900_LONG_02_a --stage main` |
| 真实引擎 | **0 局**（原创训练场 `window/1`） |
| 预算 | **20,981 / 40,000**（冒烟 1,895 + 早先失败冒烟 552 + 正式运行 18,534），Wall 43.7 s |
| 退出码 | `audit-roots` 0 · `run --quick` 0 · `pytest` 0（16 passed）· `run` **0** · `verify` **0**（16 项检查 0 失败） |

## 1　三条结论

1. **b8 基线被逐位复现**：`base74w` 三个初始化的权重链 SHA、拟合行数、面板成功局
   （**12/0、8/2、9/0** train/holdout）与 `.tmp_v900_V900-04_b8/window_dagger.json` **完全一致**。
   上限数据（`reward` 与 `deceased` 两族）不再需要猜测。
2. **目标字段可观测性合格**：预注册的三维 `goal_offset` 与"从 `episode` 独立重算"的值
   **逐位相等**（>100 个状态）；把 **`goal[frame+1:]`、`open_window[frame+1:]` 与整张 `waves`**
   全部扰动后，编码向量**逐位不变**（0 处泄漏）。
3. **失败分解给出关键判读：`window` 的瓶颈不是"输出不足"，而是"配额达标后活不到局末"。**
   在另一规则上，36 局失败里 **15 局是"达配额后死亡"（41.7%）**，
   而"一次输出都没拿到就死"（工单设想的"到窗前死亡"）**一局都没有**。

## 2　失败分解（工单交付项：逐局失败分解）

面板 `9100–9111`（12 根 × 2 族），`base74w` 三初始化。类别定义见预注册 §3。

| init | 族 | success | survived_under_quota | **died_after_quota** | died_before_quota_zero | died_before_quota_partial | progress/quota 中位 | 首次得分帧中位 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | train | **12** | 0 | 0 | 0 | 0 | 1.00 | 2 |
| 0 | **holdout** | 0 | 0 | **5** | **0** | 7 | 0.731 | 2 |
| 1 | train | 8 | 0 | 3 | 0 | 1 | 1.00 | 5 |
| 1 | **holdout** | 2 | 0 | **6** | **0** | 4 | 1.00 | 4 |
| 2 | train | 9 | 0 | 0 | 0 | 3 | 1.00 | 2 |
| 2 | **holdout** | 0 | 1 | **4** | **0** | 7 | 0.923 | 2 |

读法：

- **`died_before_quota_zero = 0 / 72 局**，且首次得分帧中位数只有 **2–5 帧**：
  在 `window/1` 里开窗相位是 `(frame + 0) % 44 < 29`，**帧 0 就开窗**，
  所以"到窗前死亡"这个类别在本任务里**空集**（预注册 §3 的注记已预告这一点）。
- **另一规则上的主导失败是"达标后死亡"**（5/6/4 局）与"部分输出后死亡"（7/4/7 局）：
  学生通常**能**把 39 次输出打够（progress/quota 中位 0.73–1.00），
  真正缺的是**达标之后到第 216 帧的存活**。
- 教师参照（同批同面板）：`geometry_full` **12 / 10**（holdout 2 局 `survived_under_quota`）；
  `geometry_no_goal` **1 / 1**，holdout **11/12 局是 `survived_under_quota`** ——
  纯避弹教师"活着但永远打不够"，与回执 09 §1 的 1/1 一致，**反向验证了分解口径**。

## 3　可观测性审计（工单交付项：可见字段登记 + 预注册字段）

`observability.json` 里逐字段登记了决策当下可读的 11 个字段（是否已在 74 维里、是否属于未来、是否被禁）。
三项检查全部通过：

| 检查 | 结果 | 证据 |
| --- | --- | --- |
| `goal_offset_matches_independent_recomputation` | ✅ | >100 个状态，`d0/d1/d2` 与独立重算逐位相等，不匹配 0 |
| `future_goal_window_and_waves_do_not_leak` | ✅ | 把 `goal[frame+1:]`、`open_window[frame+1:]`、`waves` 全扰动后，编码向量**逐位不变**（4 个 (族, 根) 探针） |
| `zero_padding_control_is_three_zeros` | ✅ | 对照臂末三维恒 0，前 74 维 == 当前帧编码 |

- 预注册字段（只索引 `frame`）：`d0=(goal_x−player_x)/1920`、`d1=(goal_y−player_y)/1680`、
  `d2=1.0 if open_window else 0.0`；SPAN 取自 `v900_dagger_arena` 的 `HIGH−LOW = (1920, 1680)`。
- 实值样例：`train:9000` 首个决策 `[0.2911, 0.0000, 1.0]`；`train:9100` `[-0.0130, -0.0190, 1.0]`；
  `d0` 全程范围 `[-0.238, 0.291]`、`d1` `[-0.305, 0.017]`、`d2 ∈ {0.0, 1.0}`（两值都出现过）。

## 4　基线复现（工单要求的"冻结 parents"）

| init | 拟合行数链 | 权重 SHA 链 | 面板 train/holdout |
| --- | --- | --- | --- |
| 0 | `1728 / 2286 / 2862 / 3510` | 4 段**全部相同** | **12 / 0** |
| 1 | `1728 / 2302 / 2949 / 3597` | 4 段**全部相同** | **8 / 2** |
| 2 | `1728 / 2260 / 2852 / 3468` | 4 段**全部相同** | **9 / 0** |

⇒ 与 b8 的 `window_dagger` 逐位相同（`reproduced=true`、`successes_reproduced=true`），
89,618 参数、9,600 更新/初始化、教师 `geometry_full`。
**含义**：LONG-02 的 `base74w` 与 `goal_zero`/`goal_rel` 将共用同一份教师演示与同一套优化器，
两臂的差别只能来自那三个维度。

## 5　预算

| stage | 决策 | 局数 |
| --- | ---: | ---: |
| 早先失败冒烟（`input kind 'goal_rel'` 笔误） | 552 | 12 |
| 快速冒烟（2 训练根 × 2 评测根 × 1 初始化 × 20 更新） | 1,895 | 24 |
| **正式运行** | **18,534** | 210 |
| **合计** | **20,981** | 246 |

正式运行的主要阶段：教师演示 1,728；三次面板合计 5,679；两次参考策略 5,184；
三条链的 rollout 合计 5,391；可观测性 552。

## 6　对 LONG-02 主假设的含义（预注册范围内，不越界）

预注册 H1 的动机是"74 维里没有 goal，因此学生不知道往哪走"。本批的分解**部分削弱**了这个动机：

- 学生**并不是**"走不到窗前"或"打不出输出"——首次得分在第 2–5 帧，holdout 上 progress/quota 中位 0.73–1.00；
- 另一规则上的主要失败是**达标之后活不到局末**（15/36）。

所以下一批（B）即使加入目标相对位置，**也可能只改善"打得更早/更稳"，而不足以改变"达标后存活"**。
这不改变预注册的裁决口径（H1/H2 仍按 32 根开发根 B2 判），但应在 B 批报告里作为**预期管理**登记。

## 7　尚缺与下一项

- **尚缺**：`goal_zero` 与 `goal_rel` 两臂的训练与配对初筛（批次 B，≤120,000 决策）、
  开发根 A2（`9300–9331`）筛选、开发根 B2（`9332–9363`）一次复验与 H1/H2 裁决（批次 C/C2）。
- **下一项已授权动作**：LONG-02 批次 B——三臂 × 初始化 0/1/2 训练 + 旧面板诊断 + 冻结权重，
  预算 120,000（本单上限 480,000）。
