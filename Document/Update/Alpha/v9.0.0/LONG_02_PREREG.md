# LONG-02 预注册 — 输出窗口：把「目标相对位置」喂给学生（批次 A / B / C）

2026-11-29 · 训练端 DSH 主代理 · 工单 [`TRAINING_HOST_REQUEST_LONG_01_TO_05.md`](TRAINING_HOST_REQUEST_LONG_01_TO_05.md) 的 **LONG-02** 单

> **冻结声明。** 本文件在运行任何 LONG-02 批次、查看任何新根（`9300–9363`）结果之前写定。
> 运行后只允许往 `LONG_02_BATCH_A/B/C.md` 追加实测值与判读，**不得回改本文件**。

## 0　范围

- 任务：原创训练场 `window`（难度 1）。**不启动 TH08 引擎、不读游戏资产、真实引擎局数 = 0**。
- 只用 `train` 族（原规则）取训练样本；`holdout` 族（`(2/π)·arcsin(sin(·))` + 窗口相位 +9 + 偶数波追加侧弹）只用于评测。
- 白名单：`tools/rl/v900_long02.py`、`tests/test_v900_long02.py`、`configs/v900/long02/*.json`、
  `.tmp_v900_LONG_02_<批次>/`、本目录 `LONG_02_*.md`。既有工具只读复用（尤其 `tools/rl/v900_edge_window.py` 提供 b8 配方）。

## 1　问题与既有事实

| 项 | 值 | 来源 |
| --- | --- | --- |
| `window/1` 教师（含 goal，`geometry_action`） | **12 / 10**（train / holdout） | 回执 09 §1 |
| 无 goal 教师（`geometry_no_goal`） | **1 / 1** | 回执 09 §1 |
| 单帧 74 维 DAgger 学生 | **9.67 / 12**（train，init 12/8/9） | 回执 09 §2 |
| 同上，换规则 | **0.67 / 12**（holdout，init 0/0/2） | 回执 09 §2、§5 |
| 关键诊断 | 74 维状态里**没有 goal**，含 goal 教师 12/12 而该信息集上限只有 5/16 | 回执 09 §3 |

- **假设 H1**：`window` 的失败主要不是「不会避弹」，而是「不知道要往哪走」。
  把**决策当下可观测的目标相对位置**加入输入后，学生在两条规则上的
  **存活且输出达标**率都会显著提高。
- **对照 H0**：收益只来自「输入更宽/参数更多」，与目标信息无关
  ——由 `goal_zero` 臂（同形状 77 维、三个维度恒零）排除。

## 2　任务机制（决策手册，冻结）

- 局末 `success` 的定义（`touhou_rl/training_arena/reference.py` 与 `tensor.py`）：
  `frame == duration(216)`**且** `progress >= quota`。`difficulty=1` 时 `quota=39`、`shield=1`（可挡一次命中）。
- `progress` 每次 +1 的条件（当步两帧之一）：存活 **且** 处于开窗帧 **且**
  `|goal_x - player_x| <= 14*SCALE(224 px)` **且** `progress < quota`。
- 开窗：`(frame + (9 if holdout else 0)) % 44 < 29`（29/44 帧开）。
- 目标：`goal_y` 恒为 `105*SCALE`；`goal_x = path(frame, 64, 32 if holdout else 26, .047)`。
- 一局最多 **109** 个决策（每决策 2 帧）。

## 3　失败分解（批次 A 交付，冻结口径）

每局按终局状态分四类，另加两个诊断量：

| 类别 | 定义 |
| --- | --- |
| `success` | 存活到 216 帧且 `progress >= quota` |
| `survived_under_quota` | 存活到 216 帧但 `progress < quota`（**活到窗末但输出不足**） |
| `died_after_quota` | 死亡但死亡时 `progress >= quota`（**达配额后死亡**） |
| `died_before_quota_zero` | 死亡且 `progress == 0`（**一次输出都没拿到就死**） |
| `died_before_quota_partial` | 死亡且 `0 < progress < quota` |

诊断量：
- `first_scoring_frame`：该局第一次**实际**拿到 `progress` 的帧号（没有则 `null`）。
- `progress/quota` 的分布（中位数与四分位）。

> **口径说明（如实登记一处与工单措辞的差异）**：工单建议的「到窗前死亡」在本任务里不能按
> 「开窗帧」切分——`window` 的开窗相位是 `(frame + 0) % 44 < 29`，**帧 0 就是开窗**。
> 真正的「窗前」是「首次进入可得分位置（开窗 **且** `|goal_x − player_x| <= 224 px`）之前」。
> 因此本单用 `died_before_quota_zero`（一次输出都没拿到）作为「到窗前死亡」的可验收替身，
> 并额外报告每局的 `first_scoring_frame`；如需严格版「首次机会前死亡」，需在批次 A 记录逐决策
> 的 `(frame, position, progress)` 后重算，本单在 A 批一并落盘该轨迹字段。

## 4　可观测性登记与预注册字段（批次 A 必须先做）

**逐个枚举决策当下 `arena` 上可读的字段**，并登记它是否已在冻结 74 维编码里、是否属于未来信息：

| 字段 | 是否在 74 维里 | 性质 |
| --- | --- | --- |
| `position`（2） | ✅（归一化后前 2 维） | 当前 |
| `projectiles`（`BULLETS×6`，含 TTL） | ✅ 仅最近 12 个、仅 6 字段 | 当前 |
| `frame` / `progress` / `shield` / `cooldown` / `last_action` / `act_hist` | ❌ | 当前 |
| `episode.goal[frame]`（2） | ❌ | **当前帧索引**，属当前可观测 |
| `episode.open_window[frame]`（1） | ❌ | **当前帧索引**，属当前可观测 |
| `episode.goal[frame+k]`, `k>0` | ❌ | **未来**，禁止 |
| `episode.open_window[frame+k]`, `k>0` | ❌ | **未来**，禁止 |
| `episode.waves`（整张生成表） | ❌ | **未来**，禁止 |
| `episode.start/duration/limit/period/first_wave/quota` | ❌ | 元信息，禁止入输入 |

**预注册选定的三个维度**（`goal_rel` 臂，追加到 74 维之后）：

```
d0 = (goal_x_now - player_x) / SPAN_x        # SPAN_x = HIGH[0] - LOW[0] = 1920
d1 = (goal_y_now - player_y) / SPAN_y        # SPAN_y = HIGH[1] - LOW[1] = 1680
d2 = 1.0 if open_window_now else 0.0
```

- `goal_x_now = episode.goal[frame][X]`、`goal_y_now = episode.goal[frame][Y]`、`open_window_now = episode.open_window[frame]`，
  **只允许索引 `frame`**。
- **对照 `goal_zero`**：同样 77 维，但最后三维恒为 `0.0`（同宽零填充）。
- 两个 77 维臂的参数、教师、更新数、互动额度、训练根完全一致。
- **泄漏测试（硬条件）**：把 `episode.goal[frame+1:]` 与整张 `episode.waves` 替换为极大扰动后，
  `goal_rel` 的编码必须**逐位不变**；同时 `d0,d1,d2` 必须与从 `episode` 独立重算的值逐位相等。

## 5　三臂

| 臂 | 输入 | 维度 | 语义 |
| --- | --- | --- | --- |
| `base74w` | 当前帧 | 74 | **旧学生基线**（b8 `window_dagger` 配方逐位复现，用于「同规则至多退 2/32」） |
| `goal_zero` | 74 + `[0,0,0]` | 77 | **主对照**（同宽零填充） |
| `goal_rel` | 74 + `[d0,d1,d2]` | 77 | **候选**（当前可观测目标相对位置） |

参数：74 维 = 89,618；77 维 = 90,386（两臂相同，由形状决定）。

## 6　训练配方（三臂同配方，冻结）

- 教师：**`geometry_full`**（`geometry_action`，含 goal 项）。依据：回执 09 §1 实测「教师必须按任务选」，
  `window` 用含 goal 教师（12/10）而非无 goal（1/1）。
- 网络：两层各 256 单元 + ReLU + 18 输出；Adam lr `3e-3`，batch `128`，交叉熵。
- 每次拟合 **2,400** 更新；**3** 轮 DAgger；每轮 **6** 个 rollout 根；初始化 **0/1/2**。
- 第 0 轮数据集来自**同一份** `geometry_full` 演示（`9000–9015`，原规则），三臂共用同一观测序列，只在输入构造上不同。
- **只用 `train` 族**；`holdout` 族进训练矩阵即视为硬失败。

## 7　根谱系

| 用途 | 根 | 谁用过 |
| --- | --- | --- |
| 训练 | `9000–9015`（16） | V900-02/03/04 冻结训练根；b8 也用这一组 |
| 旧诊断面板 | `9100–9111`（12） | 自 V900-02 冻结；**只做诊断** |
| `holdout` 族池 | `9032–9099` | 本单**不用**（不在原规则） |
| **开发根 A2（筛选）** | `9300–9331`（32） | **无任何批次用过** |
| **开发根 B2（复验）** | `9332–9363`（32） | **无任何批次用过**，只开一次 |

## 8　能力门（唯一裁决口径）

**主指标**：开发根 B2（32 根）`holdout` 族上**存活且输出达标**（即 `success`）的局末成功率。

对每个初始化 $i\in\{0,1,2\}$ 须**同时**满足：

| 门 | 判据 | 阈值 |
| --- | --- | --- |
| **H1 相对零填充对照** | `goal_rel − goal_zero` 逐根配对成功率差的 95% 区间下界（`holdout` 族，32 根） | **> 0** |
| **H2 同规则不回退** | `base74w − goal_rel` 在 `train` 族上的成功局数差 | **≤ +2 / 32** |

- 通过：至少 **2/3** 个初始化同时满足 H1、H2。
- 三个初始化的完整结果（两族、三臂、四类失败分解）**全部公开**。
- 区间：根级配对百分位自助法 20,000 次重采样，`seed = 9004 + 17·init + (family == holdout)`，
  并报精确符号检验。同一根即配对单位（无分支 → 祖先 = 根）。

## 9　预算与收敛

| 批次 | 上限（决策） | 内容 |
| --- | ---: | --- |
| A 分解与接线 | 40,000 | 可观测性/泄漏审计、`base74w` 三初始化复现、旧面板失败分解 |
| B 配对初筛 | 120,000 | `goal_zero` vs `goal_rel` 三初始化训练 + 开发根 A2 初筛（含 `base74w` 参照） |
| C 独立复验 | 120,000 | 冻结权重在开发根 B2 上评测一次 |
| 整单 | **≤ 480,000** | 试跑、失败启动、评测全部入账 |

- **筛查停止规则（冻结）**：若开发根 A2 上没有任何初始化满足
  `Σ_roots(goal_rel − goal_zero) ≥ 0`（`holdout`），则结算为负结果，**开发根 B2 保持未开**。
- 有信号才按实测成本分批推进 C；不得用 B2 调参。

## 10　不做的事

- 不把 `goal[frame+k]`（k>0）、`open_window[frame+k]`、`episode.waves`、`quota`/`period`/`first_wave` 等元信息喂进输入。
- 不在 `holdout` 族上训练；不在看过 B2 之后改门限。
- 不用合成/mock 结果代替真实闭环评测。
