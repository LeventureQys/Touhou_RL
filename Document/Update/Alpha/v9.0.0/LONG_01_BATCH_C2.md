# LONG_01_BATCH_C2 — 开发根 B 独立复验与能力门裁决（2026-11-29）

工单 [`TRAINING_HOST_REQUEST_LONG_01_TO_05.md`](TRAINING_HOST_REQUEST_LONG_01_TO_05.md) / **LONG-01 批次 C2（唯一一次裁决）** ·
预注册 [`LONG_01_PREREG.md`](LONG_01_PREREG.md) · 前置：[A](LONG_01_BATCH_A.md) · [B](LONG_01_BATCH_B.md) · [C](LONG_01_BATCH_C.md)

## 0　标识

| 项 | 值 |
| --- | --- |
| 批次 | **LONG-01 / c2**（开发根 B 复验，**不训练**，权重取自 B 的冻结快照） |
| 开发根 B | `9232–9263`（**32 根**，**本次唯一一次打开**；`dev_b_opened.json` 已落盘，第二次运行会被拒绝） |
| 主机 | `Windows-11-10.0.26300-SP0`，Python 3.12.10，torch 2.14.1+cu132，numpy 2.5.4，`torch_threads=1` |
| 冻结配置 | `configs/v900/long01/c2.json`，SHA-256 `1c53f485b6cacbe52170a80fd75562594af9fcb4a3544474b628a08f611e90ba` |
| 权重 | `.tmp_v900_LONG_01_b/freeze/`（与 C 批同一批 SHA；`load_freeze` 与 `verify` 双重复核通过） |
| 实际命令 | `python -B tools/rl/v900_long01.py run --config configs/v900/long01/c2.json --out .tmp_v900_LONG_01_c2/long01_c2.json --run-dir .tmp_v900_LONG_01_c2 --stage main` |
| 报告生成 | 2026-11-29T02:32:36Z（UTC） |
| 证据 | `.tmp_v900_LONG_01_c2/long01_c2.json`、`cells/*.json`、`reference/*.json`、`dev_b_opened.json`、`ledger.json`、`verify.json` |
| 真实引擎 | **0 局** |
| 预算 | **50,801 / 120,000**（42.3%）；无 carried |
| 退出码 | `run` **0** · `verify` **0**（37 项检查 0 失败；**能力门另列为未通过**） |

## 1　能力门裁决（预注册 G1/G2/G3，唯一口径）

> **能力门：未通过（0 / 3 个初始化通过，要求 2/3）。**

| 初始化 | G1 配对均值（`history4−dup4`，holdout） | G1 95% 自助下界 | G1 | G2（`history4−base74`，holdout） | G2 | G3（`base74−history4`，train） | G3 | 全过 |
| --- | ---: | ---: | :---: | ---: | :---: | ---: | :---: | :---: |
| 0 | +1/32 = 0.0313 | **0.0000** | ❌ | +1（需 ≥ +4） | ❌ | +8（需 ≤ +2） | ❌ | ❌ |
| 1 | 0/32 = 0.0000 | **0.0000** | ❌ | −3 | ❌ | −4 | ✅ | ❌ |
| 2 | +2/32 = 0.0625 | **0.0000** | ❌ | 0 | ❌ | +11 | ❌ | ❌ |

- **G1 的符号检验**：胜/负/平分别为 `1/0/31`、`0/0/32`、`2/0/30`；单侧 p 值 `0.5`、`1.0`、`0.25`。
  **没有任何一局出现"历史臂失败而对照成功"的 holdout 反例**，但胜局只有 0–2 局，
  32 根配对自助法的 2.5 分位必然落在 0（见 §5 的口径注记），因此 `lower > 0` 不可能成立。
- **G2 方向相反**：换规则上历史臂**没有**比 74 维原策略多赢 4 局；初始化 1 反而少 3 局。
- **G3 原规则回退**：初始化 0/2 分别回退 **8 / 11 局**（上限 2），只有初始化 1 通过。

## 2　主表（开发根 B `9232–9263`，每格 /32；同一根两族配对）

| 臂 | init 0 | init 1 | init 2 | 均值 train | 均值 holdout |
| --- | --- | --- | --- | ---: | ---: |
| `base74`（74 维当前帧，原策略） | 25 / 0 | 20 / 3 | 21 / 2 | **22.00** | **1.67** |
| `dup4`（当前帧 ×4，主对照） | 16 / 0 | 18 / 0 | 26 / 0 | 20.00 | **0.00** |
| **`history4`（4 帧真实历史，候选）** | 17 / 1 | 24 / 0 | 10 / 2 | **17.00** | **1.00** |

双向翻转（holdout，32 根）：`history4−dup4` = **+1 / 0 / +2**（`stable_positive` / `no_change` / `stable_positive`）；
`history4−base74` = **+1 / −3 / 0**。

**逐根结果**（每臂 × 每初始化 × 每根 × 每族：`success` / `frames` / `outcome` / `first_death_frame` / `decisions`，
以及逐决策动作序列）在 `cells/<arm>_<init>.json` 的 `rows` 与 `actions` 字段，已逐文件登记 SHA；
本节只给汇总值，`verify` 从这些原始逐根行重算全部汇总（37 项检查 0 失败）。

参考（同一批 32 根）：`geometry_no_goal` **32 / 31**、`geometry_full` **27 / 27**。
⇒ 新根完全可解；差距在学生侧，且**教师与学生之间的鸿沟远大于三臂之间的差异**。

**技术无效 vs 合法失败**（工单要求分开列）：

| 类别 | 本批实测 |
| --- | --- |
| 技术无效（预算截断 / 超时 / 引擎异常 / 缺证据） | **0**（`phases_decisions_sum_equals_used=true`、`cumulative_decisions_within_cap=true`、0 次引擎启动、37 项证据检查 0 失败） |
| 合法失败（学生能力不足） | holdout：`history4` 仅 1/0/2 局成功（共 3/96 局）；`dup4` 0/96；`base74` 5/96。train：三臂分别 17/24/10、16/18/26、25/20/21（各 /32） |
| 未达门的判据 | G1 三初始化下界均 0.0000；G2 差值 +1/−3/0（需 ≥ +4）；G3 回退 8/−4/11（需 ≤ +2） |

## 3　三组根上的完整结果（一页看全，含未通过）

| 根集合（每族根数） | 臂 | init 0 | init 1 | init 2 | 均值 holdout |
| --- | --- | --- | --- | --- | ---: |
| 诊断面板 `9100–9111`（12） | base74 | 10 / 0 | 8 / 1 | 10 / 0 | 0.33 |
| | dup4 | 7 / 0 | 8 / 0 | 10 / 0 | 0.00 |
| | history4 | 9 / 3 | 10 / 0 | 7 / 0 | **1.00** |
| 开发根 A `9200–9231`（32） | base74 | 23 / 0 | 28 / 0 | 20 / 1 | 0.33 |
| | dup4 | 17 / 0 | 17 / 0 | 22 / 0 | 0.00 |
| | history4 | 21 / 3 | 25 / 1 | 14 / 0 | **1.33** |
| **开发根 B `9232–9263`（32）** | base74 | 25 / 0 | 20 / 3 | 21 / 2 | **1.67** |
| | dup4 | 16 / 0 | 18 / 0 | 26 / 0 | 0.00 |
| | history4 | 17 / 1 | 24 / 0 | 10 / 2 | **1.00** |

**读法**：`dup4` 在三组根上**恒为 0.00**（极稳）；`history4` 为 1.00 / 1.33 / 1.00；
`base74` 为 0.33 / 0.33 / **1.67**。
⇒ **在 1–3 局这个效应量级上，`history4` 与 `base74` 的先后顺序会随根集合翻转**，
而 `dup4` 始终最差。**没有任何一组根支持"四帧历史优于原策略"。**

## 4　判读（结论 + 适用范围）

1. **假设 H1 未获支持**：把最近 4 个决策时刻的动作前观测堆叠起来，
   **没有**让"只在原规则训练"的学生在另一条生成规律上取得可核验的提升。
   最好的读数（诊断面板 +1.00 vs 对照 0.00）在独立复验根上**没有兑现为优于原策略**。
2. **失败不是"没用上历史"**：B 批三个初始化的历史依赖翻转率 41.9%–53.2%，定位重放也显示
   历史块在首次分歧处真实相异、重放动作与原面板逐位相同。**信息被用了，但没有转化为跨规则收益。**
3. **"复制当前帧"这个对照本身是有害的**：同形状同参数量的 `dup4` 在三组根上 holdout 恒 0.00、
   train 也低于 74 维原策略（20.00 vs 22.00）。⇒ **单纯加宽输入不解决问题**（这才是干净的阴性对照）。
4. **原策略仍是本任务上最好的学生**：`base74` 在复验根上略优于两个 296 维臂（holdout 1.67、train 22.00），
   这与 b7 的 `single_best` 结论一致（原规则 9.33/12）。
5. **适用范围**：仅限原创训练场 `lure/1` 的这两种已知生成规律；开发根 B 检验的是**新 episode**，
   不是新规律。TH08 侧未涉及，真实引擎局数 0。

## 5　方法学注记（裁决时发现，未改门槛）

- **G1 在 32 根配对下几乎等价于「≥4 胜且 0 负」**：若 `w` 个胜、`32−w` 个平，
  自助均值 = `k/32`、`k ~ Bin(32, w/32)`，其 2.5 分位为 0 当且仅当 `(1−w/32)^32 > 0.025`，
  即 `w ≤ 3`。所以 `w=4, losses=0` 才可能让下界 > 0。
  **这不是事后改门槛**：门槛保持预注册原样，本注记只说明它在 32 根上的实际严格度，
  并解释为什么 "+3 局且 0 负" 依然判未过。后续工单若要检出 1–3 局的效应，需增加根数（分母），
  或改用单侧精确检验作为主判据并预先登记。
- **`dup4` 恒 0.00 是一个有用的锚点**：它说明"输入宽度本身"不是收益来源，
  也说明本任务在换规则上的真实上限远低于"接近教师"。

## 6　预算（全部入账）

| stage | 决策 | 局数 |
| --- | ---: | ---: |
| `main` | **50,801** | 704 |

阶段明细：9 次 64 局面板 **37,448**；`geometry_no_goal` 6,870；`geometry_full` 6,563；
等价性 420；接线审计 500。上限 120,000，余 69,199（**未动用，保留**）。

## 7　交付（工单要求的三份冻结学生与可恢复状态）

| 交付物 | 位置 | 身份 |
| --- | --- | --- |
| 候选学生 ×3（`history4` init 0/1/2） | `.tmp_v900_LONG_01_b/freeze/history4_{0,1,2}.pt` | 588,857 B，146,450 参数；`file_sha256` + `model_digest` + 4 段权重链 SHA 见 `freeze.json` |
| 主对照 ×3（`dup4`） | `.tmp_v900_LONG_01_b/freeze/dup4_{0,1,2}.pt` | 588,489 B |
| 基线 ×3（`base74`，逐位复现 b7） | `.tmp_v900_LONG_01_b/freeze/base74_{0,1,2}.pt` | 361,505 B |
| 可恢复训练状态 | `freeze.json` 的 `resume` 字段 | 优化器状态摘要、torch RNG 摘要、batch generator 状态摘要、最后完整结算点权重 SHA |
| 独立复验根 | `.tmp_v900_LONG_01_c2/dev_b_opened.json` | 已开一次；**不可再开** |

**完整复跑命令**（与工单 §「验收命令」同形，`$ticketNumber='01'`）：

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -m pytest -p no:cacheprovider --basetemp ".tmp_v900_LONG_01_a/pytest" -q "tests/test_v900_long01.py"
python -B "tools/rl/v900_long01.py" verify --config "configs/v900/long01/c2.json" --run-dir ".tmp_v900_LONG_01_c2"
# 逐批重跑（会重新记账，不要在同一 run-dir 重复）：
# python -B tools/rl/v900_long01.py run --config configs/v900/long01/a.json  --out .tmp_v900_LONG_01_a/long01_a.json  --run-dir .tmp_v900_LONG_01_a
# python -B tools/rl/v900_long01.py run --config configs/v900/long01/b.json  --out .tmp_v900_LONG_01_b/long01_b.json  --run-dir .tmp_v900_LONG_01_b
# python -B tools/rl/v900_long01.py run --config configs/v900/long01/c.json  --out .tmp_v900_LONG_01_c/long01_c.json  --run-dir .tmp_v900_LONG_01_c
# python -B tools/rl/v900_long01.py run --config configs/v900/long01/c2.json --out .tmp_v900_LONG_01_c2/long01_c2.json --run-dir .tmp_v900_LONG_01_c2
```

退出码：`pytest` 0（29 passed）、`verify` 0（证据完整，**能力门未通过**）。

## 8　尚缺与下一项

- **尚缺**：更大分母（≥ 128 根/族）或更长历史（8 帧）下的效应量估计；本单在 32 根上对 1–3 局的效应**分辨力不足**。
  这两项都属**新工单**，不在 LONG-01 已授权范围。
- **下一项已授权动作**：LONG-02（`window` 输出窗口 + 目标相对位置），
  预注册见 [`LONG_02_PREREG.md`](LONG_02_PREREG.md)。
