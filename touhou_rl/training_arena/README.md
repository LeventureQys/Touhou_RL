# 原创弹幕训练场

训练场提供四类程序生成任务，每类有三档难度和两种生成规则。`train` 用于拟合，`holdout` 改变缺口运动、发射位置或目标节奏，用于独立测试。两个集合仍需按实验另行分配种子。模拟器无音频、无需游戏程序和素材。

| 任务 | 训练内容 | 成功条件 |
| --- | --- | --- |
| `gate` | 穿过横向移动的弹壁缺口 | 存活到本局自然结束 |
| `lure` | 诱导瞄准弹并改变行进方向 | 存活到本局自然结束 |
| `edge` | 从边缘避开横扫，返回场内 | 到达可见标记且存活到本局自然结束 |
| `window` | 躲避威胁并在目标开放时维持输出 | 输出达到配额且存活到本局自然结束。第一档有一次自动护盾 |

## 运行与重放

在仓库根执行。NumPy 驱动 CPU 参考版本，批量计算使用已有 PyTorch，保存预览需要 Pillow。先为本次实验准备唯一的输出目录，再运行下列 PowerShell 命令。

```powershell
$arenaOut = '.tmp_trl_long_arena_demo'
New-Item -ItemType Directory -Path $arenaOut -ErrorAction Stop
python -B -m touhou_rl.training_arena rollout --task gate --family holdout --level 2 --seed 42 --trace "$arenaOut/gate.json"
python -B -m touhou_rl.training_arena replay "$arenaOut/gate.json"
python -B -m touhou_rl.training_arena preview --seed 42 --frame 90 --out "$arenaOut/preview.png"
python -B -m touhou_rl.training_arena evaluate --episodes 12 --out "$arenaOut/difficulty.json"
```

重放按记录中的实际动作和关卡参数重新推进，逐决策验证状态、像素堆叠和事件摘要。历史版本改动场景生成或物理时，按对应源码版本重放。评估输出保留两个基线的逐种子终局，随机基线只选动作，几何基线读取特权状态用于诊断。

## 接入学习器

```python
from touhou_rl.training_arena import Arena, Task
from touhou_rl.training_arena.tensor import TensorArena

reference = Arena()
obs = reference.reset(42, Task("edge", difficulty=2))
start = reference.snapshot()
result = reference.step(3)
reference.restore(start)

batch = TensorArena(device="cuda")
obs = batch.reset([42, 43], [Task("gate"), Task("window", difficulty=2)])
result = batch.step([3, 12])
```

在 `reset` 或上次 `step` 返回的观测上选动作。一个动作最多推进两帧，首帧终止时第二帧不会推进。动作编号为 `focus * 9 + move`，方向依次为停留、北、东北、东、东南、南、西南、西、西北。像素观测包含 `play`（`uint8`，最近四个决策边界画面）、`hud`（计时、任务进度和护盾）与 `act_hist`（最近八个实际决策，`-1` 为起始填充）。批量版本多一个批次轴，返回的张量供只读使用。设 `pixels=False` 可用纯物理模式。

`get_events()` 返回最近一次决策的事件位。成功奖励 +1，死亡和自然结束未完成目标的奖励 −1，其余 0。外部帧上限产生 `truncated`，与自然结束分别计数；同帧碰撞优先于自然成功。批量已结束的环境保持冻结，直到调用 `reset`。快照包含确定性重建场景所需的种子与任务，以及全部可变状态，可在参考环境或对应批量接口上重放不同后续动作。特权控制器可读取坐标、速度和生成参数，像素模型只接收观测对象。

## 吞吐与回归

```powershell
python -B -m touhou_rl.training_arena bench --phase step --device cuda --batches 128 512 2048 --steps 64 --rounds 2
python -B -m touhou_rl.training_arena bench --phase train --device cuda --batches 128 512 2048 --steps 64 --rounds 2
$env:PYTHONPATH = (Get-Location).Path
python -B -m pytest -p no:cacheprovider --basetemp .tmp_trl_long_arena_pytest -q tests/test_trl_long_arena.py
```

`step` 只推进物理和裁判。 `train` 在循环内运行像素渲染、策略推理和小型 actor–critic 的实际反向更新。基准输出区分有效决策和冻结环境上的调用，并给出计入新关卡生成和 reset 的吞吐。该学习器用于测量计算链及更新开销。训练场的像素尺寸、时间栈和事件都是自身契约，迁移到 TH08 的表现需要用真实域配对评估。

### 研究端离线验收

2026-11-28，在 Windows、PyTorch 2.14.1+cu132 和 RTX 4070 SUPER 上执行上面的双轮基准。每轮对每路至多调度 64 个决策。下表含关卡生成与重置，仅统计发生在活跃环境上的决策，单位为决策/秒。

| 并行环境数 | 纯物理与裁判 | 像素渲染、推理和反向更新 |
| --- | ---: | ---: |
| 128 | 14,963 | 5,719 |
| 512 | 43,680 | 22,892 |
| 2,048 | 87,987 | 51,624 |

按 `--episodes 12` 评估两种生成规则、三档难度和两条基线，共 576 局。随机控制为 0/288。下表是几何控制每档在 12 个固定种子中的成功数。当前几何控制在穿缺口任务已达满格，追踪和贴边留出任务仍有明显难度差。该表用于课程诊断。

| 任务 | train，档位 1 / 2 / 3 | holdout，档位 1 / 2 / 3 |
| --- | --- | --- |
| 穿缺口 | 12 / 12 / 12 | 12 / 12 / 12 |
| 诱导追踪 | 11 / 6 / 3 | 11 / 6 / 2 |
| 贴边脱困 | 12 / 12 / 12 | 12 / 8 / 6 |
| 输出窗口 | 12 / 11 / 12 | 12 / 9 / 9 |

## 连续开局至首次遭遇

`ApproachTask` 将侧向扫弹、下降缺口和追踪弹接成一局。短、中、完整课程分别为 640、1,472、2,936 帧。每局从帧 0 开始，段间保留当前坐标、动作历史和在场弹体。跨过两处段界产生 `SECTOR`。存活到终点时同时产生 `SUCCESS` 和 `ENCOUNTER`，同帧撞弹优先判失败。完整任务使用项目首次遭遇的时长目标，画面和弹幕规则均为原创。

两套训练生成规则为 `train`、`holdout`，`crosswind` 留作整族复验。视觉输入沿用四帧画面、画面 HUD 和已执行动作历史。赛道引导标记可在画面中看到，场景身份、时间表与弹体状态可供教师和裁判。CPU 与批量 CUDA 路径支持相同的任务、事件与快照。

```powershell
python -B -m touhou_rl.training_arena approach --horizon full --family crosswind --seed 107000 --trace .tmp_example_approach.json
python -B -m touhou_rl.training_arena replay .tmp_example_approach.json
```

训练入口为 `tools/rl/v900_approach_train.py`。它在相同的示范和策略样本预算下比较既有视觉权重和随机初始化，并分别记录 BC、短程 PPO、中程 PPO、完整 PPO 与自然开局终局结果。跨过首次遭遇即完成本任务。
