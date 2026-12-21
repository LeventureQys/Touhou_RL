# Lunatic 首次完整通关

2026-12-10，北京时间。本机 `SK-20260808QLUM` 的 Ubuntu 24.04 WSL2 在提交 `67a727900846dc640cb9e79a4dd8d36b4e9cbe26` 上完成迁移训练。起点是 Normal 固定开发面板 **26/32** 的冻结 Phi。沿用 522 维原生观测、team 0 和每两帧一次的在线决策，难度设为 Lunatic。

## 通关证据

种子 **61022** 从自然开局携带 2 条库存生命、3 枚 Bomb、0 火力出发。生命周期内走完 **1 → 2 → 3 → 4B → 5 → 6B**，关间资源由引擎自然继承。第 **138,012** 帧的原生结果为 `difficulty=3`、`gameCleared=1`、Supervisor Ending `9`、`practice=0`、`numRetries=0`。该种子用于训练选型，随后以同一冻结设置从第一关在线复验。

| 进入关卡 | 累计帧 | 库存生命 | Bomb | 火力 | 累计点道具 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 2 | 3 | 0 | 0 |
| 2 | 15,300 | 2 | 2 | 76 | 41 |
| 3 | 33,540 | 2 | 1 | 128 | 161 |
| 4B | 54,276 | 3 | 1 | 128 | 437 |
| 5 | 79,140 | 2 | 1 | 122 | 726 |
| 6B | 103,716 | 2 | 1 | 128 | 864 |

独立同决策节拍重放匹配全部 **69,006** 次状态哈希。无渲染构建与绘制参考另外逐帧比对，**138,012** 帧全部一致。完整在线与重放退出码均为 `0`。所有实例使用私有静音配置及 `SDL_AUDIODRIVER=dummy`，四项音频字段均为零。首次全长重放在不同捕获节拍间直接比较了阶段相对 RNG 计数，触发断言。最终回执使用同节拍核对在线状态，两个构建之间使用逐帧核对。

## 全新种子复验

冻结同一策略后，分两批从自然开局评估 16 个新种子。两批均退出 `0`，14 局抵达 6B，**2/16 完整无续关通关**。

| 种子范围 | 抵达 6B | 完整通关 |
| --- | ---: | ---: |
| 61024–61031 | 6/8 | 0/8 |
| 61032–61039 | 8/8 | 2/8 |

新种子 **61035** 和 **61036** 分别在 **138,204** 和 **139,644** 帧通关。两局都核对了完整路线、`difficulty=3`、`gameCleared=1`、Ending `9`、练习标志 `0` 和续关数 `0`。两条输入独立重放均退出 `0`，同节拍匹配全部 **138,924** 次决策，两个构建逐帧匹配 **277,848** 帧。原始结果保存在 WSL 的 `.tmp_lunatic_20261210_fresh01/`。本轮实测达成至少一次通关的目标，新种子成绩为 2/16。

## 训练记录

| 训练步骤 | 原生结果 |
| --- | --- |
| 冻结 Phi 直接迁移，61000–61007 | 8 局均通过第一关，2 局抵达 4B，0 局通关。 |
| 在 61008–61015 采样，更新神经策略后用同一开发对照复跑 | 95,331 条选中决策、256 次 actor 更新，所得模型在 61000–61007 中 3 局抵达 4B，0 局通关。 |
| 使用实时道具位置与避弹风险调整决策 | 多个自然开局进入 6B。训练种子 61022 入场时携带 2 条库存生命、1 枚 Bomb 和 128 火力。 |
| 用真实输入重放前缀，比较终关运动设置 | 核对入场资源、原生状态和全部 522 维观测后测试终关。`medium` 设定在 4 条训练前缀中通过 1 条，随后由整局在线复验确认。 |

首通策略以冻结 Phi 为基础。在当前动作评分中加入避弹余量，根据可见道具位置收集点道具，并在 6B 风险升高时用当前弹体的位置与速度评估两段移动。策略在所有阶段读取本次运行的可用观测，整局由原生引擎判定结局。

## 复跑命令

在 WSL 的 `/root/Touhou_RL` 执行。输出路径使用新目录。

```bash
export SDL_AUDIODRIVER=dummy OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python=/root/v400-mig-norm02-cpu-venv/bin/python
binary=.tmp_v1004_phase_release_20261130/th08-sim
game=/root/v400-data/game
checkpoint=.tmp_lunatic_20261210_risk01/candidates-r01/clearance/policy.ts
out=$(mktemp -d .tmp_lunatic_reproduce_XXXXXXXX)
"$python" -B -m tools.rl.lunatic_campaign collect \
  --binary "$binary" --game "$game" --checkpoint "$checkpoint" \
  --purpose evaluation --items poc-short --motion medium --seeds 61022 --out "$out/online"
"$python" -B -m tools.rl.lunatic_campaign replay \
  --binary "$binary" --reference .tmp_v920_campaign_runtime_20261130/draw_reference/th08-sim \
  --game "$game" --episode "$out/online/seed-61022" --out "$out/replay"
```

首通原始轨迹、运行计划和复核文件在 WSL 的 `.tmp_lunatic_20261210_first_clear01/`。引擎、模型、运行产物及回执的具体身份见 [本机资产索引](../../../../ASSET_SYNC.md) 和 [SHA-256 台账](../../../../ASSET_SYNC.sha256)。
