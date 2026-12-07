# 无渲染逻辑模拟器

接手当前 Normal 整局训练或迁移到另一台设备时，先按[训练迁移与 Agent 交接](../../Document/ResearchRoute/TRAINING_HOST_HANDOFF.md)核对冻结引擎、编码器与策略。下文的第一关示例使用历史基础构建。

运行时直接加载本机游戏数据，使用引擎的敌机、弹幕脚本、碰撞、射击、Bomb、掉落及资源逻辑。每个实例是独立进程。运算路径省略绘制链，使用空图形设备。当前运行平台为 Linux x86-64，也可在本机 WSL 中运行。

可执行文件位于 `.tmp_v903_simulator_release_20261129/bin/th08-sim`。发布目录包含许可证、完整源码快照和构建身份。游戏数据由调用者通过 `--game` 指定。程序需要本机 Linux 运行库及现有的 `th08.dat`、`thbgm.dat`。

## 直接试运行

在 WSL 的项目根执行。每次选择新的输出目录。

```bash
/root/v400-venv/bin/python -B tools/simulator/run.py \
  --binary .tmp_v903_simulator_release_20261129/bin/th08-sim \
  --game /root/v400-data/game \
  --out .tmp_logic_example \
  --seeds 23011 23012 23013 23014 23015 23016 23017 23018 \
  --decisions 512 --frames-per-decision 2
```

该示例固定发送射击键，展示环境推进和真实状态回传。输出为逐决策状态、哈希及运行时间。

## 训练调用

```python
from touhou_rl.training_arena.logic import LogicVector
from touhou_rl.v400.gym.actions import cand_to_mask

with LogicVector(binary, game_data, new_run_directory, count=8) as env:
    states = env.reset([1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007])
    masks = [cand_to_mask(9, 0)] * 8
    transitions = env.step(masks, frames=2)
    states = [state for state, info in transitions]
```

`step` 使用共享内存和 Linux futex。先向全部实例发布动作，再等待状态，计算可以并行。状态为原引擎的 25 项跟踪字段，包括位置、关卡、生命、Bomb、火力、得分与随机数状态。这些属于训练时的特权输入。调用 `env.envs[i].hazards()` 可以读取该实例的完整弹体、激光和敌机导出。

`LogicEnv.sequence(masks)` 接收一维逐帧按键数组，使用 C++ 循环推进并返回每帧哈希，适合轨迹重放与分支验算。`LogicVector.sequences` 将多条轨迹分派给各实例。

每帧按键使用现有游戏的位掩码。调用者负责动作、射击边沿和 Bomb 时机。`info["stage_clear"]` 标识关卡索引变化，`info["terminated"]` 标识引擎退出或真实 game-over 标志。重复 reset 会启动新进程。输出目录中的游戏副本使用静音二进制配置，进程明确设置 `SDL_AUDIODRIVER=dummy`。

初始化默认接受实际内部 `gameplay_frame=2` 的起点。原引擎的异步关卡准备偶尔会多走一帧；接口会记录该次回复和完整状态，关闭该实例后重新启动，最多八次。记录在每个运行目录的 `reset_attempts.jsonl`，不会改写内部帧或物理状态来匹配哈希。诊断原始初始化时可显式使用 `LogicEnv(..., entry_gameplay_frame=None)`；使用这种原始模式的轨迹必须另记起始状态，不能与默认轨迹混为同一起点。

## 已训练状态策略

当前最终目标为稳定通过 Normal 主线：同一冻结策略在两批新种子上至少61/64、每批至少30/32。早期4/20及两轮PPO结果见 `Document/Update/Alpha/v9.0.0/NORMAL_CAMPAIGN_2026_11_30.md`；后续开发7/8的候选在首个最终面板实测19/25，因6次失败已不可能达标，面板退役，目标未完成。最新训练与证据见 `Document/Update/Alpha/v9.0.0/NORMAL_STABILITY_2026_11_30.md`。整局基础 `.tmp_v920_campaign_runtime_20261130/headless/th08-sim` 对跨关加载线程作协作调度以消除观测时点漂移，保留游戏正常资源和物理更新。完整成功必须读取原生最终通关标志，第一关索引变化只能表示通过第一关。

```bash
/root/v400-venv/bin/python -B tools/rl/v935_normal_policy.py \
  --config configs/normal/campaign_temporal.json --game /root/v400-data/game \
  --out .tmp_normal_campaign_example --seeds 31000 31001 --workers 2
```

该模型按当前状态的几何风险特征输出动作，推理不调用原生未来分支。当前存在完整成功，成功率仍低。以下为此前第一关模型和历史入口。

当前补救网络及冻结评测见 `Document/Update/Alpha/v9.0.0/LOGIC_CONTINUATION_2026_11_30.md`。模型使用 160 项真实状态与危险物特征，每四帧输出 72 种按键组合。移动、射击和 Bomb 都由网络给出。`.pt` 权重与 `.ts` 导出均由 `tools.rl.v904_logic_learning.load_policy` 加载；训练与评测文件中的 `selected_sha256` 用于校验选中权重。

```bash
/root/v400-venv/bin/python -B tools/rl/v904_logic_learning.py eval \
  --binary .tmp_v903_simulator_release_20261129/bin/th08-sim \
  --game /root/v400-data/game \
  --source .tmp_v908_rescue_confirmation_20261130 \
  --out .tmp_logic_policy_example --seeds 27000 27001 --workers 2
```

这类模型使用逻辑状态，不代表视觉模型成绩。程序的过关判断以实际关卡索引变化为准，结束判断必须同时处理原生 `exit` 与 `game_over`，不能只检查进程是否退出。

## 构建

```bash
/root/v400-venv/bin/python -B tools/simulator/build.py \
  --source /root/Touhou_RL/third_party/th08-rl \
  --out /root/my-logic-simulator --skip-draw --jobs 8
```

构建器在新目录建立源码快照，加入批量和共享内存命令，然后生成 `build/th08-sim`。`--optimize` 可以建立额外的编译优化候选，需另跑一致性验证。发布版本保留原核心编译选项。

## 验证范围

第一关 Normal 的四条真实轨迹共 46,919 帧，逐帧 25 字段哈希、89 次完整危险物导出及最终状态均与固定 `rl_v3` 引擎吻合。其中三条过关、一条游戏结束。三条轨迹分别推进至第 4,096 帧后，另核对了 1,536 次在线决策。不同种子和不同动作的四实例隔离测试共 1,024 次决策。40 实例压力测试共 485,560 帧。

8 实例完整轨迹批量计算实测约 100,662 帧/秒，包含启动时约 52,131 帧/秒。共享内存在线一帧交互约 30,159 帧/秒。发布包另测八个不同种子、每次两帧并回传状态，约 57,012 帧/秒。上述时间包含接口开销，模型推理需另外计时。

这些验证对应本机固定引擎和已测输入。原版零售二进制的全面等价、所有种子与所有操作组合尚待验证。详细证据见 `Document/Update/Alpha/v9.0.0/LOGIC_SIMULATOR_2026_11_29.md`。


## 持久数值观测接口（Normal状态策略）

`FastLogicEnv`继承`LogicEnv`的私有静音数据、自然重置和环境清理，只用于带原生394维只读编码器的新构建。新API不改变既有`LogicEnv`、SIMSHM操作1/2或游戏物理。发布副本`.tmp_v988_native_release_20261130/optimized/th08-sim`，SHA `0ad87e11706e5424d1a0363d6b4cf631422e19e3c44004fcdd02be7db7ab2634`；原WSL构建`/root/v988_native_features_optimized_20261130/build/th08-sim`。

```python
from touhou_rl.training_arena.fast_logic import FastLogicEnv
from tools.rl.v904_logic_learning import Recipe, action_mask

recipe = Recipe(horizon=16, margin=4., aim=.04, target_y=368., bomb_margin=-2.)
with FastLogicEnv(binary, game_data, new_run_directory) as env:
    state = env.reset(32000)
    state, observation, reply = env.observe(previous=2, cooldown=0, recipe=recipe)
    action = int(policy(observation))
    state, observation, cooldown, info, status = env.fast_step(action, action_mask(action), 0, recipe)
```

`observe`不推进游戏；`fast_step`返回推进后的当前观测、冷却和原生状态。观测包含当前危险物、候选运动风险和从过去两帧估计的激光运动，不查询原生未来。多实例可以先逐一调用`submit_fast_step`再统一`receive_fast_step`，共享通道持续存在。394维口径专用于一帧输入延迟及ECL激光观测的Normal策略，不能任意混用其他宽度模型。

`tools/rl/v985_fast_campaign.py`执行批量推理及完整自然开局轨迹采集。`tools/rl/v989_diverse_normal_ppo.py`通过独立完整重放门后运行新种子PPO；开发集是开发证据，最终64种子另分配。早期编码器的单精度排序、无符号生命哨兵差异及修正均保留，不能拿早期失败记录宣称全部数值一致。当前两条完整输入的133248次决策动作和2帧25字段哈希一致；基础维最大误差5.96e-8，风险维约1.63e-6。此有限验证不证明所有状态数值逐位相同，也不证明95%通关。

重建到新路径：

```bash
/root/v400-venv/bin/python -B tools/simulator/build_custom.py \
  --release .tmp_v920_campaign_runtime_20261130 --out /root/new-native-observation \
  --native-features --optimize-features --jobs 6
```

优化标志只作用于新增只读特征编码文件。游戏物理沿用固定基础的编译选项；换版本须重跑观测、动作、原生状态和整局验收。
