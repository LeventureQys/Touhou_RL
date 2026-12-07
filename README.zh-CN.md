<div align="center">

<p><a href="readme.md" lang="en">English</a> · <strong>简体中文</strong></p>

<sub>東方永夜抄　～　Imperishable Night.</sub>

<h1>☾　Touhou_RL</h1>

<p><strong>让一个神经网络操纵灵梦与紫，从第一关打到永夜的尽头。</strong></p>

<p>
  <a href="#当前进度">通关成绩</a>　·　<a href="#策略怎样打完一局">策略与引擎</a>　·　<a href="#从这里开始">上手指南</a>　·　<a href="Document/Research/从第一帧到完整通关.md">图解手记</a>
</p>

</div>

[![同一局 Normal 通关录像的六张实机画面，按时间从左上到右下排列，路线为 1、2、3、4B、5、6B](Document/Research/figures/normal-six-stages.jpg)](Document/Research/从第一帧到完整通关.md)

<p align="center"><sub>训练种子 40226 的一局完整回放。从 02:00 第一关的萤火，到 30:40 辉夜的弹幕。中间五次转场，生命、火力和 Bomb 一路带到最后。</sub></p>

Touhou_RL 在《东方永夜抄》（TH08）的真实关卡逻辑里训练状态策略。引擎推进敌机、弹幕和碰撞，网络根据眼前的局面决定往哪走、何时低速、何时射击或放 Bomb。它已经能从自然开局打完六关。**换一批开局，同一份冻结权重还能赢多少局？** 这是项目当前要回答的问题。

## 当前进度

截至 **2026-12-06**，仓库记录的正式开发最好成绩为 **26/32**。表中的每一胜都要求走完 team 0 的 Normal 主线 **1 → 2 → 3 → 4B → 5 → 6B**。

| 评测阶段 | 整局通关数 | 验收口径 |
| :-- | :-- | :-- |
| **保留基准 Phi** | **26 / 32** | 在固定开发种子上自然开局，逐局核对动作与原生终局。这批种子已用于比较候选。 |
| **开发资格** | **至少 30 / 32** | 冻结候选打完同一开发组，通过实际控制与重放审计，才能分配新的最终种子。 |
| **最终验收** | **至少 61 / 64** | 同一策略打两批各 32 个全新种子，每批至少 30 胜，另取两条完整输入与绘制参考逐帧核验。 |

每局从初始资源出发，关间连续推进。成功须同时满足完整路线、原生 `gameCleared=1`、Supervisor Ending 状态 `9`、练习标志 `0` 和 `numRetries=0`。此前一次最终评测打到第 25 局时为 19 胜，分配的 64 个种子已全部退役。**稳定通关目标仍在进行中。** [正式开发记录](Document/Update/Alpha/v9.0.0/2026-12-02_Normal稳定通关复盘/EXECUTION_25.md) · [开发种子划分](configs/normal/stability_expanded_protocol.json) · [最终验收协议](configs/normal/stability_protocol.json)

### 第五关的一次改键，留给第六关什么？

12 月 6 日的训练侧对照里，基准策略在种子 `32102` 上落败。研究者让它在第五关第 **98,451** 帧按另一组方向键，再交还原策略。两条路线进入 6B 时都剩 **3 条库存生命**，改向后却多带了 **2 枚 Bomb**，火力从 **128** 变为 **122**。这一次打到了通关结局。

同一实验覆盖四个留出的训练种子。原策略赢 **2/4**，固定改向赢 **3/4**。学出来的策略在四局里都选择沿用原动作，也只赢 **2/4**。接下来要学的是在哪些局面值得改键，同时保住原本能赢的局。三个策略共 12 局，各有一次独立原生重放。 [12 月 6 日实验记录 · §203](ASSET_SYNC.md#203-norm-l01-a-第-5-关首动作配对2026-12-06)

终关的对照则展示了另一个难点。在种子 `36440` 的 6B 阶段 67，低速右移 8 帧让首次死亡比基准晚了 140 帧，整局依旧失败。这组对照把控制交还同一份策略，继续打到游戏给出结局，才看出了短期避弹与整局胜负的差距。 [终关配对重放 · §206](ASSET_SYNC.md#206-norm-l02-阶段-67-接力原胜保护对照2026-12-06)

## 策略怎样打完一局

![一次决策的示意图。策略观察来弹、选择低速左移，引擎推进后再交回新的玩家与弹体位置](Document/Research/figures/one-control-step.png)

- **观察与操作。** 当前 Normal 实验使用数值状态。策略读取玩家位置、自然资源和弹体等危险物信息，输出游戏按键。训练时，教师可以从同一局面试走多条路线。正式评测时，学生在线选动作，只使用截至当前决策可得的信息。
- **关卡推进。** 每个 `th08-sim` 进程运行一份独立的真实关卡逻辑，训练时省去画面绘制。`LogicEnv.step` 接收按键并返回状态，`LogicVector` 通过共享内存并行推进多局。整局实验用派生环境 `CampaignLogicEnv` 接续各关，同一局里生命、Bomb 和火力按游戏规则增减。
- **重放与复核。** 保存实际按键后，可以从相同开局逐帧重放。项目用 `sequence` / `sequences` 检查轨迹分歧，也将完整输入送入同调度的绘制参考版本核对状态。上方六关截图就来自一条留存的通关轨迹。 [模拟器接口](tools/simulator/README.md) · [整局一致性报告](Document/Update/Alpha/v9.0.0/NORMAL_CAMPAIGN_2026_11_30.md) · [演示轨迹记录 · §200](ASSET_SYNC.md#200-静音-normal-通关演示与本地回放)

## 从这里开始

**想把训练迁移到另一台机器**，从迁移与 Agent 交接指南开始。指南列出要单独带走的资产、首次自检命令、Phi 基线复跑和首个训练工单。 [训练迁移与 Agent 交接](Document/ResearchRoute/TRAINING_HOST_HANDOFF.md)

**想读懂实验**，从配图手记开始。它从一帧里怎样选择左右移动讲起，再追踪为什么一个能过第一关的模型会在连续六关时耗尽资源。 [《从第一帧到完整通关》](Document/Research/从第一帧到完整通关.md)

**想在自己的检出里跑一个检查**，在装有 Python、NumPy 和 pytest 的 Windows 环境中，从仓库根目录执行下列 PowerShell 命令。这个测试会模拟多个候选同时申请最终种子，检查它们领到不同的种子，并核对历史登记完好。测试数据在临时目录生成。

```powershell
$env:PYTHONPATH = (Get-Location).Path
$testDir = Join-Path ([System.IO.Path]::GetTempPath()) ('touhou-readme-' + [guid]::NewGuid())
python -m pytest -p no:cacheprovider --basetemp $testDir -q tests/test_stability_panels.py
```

**想在训练端运行真实关卡**，需要 Linux x86-64 或 WSL、与实验匹配的 `th08-sim`、本机游戏数据 `th08.dat` / `thbgm.dat`。复跑策略还需要对应的编码器与 checkpoint。引擎、游戏数据、权重和运行目录均保存在训练端。每个实例启动前写入并检查私有的 60 字节静音 `th08.cfg`，确认四个音频字段为零，显式设置 `SDL_AUDIODRIVER=dummy`，启动后再核验。 [运行与构建说明](tools/simulator/README.md) · [资产与 SHA 索引](ASSET_SYNC.md) · [静音与协作规则](AGENTS.md)

### 文档索引

| 想了解什么 | 从哪里读 |
| :-- | :-- |
| 如何把一个按键送进引擎，拿回下一帧状态 | [基础环境实现](touhou_rl/training_arena/logic.py) · [整局环境实现](touhou_rl/training_arena/campaign_logic.py) |
| 从像素学生、教师示范到状态策略，研究路线怎样演变 | [图解手记](Document/Research/从第一帧到完整通关.md) · [早期研究路线复盘](Document/ResearchRoute/README.md) |
| 哪些训练改动救回了败局，又让哪些胜局回退 | [Normal 稳定性训练记录](Document/Update/Alpha/v9.0.0/NORMAL_STABILITY_2026_11_30.md) · [12 月 4 日进度存档](Document/Update/Alpha/v9.0.0/PROJECT_ARCHIVE_2026_12_04.md) · [稳定通关开发指南](Document/ResearchRoute/NORMAL_STABILITY_DEVELOPMENT_GUIDE_2026_12_05.md) |
| 怎样核查一份冻结策略的整局成绩 | [原生验收入口](tools/rl/v1010_native_acceptance.py) · [最终种子协议](configs/normal/stability_protocol.json) |

---

东方 Project、《东方永夜抄》及相关角色和游戏素材归 ZUN／上海爱丽丝幻乐团所有。游戏数据由使用者在本机提供，引擎及第三方依赖的许可见相应源码与发布包。
