# Normal 4B 路由训练与开发筛选

2026-12-10，北京时间。本机实测。训练所得路由在 16 根留出上为 **8/16**，冻结 Phi 为 **9/16**。留出表现较好的固定 BombCost 4B 策略进入正式开发，得到 **20/32**，同根 Phi 基线为 **26/32**。未达到 30/32 开发门，保留冻结 Phi 为基线。

## 本轮训练

上一轮的小步长 PPO 和危险窗口 AWR 未能保持固定开发成绩。本轮冻结 Phi 和两个已训练控制器，只拟合 4B 切换判断。每根从自然开局跑三臂，一直推进到原生终局。路由在三个控制器第一次提出不同物理按键时做一次选择，在余下的 4B 持续使用所选控制器，随后交回 Phi。

使用训练池 32064–32095 共 **32 根、96 局、6,108,177 次动作复算**。所有 32 根都核对了第一次分歧前的共同观测和物理按键，22 根有整局胜负差异。拟合读取决策当时的站位、危险物、生命、Bomb、火力和三臂移动余量。用配对终局差为监督，沿用 Phi 可赢时切换失败的代价设为 1.5，岭回归及阈值只根据训练根的留一结果选择。训练误差为 0.575，常数预测误差为 0.723。训练调参用留一通关为 23/32，Phi 为 22/32。三臂并集事后上限为 29/32，用于衡量分支覆盖。

导出的 TorchScript 评分器 SHA-256 为 `86df971a1b9216fcbb5d52091a9c8e4c2e6d62161e8d79716389afab70bba6c3`。部署同时依赖冻结 Phi、两个控制器以及 `scripts/online_route.py` 的单局路由状态。先冻结评分器及阈值，再运行留出。

## 两级筛选

留出 32144–32159 全部来自训练池，整根划分。48 次固定臂完整运行审计了 3,038,418 次决策。另有 16 次学习路由自然开局及独立原生重放，共 1,009,643 次决策。每条路由的实际 522 维观测、逐决策输入和原生终局均与独立运行的所选固定臂对齐。

| 16 根留出 | 完整通关 | 救回 | 回退 | 净变化 |
| --- | ---: | ---: | ---: | ---: |
| 冻结 Phi | 9/16 | 0 | 0 | +0 |
| 4B 用 PPO 候选 | 5/16 | 1 | 5 | -4 |
| 4B 用 BombCost 候选 | 11/16 | 3 | 1 | +2 |
| 训练所得路由 | 8/16 | 0 | 1 | -1 |

训练路由在 32144、32151、32152、32153 选择了替代控制器，32152 回退。固定 BombCost 4B 满足本轮预先冻结的筛选条件（净救回至少 2 且原胜回退至多 1），因此用同一二进制、同一 TorchScript 文件自然开局跑固定开发 32 根。开发动作与奖励复算共 2,044,058 次。救回根为 35111、35118、35121。回退根为 35000、35005、35007、35103、35105、35107、35114、35117、35120。固定候选 SHA-256 为 `3cd0e4394618a045d7828da426dddc262ebae213ccc2a49bff193714833ae1d8`。最终面板登记仍只有既有退役面板 `panel-000.json`。

## 并行配对诊断

- 已曝光训练根 40200–40215 四臂共有 16 根。Phi 9/16，只在 4B 用 PPO 12/16，只在 5 和 6B 用 PPO 8/16，完整 PPO 候选 12/16。本次新增自然开局 32 局，复用纯策略 32 条记录。另独立原生批量重放新增两臂及 Phi 共 48 局，6,126,142 帧，终局状态一致。
- 定向的 8 根上，Phi 和整段 4B 干预均为 4/8。首次差异后只用 PPO 两帧或 256 帧，两臂均为 5/8，各救回 2 局、回退 1 局，救回对象部分不同。16 局均从零重放并逐项核验 576 维观测和实际输入。定向样本用于定位短干预与整段干预的作用。

## 运行证据

WSL2 `Ubuntu-24.04`，主机 `SK-20260808QLUM`，HEAD `67a727900846dc640cb9e79a4dd8d36b4e9cbe26`。使用 16 个可用逻辑核、31 GiB 内存和 PyTorch 2.14.1 CPU。留出阶段两组各 6 个工作进程，同一时刻实测 24 个无渲染实例。RTX 5080 在检查时被现有任务持续占用。冻结引擎、权重、数据、参考绘制版、登记及迁移源码共校验 24 项。当前检出与迁移冻结快照有四个源码摘要差异，按 `preflight.json` 记录当前实际身份。用活跃入口重现 35000 的 135,808 帧历史胜局，动作、掩码、522 维观测和原生结局逐项相同。

启动短跑脚本首轮把静音回执的非音频字段也纳入全零断言，初始包装器退出 1。按项目要求重查四个音频字段后退出 0，原生短跑为 256 帧、128 决策。完整清点 242 条新原生 episode 记录和 322 份私有 60 字节配置，`musicMode`、`playSounds`、`musicVolume`、`sfxVolume` 全零。所有启动器设 `SDL_AUDIODRIVER=dummy`。完整通关逐局复核路线 1→2→3→4B→5→6B、原生 `cleared=1`、Ending 9、无练习和续关。旧 WP05 仍暂停。

运行根目录为 `/root/Touhou_RL/.tmp_normal_20261210_stage4b`。下表的命令参数、日志和退出码均保存在同一目录。完整文件摘要见 `files.sha256`，软件和资产身份见 `preflight.json`。

| 步骤 | 实际入口或归档脚本 | 退出码 | 主要回执 |
| --- | --- | ---: | --- |
| 冻结资产、短跑与历史 Phi 整局 | `scripts/bootstrap.sh`、`scripts/replicate.sh verify`、`scripts/known_phi_parity.sh` | 0（四字段重查及整局） | `preflight.json`、`known-phi-parity/parity.json` |
| 16 根交叉与批量重放 | `scripts/replicate.sh replicate a/b`、`scripts/cross_replay.py` | 0 | `replication-a/verification.json`、`replication-b/verification.json`、`cross-native-replay/verification.json` |
| 配对训练采样 | `scripts/collect4b.py fit 5 2` | 0 | `fit/plan.json`、`fit/verification.json` |
| 评分器拟合与导出 | `scripts/fit_route.py` | 0 | `fit-router/frozen.json`、`fit-router/training.json` |
| 固定臂、学习路由与比较 | `scripts/collect4b.py screen 6 3`、`scripts/online_route.py screen 6`、`scripts/online_route.py compare` | 0 | `screen-comparison.json` |
| 正式开发 | `scripts/dev_stage4b.py` | 0 | `development/plan.json`、`development/verification.json` |
| 总回执和原生检查 | `scripts/receipt.py`、`scripts/finalize_evidence.py` | 0 | `receipt.json`、`integrity.json` |
