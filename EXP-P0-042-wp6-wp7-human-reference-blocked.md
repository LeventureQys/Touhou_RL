# EXP-P0-042 — WP6/WP7 human_reference 真实回放路径阻塞报告

- 日期：2026-11-08（America/Los_Angeles）
- Provider / model：DeepSeek / DeepSeek v4.1 flash
- 结论：**BLOCKED / FAIL-CLOSED**
- 允许范围：仅新增本报告；未修改第三方、游戏 EXE、依赖或既有 human-reference 实现；未删除、未提交。

## 目标与真实性门

WP6/WP7 需要解除 `human_reference` 缺失，且只能使用已构建 Linux TH08 harness 播放真实零售 `.rpy` 后取得逐面真实 gameplay frames、deaths、bombs。不能把 replay codec 的 `inputRecords` 或 `inputRecords` 减尾部记录推导为 gameplay frames，也不能从 `inputRecords` 捏造 death/bomb 成绩。

## 已核实的现成 autoplay 路径

现成可复制的路径是 `third_party/th08/scripts/capture-replay.py`，而不是仅读取 codec 的 `replay_file.py`：

```powershell
python third_party/th08/scripts/capture-replay.py --help
```

命令退出码：**0**。

帮助输出确认如下接口：

- `--replay REPLAY`：通过 Replay 菜单加载外部原版 1.00d replay；
- `--start-stage START_STAGE`：选择起始面；
- `--playback-mode {0,2}`：普通播放或零售内置快进；
- `--observer-backend {gdb,ptrace}`：GDB/ptrace 观测后端；
- `--timeout TIMEOUT`：有界运行期限。

WSL 只读存在性检查也已完成：

```powershell
wsl.exe sh -lc 'ls -l /root/Touhou_RL/third_party/th08-rl/build/rl/th08-modern /root/v400-data/game 2>&1; printf EXIT=%s\\n $?'
```

退出码：**0**。已构建 binary 存在，大小 **4,807,320 bytes**；`/root/v400-data/game` 存在并包含 `th08.dat`、`thbgm.dat` 等运行数据。

## 观测能力审计

`replay-external-observer.py` 的真实播放观测会：

- 在 playback calculation boundary 读取 replay manager frame；
- 输出 `rows.jsonl` 的逐 calculation-frame 状态；
- 输出 `complete.json`，其中包括 `stageFrames`、`endScores`、stage sequence 与 replay-tail 消耗校验；
- 读取若干 player/game-manager/global 状态字段，并可进行状态快照。

但该 observer **没有** per-stage 权威 `deaths` 或 `bombs_used` 计数/事件采集：源码中没有 death counter/reset 语义确认，也没有 bomb-use 事件 observer。其 `inputRecords` 只用于检查 replay 是否读过记录并验证零售尾部范围；这不是 gameplay frame 数，更不是 death/bomb 测量。

因此，即使 autoplay 成功，当前现成 observer 最多能提供真实 `stageFrames`/状态轨迹，不能满足 WP6/WP7 要求的完整 human reference。

## 既有零售采集证据

已有真实零售采集诊断记录（EXP-P0-037）显示：metadata/attestation 与 clock-ready 已建立，但首个 gameplay capture breakpoint 未命中，`rows.jsonl` 为 0 bytes，`complete.json` 缺失；外层有界运行以 **exit 124** 超时结束。该证据不能被改写为成功，也不能用空结果或 codec 长度填补 metrics。

## 阻塞条件

当前存在两个独立缺口：

1. 现成 observer 没有可审计的 per-stage death/bomb 权威观测；
2. 当前环境已有零售 Wine/ptrace 路径在首 playback boundary 前有界超时（exit 124、0 rows），不能进行无界重试。

在未提供同时满足以下条件的真实证据前，不能创建 `human_reference.json`：

- replay SHA-256 与冻结零售 EXE identity 绑定；
- 每面真实 gameplay calculation/terminal frame；
- 每面真实 death 事件或权威 counter 与 reset 语义；
- 每面真实 bomb-use 事件或权威 counter 与 reset 语义；
- stage boundaries 与 run completion 状态可复核。

## 收束

本实验**不产生 human reference，不修改现有实现，不把 inputRecords 当 gameplay/death/bomb 数据**。解除阻塞所需的最小后续动作是：在可运行且已授权的真实零售调试环境中，新增只读 death/bomb 观测并完成一份有界 replay capture；随后以原始 rows/events、EXE/replay/data hashes 和 completion 证据重跑验收。当前应保持 `human_reference` 缺失状态。
