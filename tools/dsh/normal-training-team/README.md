# Normal 训练团队（DSH 自定义模式）

DeepSeek Harness 的可复用 agent preset 组合包，按
[`Document/ResearchRoute/NORMAL_STABILITY_LLM_HANDOFF_2026_12_09.md`](../../../Document/ResearchRoute/NORMAL_STABILITY_LLM_HANDOFF_2026_12_09.md)
§7 设计。用于 `E:\Github\Touhou_RL` 的 Normal 稳定通关研发。

## 三个预设

| 预设 id | 显示名 | 角色 |
| --- | --- | --- |
| `normal-training-lead` | Normal 训练团队 | 主 Agent，用户唯一对话对象 |
| `normal-training-implementer` | Normal 训练实现者 | 实现 SubAgent，由主 Agent 派发 |
| `normal-training-reviewer` | Normal 训练复核者 | 复核 SubAgent，由主 Agent 派发 |

主预设挂载的工具：文件读写/搜索、PowerShell（Windows）或 Bash（非 Windows）、后台作业、
todo、goal、用户提问、`subagent` 派发、`send_message`/`list_agents`/`wait_agent`/`interrupt_agent`、
压缩与工具结果裁剪。子预设只有实现/复核所需的文件、搜索、shell 和压缩工具，**没有**派发工具。

## 委派规则

- 主 Agent 只通过一个 `subagent` 工具派发，`agent_preset` 二选一：
  `normal-training-implementer` 或 `normal-training-reviewer`。
- `maxDepth: 1`：子 Agent 不能再派发，委派深度只有一层。
- 「最多同时两个子 Agent」是角色纪律，写在主 Agent persona 里；Host 的并发池上限由
  **设置 → 子代理 → 限制**（`maxActiveSubagents`）统一决定，本模式不修改它。
- 子 Agent 固定路由 `deepseek-official/deepseek-flash`（DeepSeek-V4.1-Flash），
  推理强度 `max`；主 Agent 使用会话当前选择的模型。新会话请确认模型选择为
  DeepSeek-V4.1-Flash。

## 安装 / 重装

用 DSH 的 `plugin_manager` 安装本目录（绝对路径）：

- `action: install_bundle`，`target: E:\Github\Touhou_RL\tools\dsh\normal-team 目录`。

安装会写入当前 profile（`%DSH_HOME%\profiles\desktop`），对之后新建的会话生效，
重启后仍然存在。本补丁只 `insert` 三个预设行，不覆盖 `standard` / `ptc` / `minimal` /
`cordis`，也不改 `agent-default-model` 的默认模型设置。

修改本目录的 `cordis.patch.yml` 后需要重新安装一次，并在**新会话**中验证；
已打开的会话保留创建时的组合。

## 使用

- 新任务（New Task）页面 → 打开模式选择器 → 选「Normal 训练团队」→ 发送口令。
- 日常启动/接班口令见工单 §7.2（「接管 Normal 训练。……」）。
- 模式自检口令：「自检 Normal 团队」——只跑两条只读任务，不启动游戏。

### 自检的两条只读任务

1. 实现者：定位 CPU PPO 更新函数

   ```text
   rg -n "^def update\(" tools/rl/v942_stable_normal_ppo.py
   ```

   本机 Windows PATH 没有 `rg` 时，用等价命令（DSH 的 grep 工具、`Select-String` 或
   Python）复核，并在回执里说明差异。

2. 复核者：独立读出开发与最终门槛

   ```powershell
   Get-Content -Raw -Encoding utf8 configs/normal/phase_masked_development.json,configs/normal/stability_protocol.json
   ```

   开发资格 30/32；最终 A ≥30/32、B ≥30/32、A+B ≥61/64。

本次自检的游戏局数为零；任何真实训练由「接管 Normal 训练」口令触发。
