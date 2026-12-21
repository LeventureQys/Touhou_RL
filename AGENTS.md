# AGENTS.md — 本项目的协作规则

适用于在 Touhou_RL 当前本地检出及本机 Windows、WSL 环境中工作的代理。

> **文件名必须是 `AGENTS.md`**。DSH 的 `dsh-agent-instructions` 默认只加载
> `AGENTS.md` 与 `CLAUDE.md`（`DEFAULT_INSTRUCTION_FILE_CANDIDATES`），
> 加载链为「项目根 → 会话工作目录」，用户全局文件为 `~/.dsh/AGENTS.md`，
> `AGENTS.local.md` / `CLAUDE.local.md` 作本地叠加层。
> **`AGENT.md`（单数）不会被加载**，不要把本文件改回该名字。

> **全局硬约束，先读 §9：不管在做什么任务，游戏音频必须始终关闭。**

> **后续训练以 §10 的无渲染真实关卡逻辑版本为基础，默认使用 `LogicEnv` / `LogicVector`。**

> **迁移到新设备时先读 [训练迁移与 Agent 交接](Document/ResearchRoute/TRAINING_HOST_HANDOFF.md)**。核对本机源码、冻结引擎、游戏数据、Phi 权重和种子登记，按任务授权从只读盘点、原生短跑、整局基线到训练逐步推进。协作方式按 §1，Normal 整局后端按 §11。

---

## 1. 本地协作

### 1.1 主代理直接执行

主代理按用户授权在当前本地检出和本机 WSL 直接开展研究、代码修改、构建、测试、采集、训练和结果复核。涉及文件、进程、硬件或运行结果时，先检查本机的实际状态。任务范围以用户在当前会话中的授权为准，跨设备迁移按 §8.3 处理。

报告注明证据属于本机本次实测、历史记录、离线复算或待核验。运行回执记录主机、时间、源码与配置身份、命令、退出码和产物路径。遇到缺失项时，记录所查路径、错误和可独立推进的工作。恢复暂停的 WP05 按 §8.4 执行。

### 1.2 子代理协作

任务明确需要委派时，主代理按 §3 划定子任务范围、独立验收并汇总。使用 DSH 子代理时，按 §4 管理并发池，遇到阻塞时按 §6 处理。

---

## 2. 持续工作原则

- 主代理必须**持续推进到目标完成**，不得中途把"计划"当"成果"提交，也不得因单个子任务失败就宣布整体结束。
- 每轮至少推进一个**可验收**的步骤：有变更、有命令、有退出码、有证据。
- 未取得证据前，禁止声称"已完成 / 已修复 / 测试通过"。
- 只有出现**同一阻塞连续多轮无法解除**时，才可标记 blocked，并写清具体阻塞条件。

---

## 3. 子代理执行规范

每次派发必须包含以下要素：

1. **目标**：一句话说明要产出什么。
2. **允许修改范围**：明确文件/目录白名单。
3. **禁止事项**：不改协议/ABI/依赖/第三方、不删除、不提交（除任务明确要求）。
4. **验收命令**：可复制的完整命令。
5. **收束要求**：完成或遇到阻塞都**立即返回**报告，不要长时间静默。

标准提示词骨架：

```text
任务：<一句话目标>
允许修改：<文件白名单>
禁止：<越界项>
验收命令：<完整命令>
只返回：完成/未完成、变更文件、测试统计、退出码、剩余阻塞。完成后立即停止。
```

验收时要核对三件事：**改动是否越界**、**命令是否真的跑了**、**统计是否与声称一致**。

---

## 4. DSH 子代理并发池限制

### 4.1 症状

新建子代理时立即失败，报：

```text
subagent limit reached (active child limit: 8); wait for an existing child to finish or complete this work with the current agents
```

错误码：`ACTIVATION_LIMIT_REACHED`。

这说明**并发池被占满**，与模型选择、Provider 配置、提示词质量**无关**。不要因此去改 Provider 或反复重试。

### 4.2 机制

DSH 的实现位于安装包的 `resources\app.asar`（打包单文件，不是目录）。核心逻辑：

```js
class ActivationPool {
  slots = new Set();
  reserve(capacity) {
    if (this.slots.size >= capacity)
      throw new SubagentError(`subagent limit reached (active child limit: ${capacity}); ...`,
        "ACTIVATION_LIMIT_REACHED");
    const slot = Symbol();
    this.slots.add(slot);
    return () => { this.slots.delete(slot); };
  }
}
```

要点：

- 容量由配置项 `maxActiveSubagents` 决定，**默认 8**。
- 名额按"父代理的池"共享：同一个主代理下的所有子代理共用一个池。
- **接纳不排队**：满了直接拒绝，不会等待。
- 槽位只在子代理的 Activation 完成 `finishDisposal()`、handle 被 dispose 后归还。
- 容量在每次新建/冷恢复前重新读取，**调大后无需重启即可生效**。

### 4.3 占用规则

以下子代理**持续占用**名额：

- 仍在运行中的子代理；
- **收件箱里还有未处理消息**的子代理（例如刚被 `send_message` 唤醒但还没消费完）；
- **正在停止**的 Activation（`interrupt_agent` 之后尚未走完清理）；
- 卡在长时间工具调用里的子代理（整仓扫描、长时间 pytest、大文件字节扫描等），轮次不结束就不会结算。

一次性（one-shot）运行与外部 Provider 运行**不占**此池名额。

### 4.4 纪律

1. **控制并发**：同时最多 3～4 个后台子代理；一批收完再开下一批。
2. **短任务用前台**（`run_in_background: false`），跑完即结束，不堆积驻留子代理。
3. **不要对同一批子代理反复催收**：`send_message` 与 `interrupt_agent` 组合最容易把槽位卡死。要么等自然结束，要么停掉后不再唤醒。
4. **禁止让子代理做全仓扫描**：坚持给出明确路径白名单，并显式绕开 `.pytest_cache`（见 5.2）。
5. 槽位耗尽时：
   - 优先**调高 `maxActiveSubagents`**（设置 → 子代理 → 限制），建议 24～32，立即生效；
   - 或重启 DSH 应用（槽位是进程内的，重启清零）；
   - 需要继续工作时，优先**复用已驻留的子代理**（向驻留子代理发消息会复用其名额）；若已被回收，发消息会触发冷恢复并重新占名额。

### 4.5 排查顺序

遇到子代理调度失败，按此顺序确认，不要凭空猜测：

1. 看错误码是不是 `ACTIVATION_LIMIT_REACHED`；
2. 是 → 数当前在飞的子代理，检查是否有卡住/被反复唤醒的；
3. 否 → 再看 Provider、模型名、能力声明是否匹配。

---

## 5. 项目命令与路径约定

### 5.1 测试运行

从本机仓库根目录执行。Windows 下绕过 `.pytest_cache` 的 ACL 问题（`os error 5`）。

```powershell
$env:PYTHONPATH=(Get-Location).Path
python -m pytest -p no:cacheprovider --basetemp .tmp_v400_pytest_run -q <测试路径>
```

注意：不设 `PYTHONPATH` 会报 `ModuleNotFoundError: No module named 'touhou_rl'`，那是入口问题，不是代码失败。

### 5.2 扫描

- 不要对仓库根做递归 `glob` / `rg`：会撞上 `.pytest_cache` 的 `拒绝访问 (os error 5)`。
- 用**明确路径白名单**逐个读取，或先 `Get-ChildItem` 限定顶层。

### 5.3 编译校验

```powershell
python -m compileall -q touhou_rl
```

退出码 0 只代表语法可通过，**不等于测试通过**。

---

## 6. 阻塞处理

- 子代理无响应：先 `interrupt_agent`，再判断是"卡在长工具调用"还是"池已满"。
- 池已满：按 4.5 处理，不要重复申请同一任务。
- 连续多轮同一阻塞：记录具体条件、已尝试的手段、报告路径，然后标记 blocked 并交回人工决策。

---

## 7. 用户授权的持续推进与启发式解决

用户要求主代理按照既定路线持续推进目标，而不是在阶段性成果或单个阻塞处停止。除非确实需要用户本人完成的事项，否则主代理应自行分析、拆分、试验并推进。

### 7.1 总目标优先

- 用户指定的总目标只有在全部工作包和最终验收门真实通过后才能标记为 `complete`。
- “计划已写好”“接口已落地”“合成单测通过”“fail-closed”“模拟实现”或“某个子任务完成”，都不等于总目标完成。
- 只要仍有关键工作包、真实验收、性能门或证据门未通过，就必须保持目标 active，并继续推进可独立开展的工作。
- 不得因为一个工作包阻塞而停止整条路线；应并行推进不依赖该阻塞的工作，并为阻塞项保留诊断和替代方案任务。

### 7.2 遇阻时的自主解决义务

遇到问题时，主代理和执行代理应按以下顺序处理：

1. 记录可复现命令、退出码、错误输出、影响范围和当前证据路径。
2. 判断问题属于代码、配置、环境、数据、工具链、权限或外部资源缺失。
3. 在不违反安全、授权、协议/ABI、第三方和数据保护规则的前提下，自主尝试替代实现、缩小切片、改变验证路径、增加诊断、复用已有工具或切换可并行工作包。
4. 同一阻塞至少尝试多个合理路径；不得只凭一次失败就宣布路线停止，也不得用模拟数据掩盖真实失败。
5. 每轮至少完成一个可验收步骤：必须有实际变更或实际命令、退出码和可追溯证据。
6. 只有在确实需要用户本人提供授权/文件/硬件、进行人工确认、执行提权或重启，或存在不可由代理安全推断的产品决策时，才向用户请求协助；请求必须说明已尝试的路径和用户需要做的最小动作。
7. 外部资源缺失时继续推进不依赖该资源的工作，并留下严格的 fail-closed 检查器或阻塞报告；不得把阻塞报告当作完成报告。

### 7.3 持续工作与收束规则

- 不要询问“是否继续”来替代执行；在用户已授权的范围内直接继续。
- 子代理无响应、长时间静默或卡在无界命令时，应停止该代理、缩小任务并重新派发，不能让整条路线停滞。
- 阶段性汇报必须同时列出：已完成证据、未完成缺口、下一步自动动作；阶段汇报不能触发总目标完成。
- 自动续行轮次仍有可推进工作时，保持目标 active；只有全部目标达成并取得最终证据后才能标记 complete。
- 若同一具体阻塞在多轮、多种替代路径下仍无法解除，应将其标记为 `blocked`，写明具体条件、已尝试路径和解阻所需的用户动作，同时继续推进其他不依赖工作。

### 7.4 真实性与证据红线

- 不得把合成测试、假实现、重复运行、空结果、历史截图、未验证的下载文件或缺失输入当作真实验收证据。
- 任何“完成”“通过”“修复”“达标”表述都必须能指向实际文件、命令、退出码、测试统计或原始实验产物。
- 遇到环境限制时，优先实现可验证的最小真实切片；若最小切片仍不能达标，必须明确说明它不构成最终能力。
- 主代理负责独立复核子代理的范围、命令和统计，不得只照录子代理口头结论。

---

## 8. 工程资产与外部同步（本机专用，必读）

### 8.1 资产不在 Git、不上传

本项目的**引擎、数据集、checkpoint、运行目录**都是本机资产，**不会上传到 GitHub/远端**：

- `.tmp_*`（D1/S1/DAgger/训练/评测）全部被 `.gitignore` 忽略；
- `/root/v400-data`（WSL 游戏数据/教师实例）不在 Git；
- `third_party/th08-rl`（rl_v3/rl_laser 构建）被 `.gitignore` 忽略；
- 只有代码、配置、测试、`Document` 文档可同步/上传；资产不随 Git 走。

**权威清单**：[`ASSET_SYNC.md`](ASSET_SYNC.md)，关键文件校验：[`ASSET_SYNC.sha256`](ASSET_SYNC.sha256)。
资产索引（WP00）：`Document/Update/Alpha/v4.1.0/evidence/WP00/assets.json`。

原机历史资产记录见 `ASSET_SYNC.md`。本机运行以实际路径和核验结果为准。

- Windows：`D:\WorkShop\Touhou_RL`，分支 `v400`；
- WSL：`/root/Touhou_RL` + `/root/v400-data`；rl_v3 SHA `691bfd77…`，rl_laser SHA `1462829b…`；
- 数据：`.tmp_v400_d1`（28.8GB，D1 canonical）、`.tmp_v410_s1c`（2.34GB，S1 66,143）、`.tmp_v410_wp05_round1/2/3`（DAgger 56k/52.5k/50,787）；
- 学生最好也只是 20 dev **0/20**；G410-0 passed，G410-1 教师 100/100 但 8px/数据腿未结，G410-2…G410-7 未通过。

### 8.2 资产操作红线

- **不得删除、移动、覆盖** `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、`.tmp_*train*`、`/root/v400-data`、引擎二进制、checkpoint；
- 不得把它们 `git add`、上传、塞进 issue/PR；不得用下载的假资产替代；
- 新增/移动/删除任何资产，必须同步更新 `ASSET_SYNC.md` 与 `ASSET_SYNC.sha256`；
- 新运行和迁移产物只能写入独立的新路径，不得改动既有 `state.json`、`journal.jsonl`、`budget.jsonl` 或证据文件。

### 8.3 本机运行与设备迁移

1. 本机真实实验使用与任务匹配的引擎、游戏数据、权重和种子登记。显式传入实际资产路径，按冻结配置和 `ASSET_SYNC.sha256` 的相应条目校验关键文件。
2. 资产缺失时记录实际路径和错误，先推进代码核对与无需该资产的测试。真实验收以原生运行产物为证据。
3. 本机新产物保存到独立的运行目录，记录路径和 SHA，并按 §8.2 更新资产索引。
4. Git 只同步代码、配置、测试和文档。跨设备迁移资产由用户明确授权，按[迁移指南](Document/ResearchRoute/TRAINING_HOST_HANDOFF.md)私下复制并核对 SHA，由本机直接验收。

### 8.4 当前暂停状态

- 目标已 **paused**（第 102 轮）；不要自动恢复 WP05 采集/训练，除非用户明确要求 resume。
- 暂停时 round3 已完成 15 shards / 50,787 decisions（seeds 2040–2054）；不要删除，也不要在未 resume 时继续训练。
- `state.json`/journal 是暂停快照；round3 完成与 tie-break 结果的证据已落盘，resume 时再同步 state/journal。
- G410-0 **passed**；G410-1 teacher 100/100 但 8px/数据腿未结；G410-2…G410-7 未通过。

---

## 9. 游戏进程与声音：默认且始终静音（全局硬约束）

**不管在做什么任务，游戏音频都必须始终关闭。** 不区分任务类型、不区分采集/训练/评测/调试/演示，也不存在"这次只跑一下"的例外。

### 9.1 为什么必须显式关，而不是"应该没声"

- 引擎 `th08-modern` **没有**音频开关：`third_party/th08-rl/src/rlharness/rlharness.cpp` 只解析 `--rl-control` / `--rl-role` / `--data-dir`。
- 所以音频只能通过 `th08.cfg` 关，而 `th08.cfg` **不是文本**：它是固定 **60 字节（0x3C）** 的 `GameConfiguration` 结构体，写 `key=value` 会被游戏**静默丢弃**（见 [`tools/rl/v400_make_cfg.py`](tools/rl/v400_make_cfg.py) 文档）。
- 相关字节（`Supervisor.hpp` 布局）：

  | 偏移 | 字段 | 静音取值 |
  | --- | --- | --- |
  | `0x1F` | `musicMode` | `0` |
  | `0x20` | `playSounds` | `0` |
  | `0x27` | `musicVolume` (i8) | `0` |
  | `0x28` | `sfxVolume` (i8) | `0` |

- **不得把"WSL 没有声卡"当成保证**：那只是当前环境属性。换机器、装了 pulse/pipewire、或改了 `SDL_AUDIODRIVER`，声音就会出来。

### 9.2 原机历史盘点（2026-11-15）

`tools\rl\v431_audio_cfg_audit.py` 当时扫描了原机数据目录里的 `th08.cfg`：

- 找到并解码 **105 个**，全部 60 字节合法；
- **静音 0 个，可出声 105 个** —— 一律 `musicMode=1, playSounds=1, musicVolume=39, sfxVolume=36`；
- 分布：`.tmp_v420_data` 71、`.tmp_v410_wp05_round1` 32、`.tmp_v430_o2` 2。

即：`v400_make_cfg.py` 生成的模板**本身是静音的**（`musicMode=0, playSounds=0, 两个音量=0`），
但模板没有落到这些私有 data 目录里；引擎退出时把自己的 cfg 写了回去，
而 A1/扩容启动器（`.tmp_v420_expand/a1_expand.py`）**没有**设置 `SDL_AUDIODRIVER`。

**根因已定位到单个文件**：`a1_expand.py` 通过 `shutil.copytree(source_env_dir, data_dir)` 建私有目录，
而 `source_env_dir` = `.tmp_v420_data/<pass>/data/template-env`，
它的 `th08.dat`/`thbgm.dat` 是指向 `/root/v400-data/game/` 的软链、`th08.cfg` 是从那里复制来的。
`/root/v400-data/game/th08.cfg` 本身解码就是 `musicMode=1, playSounds=1, musicVolume=39, sfxVolume=36`
——**这 105 个可出声的 cfg 都是从这一个文件衍生出来的**。
所以最省事的正确做法是：**把 `/root/v400-data/game/th08.cfg` 换成静音模板**（它是只读源，
换之前先确认 `th08.cfg.orig`/`th08.cfg.dirty-*` 已留底），再按 §9.3 处理各次运行的模板副本。

**静音是否影响可复现性：已实测为哈希中性（单状态证据）**。
`R18` 在 `playSounds=0` + `SDL_AUDIODRIVER=dummy` 下重跑了 A1 的 state 0 全部 18 个首动作，
36,180 次逐帧前缀哈希 **0 不匹配**，18/18 判定与**每个 `first_death_frame`**都与冻结表逐位相同。
这证明静音不会改变游戏逻辑；但它只覆盖 1 个状态，不能外推为"所有状态都中性"。

这次盘点记录了旧运行的配置缺口。新开的运行必须按 §9.3 核验实际私有目录，且不得增加 `audible` 计数。

### 9.3 每次启动引擎前必须做的三件事

1. **给该次运行的私有 data 目录放静音 cfg**（不要手写文本）：

   ```powershell
   python tools\rl\v400_make_cfg.py --out "<data-dir>\th08.cfg"
   python tools\rl\v400_make_cfg.py --inspect "<data-dir>\th08.cfg" --json   # 必须 musicMode/playSounds/musicVolume/sfxVolume 全 0
   ```

2. **启动环境显式设 `SDL_AUDIODRIVER=dummy`**。`touhou_rl` 里已有多个 v4.0 脚本这么做
   （`v400_geometry_agreement.py`、`v400_human_reference_autoplay.py`、`v400_linux_frame_capture.py`、
   `v400_p1_laser_gate.py`、`v400_p2_labels.py`、`v400_render_pixel_consistency.py`）；
   **不要**把这些设置删掉或绕过。

3. **启动后核验，再跑实验**。使用 `LogicEnv` 及其派生类时，`reset` 在启动前后调用 `require_muted` 对实际私有目录执行四字段检查。运行结束后对该次私有目录复查。旧目录可用下列脚本盘点：

   ```powershell
   python tools\rl\v431_audio_cfg_audit.py
   ```

   该脚本主程序只扫描固定的历史目录，并写固定报告。迁移或新运行用 `require_muted(<私有 data 目录>)` 核验实际文件，命令见[迁移指南](Document/ResearchRoute/TRAINING_HOST_HANDOFF.md#3-在新机试跑冻结-phi)。任何一个音频字段非零都要停止并排查。

### 9.4 禁止事项

- 禁止为了确认"是不是在打 Boss / 有没有过面"而开声音——用画面、状态读数或已落盘的 PNG 蒙太奇判断。
- 禁止为了让音频"能工作"而把 `playSounds`/音量改成非 0；那属于独立任务，需用户明确要求。
- 禁止用"这次是短跑"、"反正 WSL 没声卡"、"只是本地测试"作为不关声的理由。
- 关声操作**不得**改动 `state.json`/`journal.jsonl`/`budget.jsonl`、既有证据或 §8.2 列出的资产。
- 子代理派发时，若任务涉及启动引擎，**必须**把本节三项动作写进提示词的"必须遵守"里。

---

## 10. 训练基础采用无渲染真实关卡逻辑版本

用户已指定，后续训练以本项目已实现的无渲染逻辑模拟器为基础。交互采样、强化学习及并行训练默认直接加载实际游戏逻辑与本机数据，使用独立 `th08-sim` 进程推进关卡。

- **运行程序**采用 `.tmp_v903_simulator_release_20261129/bin/th08-sim`，游戏数据由调用者显式传入，WSL 约定数据路径为 `/root/v400-data/game`。资产身份和位置见 `ASSET_SYNC.md` §108。
- **训练接口**采用 `touhou_rl/training_arena/logic.py` 中的 `LogicEnv` 或 `LogicVector`。在线策略通过 `step` 接收当前状态、决定动作并继续推进，共享内存接口支持多个实例并行。`sequence` / `sequences` 用于已有输入序列的批量重放和分支验算。
- **关卡行为**沿用真实脚本、敌机、弹体、碰撞、射击、Bomb、掉落、自然资源变化和过关流程。训练成效以实际关卡结束及过关结果验收。
- **观测方式**根据训练目标选择。逻辑状态可用于状态策略、教师标签和奖励计算，报告中注明使用口径。视觉模型需要画面时可按需生成观测，环境转移仍由同一逻辑版本推进。
- **版本验证**沿用 `tools/simulator/verify.py` 和 `tools/simulator/exercise.py`。更换模拟器二进制或修改逻辑后，重新检查逐帧状态、危险物导出、在线交互和实例隔离。
- **静音要求**继续执行 §9。每个实例使用私有静音配置，显式设置 `SDL_AUDIODRIVER=dummy`，并核验配置。

调用与构建方法见 [无渲染模拟器说明](tools/simulator/README.md)，当前验证范围见 [逻辑模拟器报告](Document/Update/Alpha/v9.0.0/LOGIC_SIMULATOR_2026_11_29.md)。

---

## 11. 当前能力目标：连续通过完整 Normal 主线

**第一期当前验收目标已经由用户确认提升为稳定通关：同一冻结策略在两批各 32 个全新种子中，总计至少 61/64 完整 Normal 无续关通关；每批至少 30/32。目标保持进行中，不能凭个别成功或开发面板收束。** 协议见 `configs/normal/stability_protocol.json`。最终种子不得用于训练或开发；失败的最终面板退为诊断，下一候选使用新种子。

既有实测证据见 [稳定 Normal 训练记录](Document/Update/Alpha/v9.0.0/NORMAL_STABILITY_2026_11_30.md) 与 `ASSET_SYNC.md` §118：新结构固定32根开发为26/32，全部神经动作、原生标志及前三关行为已复核，但尚未达到95%最终门。首次最终面板19/25后提前判失败，全部64个分配根（含未跑的39个）退役。历史4/20不代表最新候选；旧WP05仍独立暂停。不得将不同模型、训练数据、重复开发或失败最终面板混成新候选的独立成功率。

当前较强候选的持续训练使用独立只读派生引擎 `.tmp_v1004_phase_release_20261130/th08-sim`（SHA `e941a00379c4cb784afdd3337a8505208221bf49a454c3f1b65e82f2c3c8e3c9`）与继承`LogicEnv`的`PhaseLogicEnv`。其前394维沿用冻结Native394-V1，附加当前计时输入在较强模型中屏蔽。更换后端不得默认观测数值相同；最终验收须冻结模型、对应原生编码器、源码及游戏资产身份。`tools/rl/v1010_native_acceptance.py`为新后端验收入口，正向64根验收尚未通过；弱初值的负向门检查不算能力证明。

允许训练时用实际输入原生重放得到的前缀缓存加速，必须逐项验证状态、观测及自然资源，不得改写状态或补资源；最终验收仍从自然开局完整在线运行。旧评测根若转为训练，须明确重分类，不能继续作为新模型的独立留出。

用户在 2026-11-30 明确要求训练目标为 Normal 全流程。**第一关过关、抵达 6B 或进入结局状态本身，都不能替代完整通关。** 当前角色为 team 0，实际主线为 1→2→3→4B→5→6B。最终验收使用同一冻结策略自然开局连续推进，生命、Bomb、火力和时间自然继承；默认无续关，不在关间 reset，不写入游戏状态。

- 完整成功同时要求原生 `gameCleared=1`、Supervisor Ending 状态 9、完整主线路径、练习标志 0、`numRetries=0`。失败结局和帧数截断另报。
- **跨关整局训练**使用 `.tmp_v920_campaign_runtime_20261130/headless/th08-sim`，SHA-256 为 `9a3d4f9e7c3c499fd556f02e0284b5ba9109953f667d368d14e853ebf7f13497`。该版本在 shadow 模式对原加载线程做协作调度，解决旧异步引擎跨关时点漂移；保留自然物理与资源。§10 的旧发布包保留作历史第一关基线。
- 同调度绘制链参考位于 `.tmp_v920_campaign_runtime_20261130/draw_reference/th08-sim`。当前整局一致性证明对应这两种构建，不得扩大为零售二进制或原异步引擎的全部场景等价。
- 当前已验证控制器配置为 `configs/normal/campaign_temporal.json`，调用入口 `tools/rl/v935_normal_policy.py`。它使用当前状态的几何风险特征及网络输出，推理不调用原生未来分支。原生分支教师和规划控制器成绩单列。
- 已训练策略在三批不同新种子上完整 Normal 为 **4/20**，能力存在但不稳定。第三批为动作函数严格等价的 PPO 零残差初值，等价证明已落盘；两轮实际 PPO 未提升开发结果，保留已验证策略。不要声称 100% 通关，也不要把此前第一关 96/96 搬作整局成绩。

模型、训练、重放、逐帧哈希及局限详见 [Normal 整局报告](Document/Update/Alpha/v9.0.0/NORMAL_CAMPAIGN_2026_11_30.md) 与 `ASSET_SYNC.md` §111。旧 WP05 的暂停状态继续独立保留。
