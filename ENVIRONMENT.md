# 环境与真机路线（先看这篇，别每次重查）

> **一句话**：游戏**在仓库里、本机可运行**——TH08 逆向重建源码 + canonical/帧栅栏两套构建 + 完整 `th08.dat`/`thbgm.dat`，本机有 2048×1152 交互式桌面，历史上已跑过 67 次游戏会话。**是否执行真机采集只取决于“是否授权”，不再取决于“有没有游戏”。** 2026-11-05 已授权执行并通过 **G2/real**：3000/3000 有效帧、`discarded=0`、13 项检查全过、实测 24.29 帧/s（[G2 报告](<Document/Update/Alpha/v3.7.5/reports/wp1-g2-v375-20261105/summary.md>)）。
> 复检只需一条命令：`python tools/rl/th08_environment.py`（不启动游戏，退出码 0=就绪 / 2=构建契约不一致 / 3=依赖缺失）。

本文只记录**事实与路线**，不记录“能力通过”。现场实测快照：`Document/Update/Alpha/v3.7.5/evidence/environment/environment-20261105T115717.json`（以及 `evidence/wp1-v375-20261105/game-presence-preflight.{py,txt}`）。

---

## 1. 现场事实（2026-11-05 实测）

| 项目 | 实测值 | 证据 |
|---|---|---|
| 游戏源码 | `third_party/th08/src` **49 个 `.cpp`**，含 `framefence.cpp`（帧栅栏发布端）、`GameManager.cpp`、`Player.cpp`、`Supervisor.cpp`、`main.cpp` | [src](<third_party/th08/src>)、[framefence.cpp](<third_party/th08/src/framefence.cpp>) |
| 构建脚本 | `scripts/build.py`、`configure.py`、`fence-addresses.py`（可重新生成 exe/map/地址表） | [build.py](<third_party/th08/scripts/build.py>) |
| canonical 构建 | `build/th08.exe` 898,048 B，SHA256 `cdd23bca0c724941866efda5da280be67eb6cdd935f83548045c2a8e037f1ddf`（**exact 采集拒绝使用**） | 快照 `binaries.build` |
| 帧栅栏构建 | `build_fence/th08.exe` 905,728 B，SHA256 `bc1894fed48beac739f628836629b8b1b1c1b63dbe0097239c2762cb4c8d8565`；`.text` SHA `34a8070b4854672c92a66c95472f9df7fb3b83c0afeb6fbd15bbaed45a8593c7` | 快照 `binaries.fence`、`fence_identity` |
| 链接地图 / 地址表 | `build_fence/th08.map`，SHA `ce7b6672f9488909a5f700e6a52900c65358a4201b0de5e62ee904f8a752bb54`；地址表 `build_fence/frame-fence-addresses.json` SHA `79237a29…`，`imageBase=0x00400000`，13 个符号，交叉校验通过 | `python tools/rl/th08_environment.py` 的 `fence_identity_valid=true` |
| 原始目标镜像 | `resources/th08.exe` 840,704 B，SHA `330fbdb58a710829d65277b4f312cfbb38d5448b3df523e79350b879213d924` | 快照 `binaries.target` |
| 游戏资源 | `build/play` 与 `build/play_fence` 各自完整：`th08.dat` 46,838,025 B、`thbgm.dat` 449,961,024 B、`score.dat`、`th08.cfg`；两个模板里的 `th08.exe` 与对应构建产物**逐字节一致** | 快照 `templates` |
| 历史真机会话 | `third_party/th08/build/rl/` 下 **67 个**会话目录（最新 `v380-eval`，2026-11-03 07:13） | 快照 `prior_sessions` |
| 显示条件 | 桌面 2048×1152，`SetProcessDpiAwareness(2)` 成功 | 快照 `display` |
| 当前进程 | 检查时**没有** `th08.exe` 在运行；检查本身不启动任何进程 | 快照 `running_process` |
| 项目环境 | Windows 10/11 + Python 3.12.10；numpy 2.5.4、Pillow 13.0.0、PyTorch 2.14.1+cu132、pytest 9.1.1 | 快照 `dependencies` |
| 代码基线 | git HEAD `a45589a0e9ebd6821e840c3750071ce0eabe678c` | 快照 `git.head` |

> **更正记录**：`Document/Update/Alpha/v3.7.5/configs/scope-v1.json` 里 `"real_game_available": false` 与上述现场事实冲突，按 `01-统一契约与验收协议.md` §7“以现场预检为准”应为 `true`。该文件属 WP0，本包未擅自修改，登记为 WP0 更正项。

## 1.1 G2 实测结果（2026-11-05，真实游戏）

| 项目 | 实测 |
|---|---|
| 预检 run | `wp1-g2-precheck-20261105-120429`：10/10 有效、0 丢弃、tickets 238→258、logic frames 5→25 |
| 试采 run | `wp1-g2-trial-20261105-120526`：**3000/3000** 有效、`discarded=0`、13 项检查 3000 行全 `True` |
| 时钟 | logic frames 5→6043（3000 个互不相同）、tickets 236→6234（严格递增） |
| 分片 | 2 个（2048 + 952 帧），`proof_index` 连续覆盖 0…2999 |
| 吞吐 | 墙钟 **123.5 s**，**24.29 帧/s**；reader 8.05 ms p50；PNG 共 1.34 GB（445 KB/帧） |
| 环境 | Windows-11 10.0.26300；Python 3.12.10；GPU RTX 4070 SUPER + Todesk 虚拟显示适配器；桌面 2048×1152 |
| 审计 | `inspect --raw --deep`、`process --require-exact --deep-proof --min-frames 3000`、`inspect --manifest --deep` 全部 exit 0 |
| 数据位置 | `third_party/th08/build/rl/exact/wp1-g2-trial-20261105-120526`（构建目录，不随仓库提交；manifest 与 SHA 在 G2 报告里） |

失败样本也保留在 `evidence/wp1-v375-20261105/g2/`：第 1 次预检因未先置 `CTL_ENABLE` 而拿不到 ticket；第 2 次预检采到 stage-load 的冻结时钟帧（仍过 13 项检查），据此增加了“时钟必须前进”的门禁与回归测试。两次都未生成成功 manifest。

## 2. 一条命令复检（以后不要手工重查）

```powershell
python tools/rl/th08_environment.py            # 人读结论（ASCII 安全）
python tools/rl/th08_environment.py --json     # 机器读（给报告/脚本用）
python tools/rl/th08_environment.py --write    # 追加时间戳快照到 evidence/environment/
```

- 退出码：`0` 环境就绪；`2` 构建契约不一致（例如地址表与 map 不匹配）；`3` 外部依赖缺失（源码 / 构建 / 资源）。
- 它检查：源码与脚本、canonical/fence/原始镜像的 SHA 与分类、`inspect_build()` 的 map/地址表/exe 交叉校验、两个 play 模板的资源与 exe 一致性、历史会话数、当前是否已有游戏进程、桌面分辨率、依赖版本。
- 单测：`python -m pytest touhou_rl/tests/test_th08_environment.py -q`（7 项，含“缺资源→exit 3”“地址表过期→exit 2”负例）。
- **不要**用历史配置推断“没有游戏”；也不要在未授权时启动游戏。

## 3. 门状态（截至本文）

| 门 | 内容 | 状态 | 证据 |
|---|---|---|---|
| G0 | 范围与状态清理（WP0） | `not_started` | `configs/scope-v1.json` 仍 `status: planned`；缺任务映射/状态登记表/baseline 报告 |
| G1 | exact 代码接入（WP1） | **passed（engineering）** | [WP1 报告](<Document/Update/Alpha/v3.7.5/reports/wp1-v375-20261105/report.json>)、[摘要](<Document/Update/Alpha/v3.7.5/reports/wp1-v375-20261105/summary.md>)、全量回归 2307 passed |
| G2 | exact 3000 帧真实试采（WP1） | **passed（real）** | [G2 报告](<Document/Update/Alpha/v3.7.5/reports/wp1-g2-v375-20261105/report.json>)、[摘要](<Document/Update/Alpha/v3.7.5/reports/wp1-g2-v375-20261105/summary.md>)、本文 §1.1 |
| G3–G5 | F2 标签、P4 训练、P5 闭环 | `not_started`（WP2/WP4/WP5） | 见 v3.7.5 任务书 |
| G6 / G7 | 真机配对 / 发布 | `not_run` | 依赖 G2–G5 |

WP1 交付索引：设计说明 [08-WP1-exact数据链路实现说明.md](<Document/Update/Alpha/v3.7.5/开发文档/08-WP1-exact数据链路实现说明.md>)、配置 [exact-capture-v1.json](<Document/Update/Alpha/v3.7.5/configs/exact-capture-v1.json>) 与 [exact-precheck-v1.json](<Document/Update/Alpha/v3.7.5/configs/exact-precheck-v1.json>)、证据目录 [evidence/wp1-v375-20261105](<Document/Update/Alpha/v3.7.5/evidence/wp1-v375-20261105>)。

G3–G7 的执行路线与任务状态登记在 [v3.7.6 执行版本](<Document/Update/Alpha/v3.7.6/README.md>)（路线确认 + [执行计划](<Document/Update/Alpha/v3.7.6/执行计划.md>) + [任务清单](<Document/Update/Alpha/v3.7.6/任务清单.md>)）。

## 4. G2 路线（2026-11-05 已执行通过；以下保留为重采/新 run 的可复现步骤）

> **已执行**：预检 `wp1-g2-precheck-20261105-120429`（10/10）+ 试采 `wp1-g2-trial-20261105-120526`（3000/3000、0 丢弃、24.29 帧/s），结果见 §1.1 与 [G2 报告](<Document/Update/Alpha/v3.7.5/reports/wp1-g2-v375-20261105/summary.md>)。重采必须换新 run_id；数据集冻结后不再覆盖。

任务书要求：**先 10 帧预检，再独立 3000 帧试采；两次不同 run_id；正式门要求 3000 有效、`discarded=0`、13 项检查全过、环境指纹完整。** 任一步失败：保留 `invalid_exact` 资产、换新 run_id 重跑，**不补帧、不降级未知**。

### 第 0 步：复检环境

```powershell
python tools/rl/th08_environment.py
```

### 第 1 步：10 帧预检（独立 run_id）

```powershell
$run = "wp1-g2-precheck-" + (Get-Date -Format "yyyyMMdd-HHmmss")
python -m touhou_rl.pipeline collect `
    --modality privileged --source replay `
    --replay <一份 .rpy> `
    --out "third_party/th08/build/rl/exact/$run" `
    --stage -1 --max-seconds 900 `
    --frame-proof exact `
    --exact-config "Document/Update/Alpha/v3.7.5/configs/exact-precheck-v1.json"
```

验收（全部通过才进入第 2 步）：

```powershell
python -m touhou_rl.pipeline inspect --raw "third_party/th08/build/rl/exact/$run" --deep
python -m touhou_rl.pipeline process --raw "third_party/th08/build/rl/exact/$run" --require-exact --deep-proof --min-frames 10
```

### 第 2 步：3000 帧试采（另一个独立 run_id）

```powershell
$run2 = "wp1-g2-trial-" + (Get-Date -Format "yyyyMMdd-HHmmss")
python -m touhou_rl.pipeline collect `
    --modality privileged --source replay `
    --replay <同一份或另一份 .rpy> `
    --out "third_party/th08/build/rl/exact/$run2" `
    --stage -1 --max-seconds 7200 `
    --frame-proof exact `
    --exact-config "Document/Update/Alpha/v3.7.5/configs/exact-capture-v1.json"
python -m touhou_rl.pipeline inspect --raw "third_party/th08/build/rl/exact/$run2" --deep
python -m touhou_rl.pipeline process --raw "third_party/th08/build/rl/exact/$run2" --require-exact --deep-proof --min-frames 3000
```

### 第 3 步：G2 报告

- 机器报告写到 `Document/Update/Alpha/v3.7.5/reports/<run_id>/report.json`（`gate_id=G2`, `domain=real`, `evidence_kind=real_capture`）；
- 吞吐只用实测值（`timingsUs.total` 与墙钟），未实测不填；
- `discarded>0` 或任一帧 13 检查不全 → `gate_status=failed`，保留 `exact-failure.json`，不重试补帧。

**已计划的配置**：`exact-precheck-v1.json`（`requested_frames=10`、`precheck_frames=10`、`trial=true`）与 `exact-capture-v1.json`（`requested_frames=3000`、`precheck_frames=10`、`trial=true`）。两者都固定 `canonical_allowed=false`、`max_discarded=0`、`required_checks=13`。

## 5. 已知环境坑（真机前先看）

1. **pytest 临时目录**：本机 `%TEMP%\pytest-of-a5935` 被 ACL 拒绝，pytest 命令需 `--basetemp .tmp_xxx`，否则在 fixture 阶段就失败（与代码无关，基线即如此）。
2. **窗口必须在前台**：TH08 窗口不在前台时会从 60 fps 掉到约 14 fps（v1.0.x 实测），exact 采集每 2 秒强制前台一次。
3. **hold 预算**：`hold_every=2`、`hold_max_us=90000`；PNG 写盘发生在 hold 之外（ack 之后），不会把写盘时间算进游戏停滞。
4. **磁盘**：3000 帧 PNG（640×480 RGB）预计 1–2 GB，另加 shards；运行前确认目标盘空间。
5. **进程归属**：帧栅栏 section 有 PID；PID 不匹配时采集在启动前拒绝，且**不会**对别人的进程发输入或关进程。
6. **exact 只支持 `replay × privileged`**；`vision`、`teacher` 组合在启动前拒绝，不会静默回退旧采集路径。
7. **canonical 镜像永远不能产生 exact 声明**；只有 `build_fence` 变体 + 对应地址表可以。

## 6. 维护约定（什么时候必须改这个文件）

1. 重新链接 `build_fence` 或改动 `third_party/th08` 源码 → 重跑 doctor，更新第 1 节 SHA 与 `fence_identity`；
2. 替换游戏资源（`th08.dat`/`thbgm.dat`）或换机器/显卡/显示设置 → 更新第 1 节并重新存快照；
3. 每次真机实验完成 → 在第 3 节更新门状态并链接新报告（**不写“能力通过”，只写实测事实**）；
4. 新增/冻结配置 → 更新第 4 节命令里的配置路径。

维护者：任何执行 v3.7.5 工作包的人。若发现第 1 节与 `python tools/rl/th08_environment.py` 的输出不一致，以该命令的实时输出为准，并回来更新本文。

**已知实现陷阱（2026-11-05 两次失败换来的）**：① 必须先置 `CTL_ENABLE` 再等 ticket（`framefence.cpp` 未启用时票号恒 0）；② 进入 replay 后约 1.2 s 逻辑时钟停在 0（stage 加载），必须等时钟前进再采样，否则会得到一串"同帧但非 gameplay"的数据——采集器现在会拒绝这种 run（`invalid_exact`）

## v4.0.0 数据 SHA256 合同（未通过）

- 权威 manifest：`Document/Update/Alpha/v4.0.0/v400-data-manifest.json`。
- manifest 中每个对象必须包含 `path`、`exists`、`sha256`。
- 对 `exists` 为真的对象，`sha256` 必须是64位小写十六进制字符串。
- `missing` 对象必须阻止 G6/G7 通过。
- 当前 manifest 中6个对象均为 `missing`，`V400_DATA` 未解析，因此本合同未通过。
