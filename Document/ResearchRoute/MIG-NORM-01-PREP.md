# MIG-NORM-01 准备件：重启前已就绪的部分

- **主机**：`SK-20260808QLUM`（Windows 11 Pro 10.0.26300，RTX 5080 16 GB，127 GB RAM）
- **时间**：2026-12-08 20:05（`Asia/Shanghai`）
- **证据类型**：训练端本次实测
- **前置回执**：[MIG-NORM-01-RECEIPT.md](MIG-NORM-01-RECEIPT.md)（只读盘点结果）
- **本页范围**：WSL 重启**之前**能准备的全部东西。不含引擎运行、不含资产搬运、不含训练。

---

## 1. 现在的状态

| 项 | 状态 | 证据 |
| --- | --- | --- |
| WSL 程序 | 已安装（`wsl.exe` 存在，`wsl --status` 退出码 0） | 见 §2 |
| WSL 发行版 | **还没有**（`wsl -l -v` 无发行版） | `wsl -l -v` 退出码 `-1` |
| WSL2 虚拟化 | **未启用**（见 §2 原文），需启用「虚拟机平台」并重启 | `wsl --status` 输出 |
| Linux 环境（venv/依赖） | 未建（等重启后跑 `02_wsl_bootstrap.sh`） | — |
| Windows 代码级环境 | 就绪：venv + pytest 9.2.0，单测 1 passed | `MIG-NORM-01-RECEIPT.md` §2 |
| 准备脚本 | 就绪，语法与干跑均已验证 | §3 |
| 冻结资产 | 校验脚本 26 项**全部 MISSING**（其中 4 项是游戏数据） | §5 |

## 2. WSL 实况（原文，UTF-16 正确解码）

```text
默认版本: 2
当前计算机配置不支持 WSL1。
WSL2 无法启动，因为此计算机上未启用虚拟化。
请确保计算机固件设置中“虚拟机平台”可选组件已启用，且虚拟化已开启。
通过运行以下命令启用“虚拟机平台”: wsl.exe --install --no-distribution
```

含义：WSL 程序在，但「虚拟机平台」功能没生效；`HypervisorPresent=True` 说明固件虚拟化是开的，缺的是 Windows 可选组件。

**重启后请按这个顺序判断**（脚本 `01_after_reboot_check.ps1` 会替你做）：

1. 重启后先跑 `01_after_reboot_check.ps1`；
2. 如果它仍报「未启用虚拟化」→ 需要**管理员** PowerShell 执行 `wsl --install --no-distribution`，再重启一次；
3. 如果 `wsl -l -v` 仍没有发行版 → **管理员** PowerShell 执行 `wsl --install -d Ubuntu`（需要联网下载约 500 MB），按提示创建 Linux 用户名；
4. 直到 `wsl -l -v` 列出 `Ubuntu ... Running/Stopped 2`，才进入 §3。

> 这三条都需要提权或重启，属于必须由你本人完成的动作（AGENTS.md §7.2.6）；代理不会去改系统功能。

## 3. 已备好的执行件（重启后照顺序跑）

目录 `.tmp_mig_norm_01_20261208/prepare/`（`.tmp_*/` 被 Git 忽略，不进版本库）：

| 文件 | 用途 | 验证结果 |
| --- | --- | --- |
| `01_after_reboot_check.ps1` | 确认 WSL/发行版状态，打印下一步；不安装、不提权 | PowerShell 语法检查通过；本机实跑 exit=1（无发行版，并正确指出需先启用「虚拟机平台」） |
| `02_wsl_bootstrap.sh` | Ubuntu 内建环境：apt 依赖 → `git clone` 到 `/root/Touhou_RL` → venv `/root/v400-venv` → numpy 2.2.6 / pytest / torch 2.14.1(cu130) | `bash -n` 退出码 0 |
| `03_preflight.sh` | 逐条对应交接指南 §2 的只读预检（9 步） | `bash -n` 退出码 0 |
| `verify_handoff_assets.py` | 26 项资产 SHA-256 校验，跨 Windows/Linux | 干跑 `total=26 OK=0 MISSING=26 MISMATCH=0`，退出码 1（资产未到，符合预期） |
| `transfer.sha256` | 本次要搬的 **26 条**精确 SHA 清单，可直接 `sha256sum -c` | 从 `ASSET_SYNC.sha256` 抽取，26 行 |
| `README.md` | 完整操作说明与故障排查 | — |

主代理已独立复核：干跑结果、`bash -n`、PowerShell 语法均与子代理报告一致。

## 4. 三条执行命令（复制即用）

```powershell
# 0) 重启后，Windows 侧（普通 PowerShell）
powershell -NoProfile -ExecutionPolicy Bypass -File "E:\Github\Touhou_RL\.tmp_mig_norm_01_20261208\prepare\01_after_reboot_check.ps1"
```

```powershell
# 1) 确认有 Ubuntu 后，在 WSL 内建 Linux 环境（幂等，可重复跑）
wsl -d Ubuntu -u root -- bash /mnt/e/Github/Touhou_RL/.tmp_mig_norm_01_20261208/prepare/02_wsl_bootstrap.sh
```

```bash
# 2) 资产搬完并校验通过后，跑只读预检
export TOUHOU_BINARY=/root/Touhou_RL/.tmp_v1004_phase_release_20261130/th08-sim
export TOUHOU_PHI=/root/Touhou_RL/.tmp_v1008_phase_feature_training_20261130/masked/policy.ts
export TOUHOU_GAME=/root/v400-data/game
bash /root/Touhou_RL/.tmp_mig_norm_01_20261208/prepare/03_preflight.sh
```

## 5. 需要你从原机搬过来的东西（共 26 个文件 + 4 个游戏数据）

`transfer.sha256` 里的 26 条按六组排列，按原相对路径落到 `/root/Touhou_RL/` 下即可：

| 组 | 内容 | 文件数 | 原机相对路径 | WSL 目标 |
| --- | --- | --- | --- | --- |
| A | 冻结引擎发布包 | 6 | `.tmp_v1004_phase_release_20261130/`（`th08-sim` + `release.json` + `source.tar.gz` + `build_plan.json` + `build_result.json` + `builder_source.py`） | 同路径 |
| B | Phi 权重 | 1 | `.tmp_v1008_phase_feature_training_20261130/masked/policy.ts` | 同路径 |
| C | 历史整局基线（已曝光开发胜局，仅迁移复现） | 2 | `.tmp_v1008_.../masked/development/campaign-35000/{episode.json,trajectory.npz}` | 同路径 |
| D | 绘制参考引擎 | 1 | `.tmp_v920_campaign_runtime_20261130/draw_reference/th08-sim` | 同路径 |
| E | 验收登记 | 1 | `.tmp_v955_acceptance_registry_20261130/panel-000.json` | 同目录 |
| F | **冻结源码快照** | **15** | `.tmp_v1020_masked_identity_20261130/sources/`（保持 `tools/rl/...`、`touhou_rl/...` 相对结构） | 同路径 |
| G | 游戏数据 | 4 | 原机 `/root/v400-data/game/` 的 `th08.dat`、`thbgm.dat`、`score.dat`、`modern-files.txt` | `/root/v400-data/game/` |

搬运前后：

- 原机打包后先自查：在**原机仓库根**执行 `sha256sum -c transfer.sha256`（26 条全 OK 再拷）；
- 新机落地后：`/root/v400-venv/bin/python .tmp_mig_norm_01_20261208/prepare/verify_handoff_assets.py --root /root/Touhou_RL --game /root/v400-data/game`，必须 `MISSING=0 MISMATCH=0`；
- 两个 `th08-sim` 需要 `chmod +x`；
- 不要覆盖、移动、删除原机或已有的 `.tmp_*`、`/root/v400-data`（AGENTS.md §8.2）。

### F 组解决了回执 §3 的源码差异

`ASSET_SYNC.sha256` 显示 `.tmp_v1020_masked_identity_20261130/sources/` 下的 15 个文件与冻结配置 `source_sha256` **逐条一致**，其中正好包含 HEAD 上不一致的 4 个：

| 文件 | 冻结 SHA（v1020 快照 = 期望值） | HEAD 实际 |
| --- | --- | --- |
| `tools/rl/v1010_native_acceptance.py` | `c9cd2cb6…6314` | `7273d8b3…d5b7` |
| `tools/rl/v985_fast_campaign.py` | `132023dc…8b01` | `7a2b2f09…b66d` |
| `tools/rl/v990_fast_rollout_audit.py` | `718b6a66…012d` | `f151cad2…8b7c` |
| `touhou_rl/training_arena/logic.py` | `ead0d21b…a86c` | `b4b135ba…50a3` |

所以**不需要改冻结口径**：搬完 F 组后，短跑与审计都用 v1020 快照里的入口文件（它们是当时实际跑的字节），仓库 HEAD 只作为代码基线。回执里 B3 的“待用户决定”由此变成“只需搬 15 个小文件”。

## 6. 资产到位后的验收顺序（下一轮自动执行）

1. `verify_handoff_assets.py` → `MISSING=0 MISMATCH=0`；
2. `03_preflight.sh` → 9 步全 PASS（含 `ldd` 无 `not found`、`/dev/shm` 可写、pytest 1 passed）；
3. 交接指南 §3 短跑：`v985_fast_campaign.py --backend phase522 --mode student --purpose parity --seeds 35000 --batch 1 --cap 256`，断言 `(frames, decisions, features) == (256, 128, 522)`、`end == "frame_cap"`、`require_muted` 四字段全 0；
4. 整局基线：同参数 `--cap 180000`，期望 **135,808 帧 / 67,904 决策 / 完整通关**，与历史 `campaign-35000` 逐数组比对，并用 `v990_fast_rollout_audit.py` 独立复算动作。

以上任一步不通过都**不得**进入训练工单；失败样本保留现场。

## 7. 静音硬约束（不变）

每次启动引擎前：为私有 data 目录生成 60 字节静音 `th08.cfg` 并核验四字段全 0 → 显式 `SDL_AUDIODRIVER=dummy` → 初始化后与退出后各复查一次（`require_muted`）。详见 `prepare/README.md` 与 AGENTS.md §9。

## 8. 仍未解决 / 仍缺的东西

| # | 现状 | 解除者 |
| --- | --- | --- |
| B1 | WSL2 虚拟机平台未启用，重启后才能确认 | 用户：重启；必要时管理员 `wsl --install --no-distribution` 再重启 |
| B1b | 无 Ubuntu 发行版 | 用户：管理员 `wsl --install -d Ubuntu` |
| B2 | 校验脚本的 26 项（22 项冻结资产 + 4 项游戏数据）全部未到本机 | 用户：私下搬运（§5），代理按 SHA 验收 |
| B4 | 无 GPU 直通验证 | 资产与环境就绪后跑 `03` 的 CUDA 检查；RTX 5080 在 WSL 需要 Windows 驱动自带的 WSL CUDA 支持 |
| — | 本阶段**没有**任何引擎运行、静音核验、Phi 复现或训练结果 | 待 B1/B1b/B2 解除 |

## 9. 证据索引

| 路径 | 内容 |
| --- | --- |
| `.tmp_mig_norm_01_20261208/wsl_status_utf16.txt` | 本次 `wsl --status` 原文（UTF-16） |
| `.tmp_mig_norm_01_20261208/prepare/*` | §3 的五个脚本/说明 + `transfer.sha256` |
| `.tmp_mig_norm_01_20261208/commands.tsv`、`commands_env.tsv` | 回执阶段的全部命令与退出码 |
| `Document/ResearchRoute/MIG-NORM-01-RECEIPT.md` | 只读盘点回执（主机、仓库、源码 11/15、资产 10 缺） |
