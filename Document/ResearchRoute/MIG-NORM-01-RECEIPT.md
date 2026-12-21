# MIG-NORM-01 回执：新机只读核验与训练交接（第一阶段）

- **工单**：MIG-NORM-01（见 [TRAINING_HOST_HANDOFF.md](TRAINING_HOST_HANDOFF.md) §5）
- **主机代号**：`SK-20260808QLUM`
- **北京时间**：2026-12-08 15:27–15:45（`Asia/Shanghai`）
- **证据类型**：**训练端本次实测**（只读盘点 + 无引擎单测）；不含任何引擎运行、采集或训练
- **执行方式**：DSH 主代理派 DeepSeek Flash 子代理执行，主代理独立复核（AGENTS.md §1.2、§7.4）
- **结论**：本机可做的代码级核验已完成；**Linux 运行时、冻结资产、冻结源码三项缺失，真机路线尚不可启动**

---

## 1. 主机与仓库事实（本次实测）

| 项目 | 实测值 |
| --- | --- |
| 主机名 | `SK-20260808QLUM` |
| 操作系统 | Windows 11 Pro 10.0.26300 64-bit |
| CPU / 内存 | Intel Core Ultra 9 285K，24C/24T；127.3 GB |
| GPU / 驱动 | NVIDIA GeForce RTX 5080 16 GB，驱动 616.56（`nvidia-smi` 正常） |
| 虚拟化 | `HypervisorPresent=True`（固件虚拟化已开，WSL2 前提满足） |
| 仓库 | `E:\Github\Touhou_RL`，分支 `v400`，HEAD `67a727900846dc640cb9e79a4dd8d36b4e9cbe26` |
| 工作树 | `git status --short` 为空；`git diff --stat` 为空；4430 个被跟踪文件 + 1 个 gitlink 子模块 |
| 行尾 | 本机 `core.autocrlf` 原为 `true`（工作树 CRLF）。已改为仓库本地 `false` 并按 index 重写为 **LF**，全量 4430 个文件工作树 blob SHA-1 与 index **4430/4430 一致**，`git status` 仍为空 |
| Python | 3.10.11（`C:\Users\Administrator\AppData\Local\Programs\Python\Python310\python.exe`） |
| NumPy / PyTorch | numpy 2.2.6；torch 2.14.1+cu130，`torch.cuda.is_available()=True` |
| pytest | 系统 Python 原本**没有**；已在隔离 venv 装入 **9.2.0** |

证据：`.tmp_mig_norm_01_20261208/host.txt`、`repo.txt`、`python.txt`、`step2_verify_all.txt`、`commands.tsv`、`commands_env.tsv`。

## 2. 已完成的验收动作

| # | 动作 | 结果 | 退出码 |
| --- | --- | --- | --- |
| 1 | `wsl.exe --status` / `wsl.exe -l -v` | **未安装 WSL**；提示可 `wsl.exe --install` | 50 / 1 |
| 2 | `docker --version` | PATH 上无 Docker | 127 |
| 3 | 15 个入口源码对冻结配置 `source_sha256` 核对（行尾归一后） | **11 OK / 4 MISMATCH / 0 UNREADABLE** | 1（因 MISMATCH） |
| 4 | 建立隔离 venv `.tmp_venv_handoff`（`--system-site-packages`，复用系统 numpy/torch） | 成功，pytest 9.2.0 | 0 |
| 5 | `python -m pytest -p no:cacheprovider -q tests/test_stability_panels.py` | **1 passed, 0 failed, 0 skipped**（0.07 s） | 0 |
| 6 | 复核 `git status --short` / `git diff --stat` | 均为空 | 0 |

第 5 步主代理独立重跑一次，结果相同（1 passed，exit 0）。

## 3. 源码身份核对：4 个入口文件与冻结配置不一致（**需要处置**）

冻结配置：[`configs/normal/phase_masked_development.json`](../../configs/normal/phase_masked_development.json)。逐文件结果见 `.tmp_mig_norm_01_20261208/sources_after_lf.txt`。

排除 CRLF 干扰后（以 git blob 与 LF 工作树双向核对），**以下 4 个文件在 HEAD `67a7279` 的实际 SHA-256 与冻结值不同**：

| 文件 | 冻结期望 | 本机实测 |
| --- | --- | --- |
| `tools/rl/v1010_native_acceptance.py` | `c9cd2cb6d6024a19c3ca9b35e7ba489194f65cd4f37833927de5aaeea6346314` | `7273d8b34fa688b4d1152b37bea86d97a6c83b4ca83686d379f05c1b6663d5b7` |
| `tools/rl/v985_fast_campaign.py` | `132023dc84c330a1f96801eceeafde50e0d096d034e7ae775d9405d8057b8b01` | `7a2b2f0978d6289e800165735e6a8a729d8ad49f6b83e0babe14a0ef9d1bb66d` |
| `tools/rl/v990_fast_rollout_audit.py` | `718b6a662fcf009cb9560ebf560623f82f91280d381564b7cbad9a8ed0ae012d` | `f151cad2a0d8fbca878612cb98d60fc569c118624bcc756bd7cbe89882488b7c` |
| `touhou_rl/training_arena/logic.py` | `ead0d21b0ad556df39534baf58896c174401e04060f71fbd82871ea6d7a5a86c` | `b4b135baf5b2124ae507ed19bda0a1e7e7122614ecb18f5d2f9b986b6b0e50a3` |

排查过程与结论：

1. 本机 `core.autocrlf=true`，工作树是 CRLF，直接算 SHA 会 15 条全部不符；这不是内容差异。
2. 改用 `git cat-file HEAD:<path>`（LF 原始 blob）复核，**11 条完全匹配**，证明其余 11 个文件一致、且冻结配置就是 LF 口径。
3. 对 4 个文件的 blob 依次尝试 LF、CRLF、去尾换行、加 BOM 四种形态，**均不等于冻结值** ⇒ 是**内容差异**，不是编码差异。
4. 这 4 个文件都在 `a4daed8`（“land the training-side work”，HEAD 的父提交）中首次入库，此后未再改动；HEAD 只是在其上加了文档。也就是说：**冻结时的训练端源码包含未入库的本地修改或更早的版本，这次落地进 Git 的字节与冻结值不同**。

影响：交接指南 §2 要求「正式验收还要按候选的冻结配置逐项核对源码 SHA」。在补齐这 4 个文件的冻结快照之前，**不能声称本检出等价于 26/32 那个冻结候选**；短跑即使跑通，也只能算“接口可用”，不能算“复现冻结 Phi 源码身份”。

## 4. 资产存在性：10 项全部缺失

| 期望路径 | 存在 | 说明 |
| --- | --- | --- |
| `.tmp_v1004_phase_release_20261130/th08-sim` | ✗ | 冻结引擎（期望 SHA `e941a003…c8e3c9`） |
| `.tmp_v1008_phase_feature_training_20261130/masked/policy.ts` | ✗ | Phi 权重（期望 SHA `e11c5a46…e9c3d67`） |
| `.tmp_v920_campaign_runtime_20261130/draw_reference/th08-sim` | ✗ | 绘制参考链（期望 `249cf84b…`） |
| `.tmp_v955_acceptance_registry_20261130/` | ✗ | 种子用途/曝光登记 |
| `.tmp_v1008_.../masked/development/campaign-35000/episode.json` | ✗ | 历史整局基线（仅迁移复现用，已曝光开发胜局） |
| `.tmp_v1008_.../masked/development/campaign-35000/trajectory.npz` | ✗ | 同上 |
| `.tmp_norm_r28_61_20261204` | ✗ | R28 训练数据（后续训练才需要） |
| `D:\v400-data\game\th08.dat`、`C:\v400-data\game\th08.dat`、`E:\v400-data\game\th08.dat` | ✗ | 游戏数据 |

仓库顶层 30 项中，匹配 `.tmp_v1004* / .tmp_v1008* / .tmp_v955* / .tmp_v920*` 的**目录与文件均为 0**。证据：`.tmp_mig_norm_01_20261208/assets.txt`。

需要的游戏数据四项（来自冻结配置的 `game_assets`）：

| 文件 | 期望 SHA-256 |
| --- | --- |
| `th08.dat` | `9d7edf43b8ddd347cbb641836f6b5050745dd936f688daebbf9382ca557043bb` |
| `thbgm.dat` | `2c2ef05f9ff6f43f752dae5da519a2477372c3f8875b7b44996a8f69fdad4d89` |
| `score.dat` | `147a7ef57e8082050bc691c634378065563f2e9e9ae6c128f1bb7c0ab23aa1c9` |
| `modern-files.txt` | `e2b3ffb132030b46ada9b1df210c44768415a2d08543b95b8005be59398dd27d` |

## 5. 阻塞项与解除所需的最小动作

| # | 阻塞 | 实测条件 | 解除所需 |
| --- | --- | --- | --- |
| B1 | **没有 Linux 运行时** | `wsl.exe --status` exit 50；Docker 不存在；引擎是 Linux ELF，Windows 侧无法执行 | 用户以**管理员** PowerShell 执行 `wsl --install -d Ubuntu`，**重启**后创建 Linux 用户；需要联网下载发行版 |
| B2 | **冻结资产全部缺失** | §4，10/10 不存在 | 用户私下把 §4 前 6 项与游戏数据四项复制到本机（建议先落到 `E:\Github\_transfer\`，再由训练端搬入 WSL 的 `/root/Touhou_RL` 与 `/root/v400-data`） |
| B3 | **冻结源码快照缺失** | §3，4 个文件内容不一致 | **已定位到原机 `.tmp_v1020_masked_identity_20261130/sources/`**：15 个文件与冻结 `source_sha256` 逐条一致（无缺、无多、无错），只需搬这 15 个小文件，见 [MIG-NORM-01-PREP.md](MIG-NORM-01-PREP.md) §5 |

B1 是本机唯一需要提权/重启的动作，训练端无法自行完成（AGENTS.md §7.2.6）。B2、B3 属于私有资产与交接决定，按 AGENTS.md §8.3 只能由用户显式提供。

## 6. 本阶段未做的事（不得当作已完成）

- 未安装 WSL、未安装任何 Linux 发行版或系统组件；
- 未启动 `th08-sim`，未生成任何 `th08.cfg`，未做静音核验（§9）；
- 未取得 `policy.ts`、游戏数据、种子登记，因此**没有**任何 Phi 复现、短跑或整局基线结果；
- 未做任何训练、采集或种子分配，旧 WP05 暂停状态未触碰。

## 7. 解除阻塞后的下一轮自动动作（已可按此执行）

1. WSL 就绪后：在 Ubuntu 内建 venv（NumPy/PyTorch/pytest），复跑 §2 的 `test_stability_panels.py`，再跑 `ldd th08-sim`、`test -w /dev/shm`，确认动态库齐全；
2. 资产到位后：按 §2 的资产 SHA 脚本逐项核对（引擎/权重/四项游戏数据），全部匹配才进入试跑；
3. 试跑：`v985_fast_campaign.py --backend phase522 --mode student --purpose parity --seeds 35000 --cap 256`，核验 `(frames, decisions, features) == (256, 128, 522)` 与 `require_muted(episode/game)`；
4. 整局基线：同参数 `--cap 180000`，期望 **135,808 帧 / 67,904 决策 / 完整通关**，与历史 `campaign-35000` 逐数组比对，并跑 `v990_fast_rollout_audit.py` 独立动作复算；
5. 以上全部通过后，才按 §4 起草第一张训练工单（第 5 关单次干预、三臂、6B 交还 Phi）。

## 8. 证据文件索引

均在 `E:\Github\Touhou_RL\.tmp_mig_norm_01_20261208\`（`.tmp_*/` 已被 Git 忽略，不进版本库）：

| 文件 | 内容 |
| --- | --- |
| `host.txt` / `repo.txt` / `python.txt` / `runtime.txt` | 主机、仓库、Python、Linux 运行时探测原始输出 |
| `sources.txt` / `sources_after_lf.txt` | 行尾归一前后的 15 条源码 SHA 核对 |
| `assets.txt` | 10 项资产存在性与顶层目录枚举 |
| `pytest.txt` / `pytest_after_env.txt` | 归一前后两次 pytest 输出（前次因缺 pytest 未收集） |
| `commands.tsv` / `commands_env.tsv` | 全部命令、退出码、时间戳 |
| `step2_verify_all.txt` | 4430 个文件工作树字节与 index 的 SHA-1 一致性校验 |
| `check_sources.py` | 源码核对脚本（可复跑） |
| venv 位置 | `E:\Github\Touhou_RL\.tmp_venv_handoff\`（pytest 9.2.0） |
