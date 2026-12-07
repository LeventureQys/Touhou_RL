# 训练迁移与 Agent 交接

这份指南用于在另一台 Linux x86-64 或 Windows WSL 设备上接续 **Touhou_RL 的 Normal 整局训练**。先读根目录的 [AGENTS.md](../../AGENTS.md) §1、§8–11，再按照本页顺序执行。研究端负责只读复核和工单，训练端按用户转交的授权执行。迁移可以先完成只读盘点，审批范围以本次工单为准。

截至 **2026-12-06**，保留基准 **Phi 正式开发为 26/32**，尚未取得 30/32 的开发资格。最近一轮第 5 关固定改向在四个训练用途留出中救回一局且无回退，学生仍跟随 Phi；终关阶段 67 的干预在已测败局上只推迟了死亡。接手先复现 Phi，再沿第 5 关前段干预做配对，保留 6B 的 Phi 控制。实验史与续行依据见 [开发指南](NORMAL_STABILITY_DEVELOPMENT_GUIDE_2026_12_05.md) 和 [资产索引末尾 §203–206](../../ASSET_SYNC.md#203-norm-l01-a-第-5-关首动作配对2026-12-06)。

## 1. 搬哪些东西

在目标机的 Linux 文件系统内检出自己有权访问的仓库或 fork，切到交接方给定的 **完整 commit**。用 `git rev-parse HEAD` 和 `git status --short` 核对。如果实验依赖未提交源码，单独交接其代码补丁或源码快照和 SHA。推荐用 Linux 检出保留原始文件字节，避免 CRLF 使冻结源码校验失败。Git 的 `third_party/th08` 子模块对应早期 Windows 引擎路线，当前整局训练用下表的独立 `th08-sim` 发布包。目标机先用小包完成验证，再迁移工单实际用到的历史数据。

| 要做什么 | 原主机资产及取用方式 |
| --- | --- |
| 启动冻结引擎 | 私下复制完整 `.tmp_v1004_phase_release_20261130/`，包含 `th08-sim`、源码归档、构建记录和 `release.json`。在新机给二进制执行权限。 |
| 提供真实游戏数据 | 本机合法提供 `th08.dat`、`thbgm.dat`。要复现 Phi，还需匹配的 `score.dat` 与 `modern-files.txt`。原主机位置为 WSL `/root/v400-data/game`，新机通过参数传路径。源目录当作只读输入，启动器为每个实例新建私有静音配置。 |
| 复跑 Phi | 复制 `.tmp_v1008_phase_feature_training_20261130/masked/policy.ts`。用 522 维 `PhaseLogicEnv`、两帧决策、确定性选动作跑纯 Phi。R28、NORM-L01/L02 的干预策略使用 576 维 `CampaignLogicEnv`，其前 522 维按原策略协议送给 Phi。模型和观测宽度须与入口匹配。 |
| 对齐一次历史整局 | 复制 `.tmp_v1008_phase_feature_training_20261130/masked/development/campaign-35000/` 的 `episode.json` 和 `trajectory.npz`。这是已曝光的开发胜局，仅作迁移复现。 |
| 接续采集、拟合或评估 | 复制真实 `.tmp_v955_acceptance_registry_20261130/` 和交接方最新的种子用途／曝光记录。保留已退役的 `panel-000.json`，核对完整注册目录的文件名与 SHA，多个设备使用同一份权威登记。另按当次工单带对应数据、前缀、回执、候选 checkpoint，若需续优化器则带同一轮的优化器、RNG 状态及批次游标。 |
| 做绘制参考一致性检查 | 另复制 `.tmp_v920_campaign_runtime_20261130/draw_reference/`，按冻结配置核对参考引擎 SHA。 |

Git/fork 只同步可提交的源码、配置、测试与文档。引擎、游戏文件、权重、轨迹及注册目录由用户选择私下迁移。先核对符号链接指向和实际文件，保留目录关系。旧脚本引用的仓库相对 `.tmp_*` 路径须在新机检出中可解析。历史 JSON 内的绝对路径先列出来，必要时恢复路径映射或按工单在新路径建立适配。保留已冻结的输入和证据字节。引擎若必须重编，优先取相应发布包的源码归档与构建身份，按新构建记录 SHA，重新走原生状态、观测与输入一致性检查。版本构建器的输入依赖见[模拟器说明](../../tools/simulator/README.md)和[阶段观测构建器](../../tools/simulator/build_phase.py)。

## 2. 只读预检

以下命令从新机的仓库根目录用 **Bash** 执行。每步检查退出码，失败时先保留错误和输出再排查。准备 Linux Python 虚拟环境，装有 NumPy、PyTorch 与 pytest。研究端现有 WSL 环境为 Python 3.10.12、NumPy 2.2.6、PyTorch 2.14.1+cu130。需要严格复现时，由交接方提供实际软件包清单和对应安装源。CPU 足够做以下检查，GPU 训练前另查该环境的 CUDA 可用性。Linux 必须有可写的 `/dev/shm`。预检和试跑用同一虚拟环境，保留 Python 断言。

```bash
# 替换成目标机的绝对路径后，进入仓库根目录运行
source /path/to/venv/bin/activate
export TOUHOU_BINARY="$PWD/.tmp_v1004_phase_release_20261130/th08-sim"
export TOUHOU_PHI="$PWD/.tmp_v1008_phase_feature_training_20261130/masked/policy.ts"
export TOUHOU_GAME="/path/to/local/th08-game"
export PYTHONPATH="$PWD"
unset PYTHONOPTIMIZE

git rev-parse HEAD
git status --short
uname -sm
test "$(uname -sm)" = 'Linux x86_64' && test -w /dev/shm && test -x "$TOUHOU_BINARY"
ldd "$TOUHOU_BINARY"
df -h . /dev/shm
python -B -c 'import sys, numpy, torch; print(sys.version, numpy.__version__, torch.__version__, "CUDA:", torch.cuda.is_available())'
testdir=$(mktemp -d)
python -B -m pytest -p no:cacheprovider --basetemp "$testdir" -q tests/test_stability_panels.py
```

核对 `test` 和 `ldd` 的输出及退出码。若动态库显示 `not found`，按目标发行版补齐对应运行库，再重查。种子单测使用临时登记，作用是检验代码。要判断迁移的实际资产是否齐全，继续用冻结配置验证字节。下面的核对会列出每个文件，对任一缺失或 SHA 偏差退出非零。

```bash
python -B - <<'PY'
import json
import os
from pathlib import Path
from touhou_rl.training_arena.logic import sha256

pin = json.loads(Path("configs/normal/phase_masked_development.json").read_bytes())
game = Path(os.environ["TOUHOU_GAME"])
assets = {
    Path(os.environ["TOUHOU_BINARY"]): pin["binary_sha256"],
    Path(os.environ["TOUHOU_PHI"]): pin["checkpoint_sha256"],
    **{game / name: digest for name, digest in pin["game_assets"].items()},
}
failed = False
for path, expected in assets.items():
    try:
        actual = sha256(path)
    except OSError as error:
        print(f"UNREADABLE {path}: {error}")
        failed = True
        continue
    matches = actual == expected
    print(f"{'OK' if matches else 'MISMATCH'} {actual} {path}")
    if not matches:
        print(f"  expected {expected}")
        failed = True
raise SystemExit(int(failed))
PY
```

冻结配置在这里提供资产预期 SHA，当前检出的源码身份用 Git commit、工作树差异及实际入口 SHA 报告。正式验收还要按候选的冻结配置逐项核对源码 SHA。另用 `sha256sum` 比较制品、注册表和历史记录。老面板原始 SHA 见 [ASSET_SYNC.sha256](../../ASSET_SYNC.sha256) 中 `.tmp_v955_acceptance_registry_20261130/panel-000.json` 的精确条目，后续面板以交接方的最新清单为准。全量 SHA 索引包含大量历史资产，新机只核对本次用到的路径。登记缺失时返回缺失条目，可继续已知种子的只读复算，暂停新采集和种子分配。

## 3. 在新机试跑冻结 Phi

取得相应运行授权且 §2 确认通过后，先跑一个实例和 256 帧，种子 35000 的用途固定为开发复现。这个入口显式接收引擎、数据与权重路径。每个实例在 `reset` 启动前生成并检查自己的 60 字节 `th08.cfg`，用 `SDL_AUDIODRIVER=dummy` 启动，初始化后再检查配置，短跑退出后执行下面的复查。静音要求适用于两次运行的所有实例。

```bash
export SDL_AUDIODRIVER=dummy
export TOUHOU_SMOKE=".tmp_training_handoff_$(date +%Y%m%d-%H%M%S)_$$"
python -B tools/rl/v985_fast_campaign.py \
  --binary "$TOUHOU_BINARY" --game "$TOUHOU_GAME" --checkpoint "$TOUHOU_PHI" \
  --out "$TOUHOU_SMOKE" --backend phase522 --mode student --purpose parity \
  --seeds 35000 --batch 1 --cap 256

python -B - <<'PY'
import json
import os
from pathlib import Path
from touhou_rl.training_arena.logic import require_muted

episode = Path(os.environ["TOUHOU_SMOKE"]) / "campaign-35000"
record = json.loads((episode / "episode.json").read_bytes())
assert (record["frames"], record["decisions"], record["observation_features"]) == (256, 128, 522)
assert record["start_stage"] == 0 and record["warm_prefix"] is None
assert record["end"] == "frame_cap" and not record["normal_cleared"]
print(require_muted(episode / "game"))
print("PhaseLogicEnv smoke OK: 256 frames, 128 decisions, 522 features")
PY
```

预期生成 `plan.json`、`results.json` 和该局的状态与动作记录。短跑应在帧上限退出，能力验收另计。短跑和静音复查均成功后，再用同一参数自然开局跑完该开发根，同时只读复算全部策略动作。

```bash
export TOUHOU_FULL="${TOUHOU_SMOKE}_full"
python -B tools/rl/v985_fast_campaign.py \
  --binary "$TOUHOU_BINARY" --game "$TOUHOU_GAME" --checkpoint "$TOUHOU_PHI" \
  --out "$TOUHOU_FULL" --backend phase522 --mode student --purpose parity \
  --seeds 35000 --batch 1 --cap 180000

python -B tools/rl/v990_fast_rollout_audit.py \
  --checkpoint "$TOUHOU_PHI" --sources "$TOUHOU_FULL/campaign-35000" \
  --out "${TOUHOU_FULL}_audit"
```

历史参考为 **135,808 帧、67,904 次两帧决策，完整通关**。用下列命令核对两份轨迹。它从资产索引验证历史文件，读取本次输出，比较数组内容并复查实际私有静音配置。

```bash
python -B - <<'PY'
import json
import os
from pathlib import Path
import numpy as np
from touhou_rl.training_arena.logic import require_muted, sha256

historical = Path(".tmp_v1008_phase_feature_training_20261130/masked/development/campaign-35000")
current = Path(os.environ["TOUHOU_FULL"]) / "campaign-35000"
names = ("episode.json", "trajectory.npz")
expected_paths = {str(historical / name) for name in names}
entries = {}
with Path("ASSET_SYNC.sha256").open(encoding="utf-8") as manifest:
    for line in manifest:
        digest, _, path = line.rstrip("\r\n").partition("  ")
        if path in expected_paths:
            entries[path] = digest
for name in names:
    path = historical / name
    assert sha256(path) == entries[str(path)], path
old, new = [json.loads((path / "episode.json").read_bytes()) for path in (historical, current)]
assert new["normal_cleared"] and new["decisions"] == 67904
assert sha256(current / "trajectory.npz") == new["trajectory_sha256"]
print(require_muted(current / "game"))
with np.load(historical / "trajectory.npz", allow_pickle=False) as a, \
     np.load(current / "trajectory.npz", allow_pickle=False) as b:
    for key in ("frame", "mask", "action", "features"):
        left, right = a[key], b[key]
        assert left.shape == right.shape, (key, left.shape, right.shape)
        mismatch = np.flatnonzero(np.any(left != right, axis=1) if left.ndim == 2 else left != right)
        assert not len(mismatch), (key, int(mismatch[0]), int(b["frame"][mismatch[0]]))
for key in ("reset_hash", "visited_stages", "frames", "final_state", "final_native_status"):
    assert old[key] == new[key], (key, old[key], new[key])
print("historical Phi parity OK:", new["frames"], new["decisions"], new["trajectory_sha256"])
PY
```

回执引用本次 `episode.json` 和独立动作复算的 `verification.json`。若有分歧，记录首个不同的帧、动作、观测或状态，核对资产、后端、依赖和决策间隔后才继续。单次开发根复现用于确认迁移，复现的开发根继续保持开发用途。

## 4. 从复现到第一项训练

1. **只收到代码。** 先跑无资产单测和只读盘点，交付缺失路径与所需 SHA。可以复核协议和已提供的证据，并起草训练工单。
2. **引擎、游戏文件、Phi 已齐。** 完成短跑和整局基线复核。授权采集后，先选经登记的训练根做第 5 关单次干预。固定 Phi、一个固定改向和一个学生选择器三臂对照，6B 统一交还 Phi，记录首次改键、进 6B 的生命/Bomb/P、完整原生终局以及原胜回退。一开始只选少量有原胜和原败对照的根，具备同根可复现收益再扩采。
3. **已带历史训练标签。** 可先验证梯度更新链路。下面的 R28 小规模试训读取三批真实后缀，按整颗种子留出，并将新模型写到唯一目录。运行前核对三个输入的 `plan.json`、`verification.json` 及其引用的 episode/trajectory，确认它们仍指向真实原生审计数据。原始路径和 SHA 从 [R28 资产记录](../../ASSET_SYNC.md#202-r28-本机原生采集与路线模型2026-12-04) 及索引取得。脚本还会核对实际面板文件哈希和轨迹哈希。只想接续其他模型时，改按该模型的工单选择已有训练入口。

```bash
# 需要实际训练授权、上述三批已审计数据及真实历史登记
fit_out=".tmp_training_handoff_r28_$(date +%Y%m%d-%H%M%S)_$$"
python -B -m tools.rl.normal_r28_route_fit --steps 25 --out "$fit_out" --paired \
  .tmp_norm_r28_61_20261204 .tmp_norm_r28_67_71_20261204 .tmp_norm_r28_61_win_20261204
```

对原批次，`verification.json` 应记录 8 个训练根、10 个起点、181 条原生终局和 225 次实际更新（8 折及一次全量，各 25 次），并给出 `route.ts` SHA 和整根留出的胜负。这个模型是路线打分器，运行前还须冻结实际触发、动作和交还策略的规则。R28 采集器及 [NORM-L01 入口](../../tools/rl/normal_l01_runtime.py)、[NORM-L02 入口](../../tools/rl/normal_l02_relay_preflight.py) 含历史路径、种子和证据 SHA。把它们作为复现入口或适配参考。适配时复用验证逻辑，传入新机资产路径和经登记的训练范围，在新目录先测最小真实闭环。

正式开发使用[固定 32 根协议](../../configs/normal/stability_expanded_protocol.json)。达到 **30/32** 且完成控制与原生审计后，才能用匹配的[验收入口](../../tools/rl/v1010_native_acceptance.py)和[最终协议](../../configs/normal/stability_protocol.json)分配两批各 32 个新根。不同机器接同一目标时，交接同一份种子暴露记录，指定一处进行最终分配，避免两份登记同时派出相同根。最终要求同一冻结策略合计 **61/64**、每批至少 **30/32**，另做两条完整输入的绘制参考逐帧核验。每局要求自然推进 **1 → 2 → 3 → 4B → 5 → 6B**、`gameCleared=1`、Ending 9、练习标志 0、续关数 0。已有失败面板的全部 64 根保持退役，旧 WP05 继续独立暂停。

## 5. 可以直接交给新设备 Agent 的首单

```text
编号 MIG-NORM-01　新机只读核验与训练交接
先读 AGENTS.md §1、§8–11 和 Document/ResearchRoute/TRAINING_HOST_HANDOFF.md。
按指南 §2 在本机验证源码、运行库、引擎、游戏文件、Phi 权重和种子登记。
记录本机找到的路径和实际 SHA，明确哪些来自历史记录。
本单范围为只读盘点和临时目录里的无引擎单测。
收到短跑或整局复现授权后，按 §3 逐步运行，用全新输出目录。
必须在每个实例启动前生成并核验私有 60 字节静音配置四字段全零，
显式设置 SDL_AUDIODRIVER=dummy，初始化后及退出后复核私有配置。
根据本次实测填写下一张 §4 工单所需的种子用途、配对策略及算力预算。
禁止覆盖已有资产和证据、恢复旧 WP05、分配最终种子或传输私有资产。
训练端由 DeepSeek 主代理按 AGENTS.md 派 DeepSeek Flash 执行并独立验收。
```

回执写明主机代号、北京时间、证据类型、commit 与工作树状态、Python／NumPy／PyTorch、资产实际路径与 SHA、命令与退出码。若做了真机试跑，再写明实例静音检查、帧数、原生结局和产物路径。若有阻塞，写明首个错误、对应文件或帧，以及还能独立推进的项。交接训练时把运行上限、预计输出路径、对应预算、整根留出和原胜保护条件写入下一张工单。
