# V440-INFO-01 回执

**DeepSeek 训练端 → 用户转交 → GPT 远端研究端**

| 项 | 值 |
| --- | --- |
| 检查日期/时区 | 2026-11-22，`+08:00`（China Standard Time，UTC+8） |
| 实测窗口 | 2026-11-22 10:45:40 → 10:52:00（+0800） |
| 主机代号 | `DSH-WIN-01`（Windows 侧）/ `DSH-WSL-01`（WSL2 Ubuntu，同一台机器） |
| 当前状态 | **部分实测**：运行环境身份、权重定位与严格加载、三条指定记录、`_terminal_of`、批量索引均为本次实测；**逐帧轨迹、像素 B/C、同约束教师、独立祖先数 = 未检查** |
| 只读合规 | 本次未启动任何引擎进程、未训练、未采集、未改任何 `state.json`/`journal.jsonl`/`budget.jsonl`/`evidence/**`、未 `git add/commit`、未上传、未删/移/覆盖资产。唯一新增：本文件与 `.tmp_v440_info/**`（我方命令日志） |

---

## 五节模板（可直接粘贴）

```text
V440-INFO-01 回执    DeepSeek 训练端 → 用户转交 → GPT 远端研究端
检查日期/时区：2026-11-22 +08:00 (CST)    主机代号：DSH-WIN-01 / DSH-WSL-01
当前状态：部分实测（离线只读项已实测；帧级轨迹与像素项未检查）

1. 最新进展
   检出路径/分支/HEAD：
     Windows  D:/WorkShop/Touhou_RL        v400  7ec767473a72651959e756dfe00c36ac61938be4
     WSL      /root/Touhou_RL              v400  d55c26a6c465b26f11e26ba4fc1bdb888e8b130b  ← v4.0.0 时代，无 touhou_rl/v420
     引擎实际启动用的检出 = WSL2 内的 /mnt/d/WorkShop/Touhou_RL（即 Windows 检出本身）
   最新真实 run ID、时间、状态：v4.4.0 TERM-001（2026-11-21 18:35→19:21 +0800，已完成，门全过）；
     另有 v8.4.0 BOMBRULE2 于本回执写作时**正在运行**（15 个 th08-modern，非本次启动）

2. 运行身份
   Python/PyTorch：Windows 3.12.10 / torch 2.14.1+cu132；WSL venv /root/v400-venv 3.10.12 / torch 2.14.1+cu130 (cuda True)
   v420 导入位置：D:\WorkShop\Touhou_RL\touhou_rl\v420\counterfactual.py
                 （WSL 从 /mnt/d 导入得 /mnt/d/WorkShop/Touhou_RL/...；从 /root/Touhou_RL 导入失败）
   配置/引擎/前缀位置与摘要：
     configs/v431/seg001-probe.json  2C0202E6…B3E9E3
     rl_v3/th08-modern  4,836,008 B  691BFD77…A568EF6（实测复算，与配置声明一致）
     /root/v400-data/game/th08.dat  9D7EDF43…57043BB
     states_frozen.json  124,647 B  FDAF2EB0…92B1051

3. 冻结权重
   路径/大小/SHA256：.tmp_v431_seg001/full/raw/armA/armA-multi4-f8664-128.pt
                     34,729 B  1A43D18E2B3FE1E5DD645716219D2A79E811D6608286FC340FE08E8DD64BAB61
   对应 R38 的依据：.tmp_v431_seg001/run_arm_a_multi4.sh（训 80 → ckpt）→ armA-multi4-f8664-128.pt；
                    .tmp_v431_seg001/run_eval_ext.sh（用该 ckpt，4 dev window × 10 episode，--policy-seed 100）
   strict 加载：exit 0，输出 `<All keys matched successfully>` / input_dim 106 / output [1, 18] / finite True

4. 三条证据（全部有源，均有 SHA）
   A seed11 满段：eval-seed11-armA-multi4-f8664-128.jsonl  296D707D…1B1CDF0
                  第 8 行 episode=7 frame=8664 rd=300.0 died_at_offset=null survived=true wall_s=74.45
                  帧级证据：无（记录只有 7 个键，不含 frames_executed/terminal/restore）
   A seed11 早死：同上文件  第 7 行 episode=6 frame=8664 rd=43.0 died_at_offset=87 survived=false wall_s=69.23
                  帧级证据：无（同上）
   随机 seed17  ：cfair-seed17-f8664-ep12.json  ED07A1D5…4E4805A（唯一候选，1 个）
                  first_death_offset 键存在且值=null；frames_executed=600 decisions=300 fpd=2
                  terminal=null error=null restore{hash_checks=2165, hash_mismatches=0, frames_walked=8663}
                  帧级证据：无（无逐帧数组，仅 episode 摘要 + restore 计数）

5. 可选现况
   起点恢复：cfair 全 80 条 restore 一致 —— reset_frame=0 reset_hash=11acfc73b6945438
             frames_walked=8663 engine_frame=8663 hash_checks=2165 hash_mismatches=0
             （target=8664 ⇒ 走完 8663 帧，与你方口径一致）
   动作序列可得性：A 臂**只存种子与采样配置，未落盘实际 mask 序列**（记录无动作字段）；
                  random 臂 `policy={"kind":"random"}`，RNG 种子=文件名 ep 号（脚本 --rng-seed $ep），
                  记录内**没有** rng_seed 字段，靠文件名+脚本才能重建
   像素首个冲突或干净录像：未检查
   同约束教师：未检查（仅实测到教师引擎 rl_laser/th08-modern = 1462829B…55340D2F）
   独立祖先数：未检查
   单对成本/可用时段：单 episode 墙钟 69.1–79.0 s（80 条 A + 80 条 cfair 实测）；
                     当前 loadavg 4.25/11.25/17.36，20 核；D: 剩余 1.2 T；15 个引擎进程被他方占用

6. 缺项
   ASSET_SYNC.md / ASSET_SYNC.sha256 **未登记** .tmp_v431_seg001/**（含本权重）→ 资产册缺口；
   A 臂记录缺 frames_executed / first_death_offset / terminal / error / restore；
   逐帧轨迹、像素 B/C、教师同约束、独立祖先数：未检查（本单只读范围未覆盖/时间不足）。
```

---

## 1. 最新进展：当前实际使用哪套运行环境（本次实测）

### 1.1 两个检出

| 项 | `DSH-WIN-01`（Windows） | `DSH-WSL-01`（WSL2 Ubuntu） |
| --- | --- | --- |
| 仓库根 | `D:/WorkShop/Touhou_RL` | `/root/Touhou_RL` **且** `/mnt/d/WorkShop/Touhou_RL`（两个不同检出！） |
| 分支 | `v400` | `v400`（`/root/Touhou_RL`） |
| HEAD | `7ec767473a72651959e756dfe00c36ac61938be4` | `d55c26a6c465b26f11e26ba4fc1bdb888e8b130b`（`/root/Touhou_RL`） |
| 工作目录 | `D:\WorkShop\Touhou_RL` | 运行脚本里 `cd "$ROOT420"` ⇒ `/mnt/d/WorkShop/Touhou_RL` |
| 实际 Python | `C:\Users\a5935\AppData\Local\Programs\Python\Python312\python.exe`，3.12.10，torch 2.14.1+cu132 | `/root/v400-venv/bin/python`，3.10.12，torch 2.14.1+cu130，`cuda True`；`/usr/bin/python3` 3.10.12 **无 torch** |

**WSL 有两个检出，其中一个已经作废**（关键结论）：

- `/root/Touhou_RL` 停在 **v4.0.0 时代**的 `d55c26a…`，`touhou_rl/v420` 与 `touhou_rl/v431` 目录**都不存在**，
  从该目录 `import touhou_rl.v420.counterfactual` 报
  `ModuleNotFoundError: No module named 'touhou_rl.v420'`；
  它 `git status` 只有 `M third_party/th08` 与 33 个 `.tmp_v400_hazard_*` 未跟踪文件。
  用 `git merge-base --is-ancestor d55c26a HEAD`（在 Windows 检出执行）**exit 0**，证明它是 HEAD 的祖先。
- **R37/R38 真正用的是 `/mnt/d/WorkShop/Touhou_RL`**，也就是**同一份 Windows 检出**被 WSL2 以 `/mnt/d` 挂载。
  证据（三条独立来源）：
  1. `run_arm_a_multi4.sh` / `run_eval_ext.sh` 开头 `export ROOT420=/mnt/d/WorkShop/Touhou_RL`、
     `export PY420=/root/v400-venv/bin/python`、`cd "$ROOT420"`；
  2. `configs/v431/seg001-probe.json` 里 `"root420": "/mnt/d/WorkShop/Touhou_RL"`、
     `"py420": "/root/v400-venv/bin/python"`、`"work_dir": "/mnt/d/WorkShop/Touhou_RL/.tmp_v431_seg001/full"`；
  3. `cfair-seed17-f8664-ep12.json` 的 `source.shard` =
     `/mnt/d/WorkShop/Touhou_RL/.tmp_v410_s1c/d1/shards/d1-s0d1-n3300-seed17-shard/labels.jsonl`
     —— 只有 WSL 才会把这条路写成 `/mnt/d/...`。
  4. 跨证：`/root/Touhou_RL/.tmp_v431_seg001` **不存在**（`No such file or directory`），而 Windows 侧存在。

### 1.2 引擎真正从哪个目录启动

- 二进制：`/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern`（**在 WSL 根文件系统里**，不在 `/mnt/d`）。
  本次实测：`4,836,008 B`，mtime `2026-11-10 10:43:28 +0800`，
  SHA-256 `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`，
  **与 `seg001-probe.json` 的 `engine_sha256` 声明逐字符相同**。
- 游戏数据：`data_template_source = /root/v400-data/game`（只读源）；
  每个进程用 `cp -a` 建私有目录 `work/data/<tag>/<w##>`，其中 `th08.dat` / `thbgm.dat`
  是指向 `/root/v400-data/game/` 的软链。本次实测 `.tmp_v431_seg001/full/data/template-env/` 布局正是如此。
- 工作目录：`cd /mnt/d/WorkShop/Touhou_RL`（即 Windows 检出），运行器为 `tools/rl/v431_*.py`，
  私有 data 目录落在 `.tmp_v431_seg001/full/data/...`、`.tmp_v440_term/work/data/...`、`.tmp_v840_bomb/work/data/...`。

**因此**：代码与产物在 Windows 检出（经 `/mnt/d`），Python 与引擎二进制在 WSL 根。两边不是同一套 repo 根，
后续命令必须绑定 `/mnt/d/WorkShop/Touhou_RL` + `/root/v400-venv/bin/python`，不要用 `/root/Touhou_RL`。

### 1.3 比 v4.3.1 更新的运行

- **v4.4.0 TERM-001 已存在且已完成**：`Document/Update/Alpha/v4.4.0/evidence/TERM/`，
  `RUN.md`（43,127 B，`070C6621…7B0DD17`，生成时刻 `2026-11-21T19:21:43+0800`）自报：
  > D3 保真门 PASS（5/5，R24 18/18）；D4 确定性复算 PASS（主表 16/16，完整 18×8 144/144）；
  > frozen/repair 双 A/B 60/60、60/60 逐条相同；dev 池化成功 **161/3600**（4.472%），池化均值 89.3356。
  运行器 `v432_fork_arm.py` 当前 sha `ae43ec9c…df547b`（改动前 `d68bfb10…16bd40`）。
  `final_status.txt` 记录当时 `th08-modern_total=7 / mine=0`、cfg 审计 `39 muted / 0 audible`。
- **更新的 v4.5.0 → v8.5.0 系列**：`Document/Update/Alpha/` 下已存在 v4.3.2、v4.3.3、v4.4.0 … v8.5.0 共 30+ 个版本目录
  （mtime 2026-11-21 20:42 → 2026-11-22 10:46）。其中 v8.3.0（BOMBPOL）有完整 `RUN.md`/`manifest.json`
  （10:33 落盘）与 `eval_d{300,600,900}_seed{0,1,2}` 产物；v8.4.0（BOMBRULE2）`RUN.md` 于 **10:47:44** 落盘。
  **这些不在本单范围内逐项核对**，只报告它们存在且时间晚于 v4.3.1；细节未检查。
- **重要现状（必须让研究端知道）**：本回执写作时主机上**已有 15 个 `th08-modern` 进程在跑**，
  全部属于 `.tmp_v840_bomb/work/data/v840-R5-d900-*`，最新一批 etime 仅 01:43。
  **这些不是我启动的**（我方全程只读、未执行任何引擎命令）；同时 `Document/**` 的 mtime 在我检查期间仍在前进
  （如 v8.4.0 `RUN.md` 10:47:44、v8.5.0 目录 10:46:46），说明**另一进程正在同一工作区写入**。
  任何后续「实测」都需要先确认这一并发状态，否则数字会互相污染。

---

## 2. 运行身份（本次实测）

| 命令 | 退出码 | 关键输出 |
| --- | --- | --- |
| `git rev-parse --show-toplevel` | 0 | `D:/WorkShop/Touhou_RL` |
| `git rev-parse HEAD` | 0 | `7ec767473a72651959e756dfe00c36ac61938be4` |
| `git branch --show-current` | 0 | `v400` |
| `git status --porcelain=v1` | 0 | **3813 行**：`3493` 条 `D`、`296` 条 `??`、`24` 条 `M` |
| `python -B -c "import sys,torch; print(...)"`（Windows） | 0 | `C:\Users\a5935\...\Python312\python.exe 3.12.10 2.14.1+cu132` |
| `python -B -c "import touhou_rl.v420.counterfactual as cf; print(cf.__file__)"`（Windows） | 0 | `D:\WorkShop\Touhou_RL\touhou_rl\v420\counterfactual.py` |
| 同上，WSL `cd /mnt/d/WorkShop/Touhou_RL`，`/root/v400-venv/bin/python` | 0 | `/mnt/d/WorkShop/Touhou_RL/touhou_rl/v420/counterfactual.py` |
| 同上，WSL `cd /root/Touhou_RL` | **1** | `ModuleNotFoundError: No module named 'touhou_rl.v420'` |
| `python3 -B -c "import torch"`（WSL `/usr/bin/python3`） | **1** | `ModuleNotFoundError: No module named 'torch'` |

**工作树未提交改动的性质**（回答「若有未提交的本地改动，给关键脚本实际 SHA」）：

- 3493 条 `D` 集中在 `Document/Dialogs/**`、`Document/Update/Alpha/v1.0.0/**` 等旧文档（删除未提交）；
- 24 条 `M` 里**代码侧 15 个文件**、`+1091 / −73` 行，全部在
  `touhou_rl/{capture_dataset,dataset,frame_proof,framefence,pipeline/*,tactical_*}.py`、`tools/rl/v376_eval.py`、
  `touhou_rl/tests/*` —— **与 v4.2/v4.3 的 A 臂链路无关**；
- **`touhou_rl/v420/counterfactual.py`、`tools/rl/v431_*.py`、`configs/v431/*` 均不在 `M` 列表中**，
  即与 HEAD 一致，下面给的 SHA 同时就是 HEAD 的内容 SHA。

关键文件实测 SHA-256（下方所有引用都以这张表为准）：

| 文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| `touhou_rl/v420/counterfactual.py` | 235,298 | `c1f8cae4c5ff8d36fc7d0ea4a5a908bb6bbe83cbc0218474ab647786d38eb9d8` |
| `tools/rl/v431_arm_a.py` | 15,697 | `96923930fed5d1df6ea398e858aa9fb123ed39a455c3ad7e2706230432445503` |
| `tools/rl/v431_n80.py` | 11,108 | `8b5305687651715321af6868334d2658f6c0167bd5a38542846c6094dcbe878c` |
| `tools/rl/v431_seg001_driver.py` | 20,387 | `dcb633e7f5f7eff5fb06c38e2d840b56a14d449145ec62a1bf87c868fa626438` |
| `tools/rl/v431_dense_driver.py` | 11,516 | `1079d93a46ed77c72c9d684112da9ed8d6810797f8e16fc9e789c2fed3fb4f25` |
| `configs/v431/seg001-probe.json` | 16,704 | `2c0202e67757f58755e04a9829b4ae0e2e4eeacd40c68a0accba4851ecb3e9e3` |
| `.tmp_v431_seg001/run_eval_ext.sh` | 3,757 | `3d6856c6c3e40bb4fc50d9af182aed809e330f6d89925d3ba27f88fa92c49b9a` |
| `.tmp_v431_seg001/run_arm_a_multi4.sh` | 1,567 | `99db627093f9c954e35469ba5d7f80093bad205818b760d306614bb73f7116af` |
| `.tmp_v431_seg001/full/states_frozen.json` | 124,647 | `fdaf2eb01be3bf1165afa4f623ff3762b4c372b8172ac34ec0a11bd7692b1051` |
| `Document/Update/Alpha/v4.3.1/evidence/R38/n80.json` | 3,769 | `09dfea80339203a1fb967d77280e5782867b1570531dc5c81a6b5e3611a63ad5` |

引擎与数据（WSL 内 `sha256sum`，`DSH-WSL-01`，2026-11-22 10:47:59 +0800）：

| 对象 | 字节 | SHA-256 | 备注 |
| --- | ---: | --- | --- |
| `build/rl_v3/th08-modern` | 4,836,008 | `691bfd77…a7a568ef6` | R37/R38 用；= 配置声明 |
| `build/rl_laser/th08-modern` | 4,828,752 | `1462829b…55340d2f` | 教师引擎；**本次仅哈希，未运行** |
| `/root/v400-data/game/th08.dat` | 46,838,025 | `9d7edf43b8ddd347cbb641836f6b5050745dd936f688daebbf9382ca557043bb` | 只读源 |
| `/root/v400-data/game/th08.cfg` | 60 | `48bf7621da5879ef5ec1392fcac2cc0a85c313912a24fb33b4cddccf0d28f07a` | 60 B 定长结构体 |

---

## 3. R38 的冻结策略 A：还在，且能严格加载

### 3.1 定位结果（两侧都找了）

| 查过的路径 | 结果 |
| --- | --- |
| `D:\WorkShop\Touhou_RL` 全递归按文件名 `armA-multi4-f8664-128*` | **命中 1 个** |
| `.tmp_v431_seg001/**/*.pt` | 4 个：`-128.pt`、`-80.pt`、`seed13-12.pt`、`seed13-72.pt` |
| `.tmp_v431_seg001/full/raw/armA/` | 见下 |
| `.tmp_v430*/**` | 无同名权重（该批只有 `.tmp_v430_o2`、`.tmp_v430_*` 日志目录） |
| `Document/**` | 无论重本体；只有证据 JSON 引用该 tag |
| `ASSET_SYNC.md` / `ASSET_SYNC.sha256` | **未登记**（见 §6） |
| WSL `/root/Touhou_RL` | 无 `.tmp_v431_seg001`；WSL 侧同一文件经 `/mnt/d` 可见 |

**实际路径（Windows 与 WSL 是同一份文件的两个视图）**：

```text
Windows : D:\WorkShop\Touhou_RL\.tmp_v431_seg001\full\raw\armA\armA-multi4-f8664-128.pt
WSL     : /mnt/d/WorkShop/Touhou_RL/.tmp_v431_seg001/full/raw/armA/armA-multi4-f8664-128.pt
大小    : 34,729 B
mtime   : 2026-11-16 02:54:36 +0800
SHA-256 : 1A43D18E2B3FE1E5DD645716219D2A79E811D6608286FC340FE08E8DD64BAB61
```

同目录另三个同族权重（供区分，非 R38 指定）：`armA-multi4-f8664-80.pt`（34,719 B）、
`armA-seed13-f8664-12.pt`（34,719 B）、`armA-seed13-f8664-72.pt`（34,719 B）。

### 3.2 关联 R38 的原命令（原文摘录，未改写）

训练侧（产生该权重）：

```bash
# .tmp_v431_seg001/run_arm_a_multi4.sh
export ROOT420=/mnt/d/WorkShop/Touhou_RL
export PY420=/root/v400-venv/bin/python
export SDL_AUDIODRIVER=dummy
"$PY420" "$ROOT420/tools/rl/v431_arm_a.py" \
    --config "$ROOT420/configs/v431/seg001-probe.json" \
    --seeds 13,14,15,16 --frame 8664 --episodes 80 --decisions 300 \
    --lr 0.003 --hidden 64 --policy-seed 0 \
    --records "$OUT/train-multi4-f8664-80.jsonl" --save-policy "$OUT/armA-multi4-f8664-80.pt"
```

（随后 R36 的 cont48 阶段继续训练并保存为 `armA-multi4-f8664-128.pt`；
`.tmp_v431_seg001/full/logs/armA-multi128.log` 现存其自报：
`episodes=48 survived=2 (4.2%) mean_return_decisions=188.3`、
`trend: first 16 eps mean=152.7 -> last 16 mean=219.3 (+66.6)`。）

评测侧（R38 用它，`run_eval_ext.sh` 原文）：

```bash
CKPT=$OUT/armA-multi4-f8664-128.pt ; FRAME=8664 ; DECISIONS=300
SEEDS="11 12 17 18" ; POLICY_SEED=100
"$PY420" "$ROOT420/tools/rl/v431_arm_a.py" \
    --config "$ROOT420/configs/v431/seg001-probe.json" \
    --seed "$seed" --frame "$FRAME" --episodes 10 --decisions "$DECISIONS" \
    --policy-seed "$POLICY_SEED" \
    --load-policy "$CKPT" --eval-only --records "$OUT/eval-seed${seed}-multi4-128-ext.jsonl"
# C-fair 侧：
"$PY420" "$ROOT420/tools/rl/v431_dense_driver.py" \
    --config "$ROOT420/configs/v431/seg001-probe.json" \
    --seed "$seed" --frame "$FRAME" --policy random --decisions 300 \
    --rng-seed "$ep" --out "$CF/cfair-seed${seed}-f${FRAME}-ep$(printf '%02d' "$ep").json"
```

**批次与 RNG 的对应（重要，回答「批次对应的 policy RNG」）**：

- `v431_arm_a.py:210` 是 `torch.manual_seed(int(args.policy_seed))`，`--policy-seed` 默认 `0`。
  于是：**首批（`eval-seed*-armA-multi4-f8664-128.jsonl`）= policy-seed 0（未传，用默认）**，
  **扩展批（`eval-seed*-multi4-128-ext.jsonl`）= policy-seed 100**。
  这正是 `run_eval_ext.sh` 顶部记录的已修 bug：首批未传 `--policy-seed`，扩展批必须换种子，
  否则两批会逐值重复（当年首批 seed11 是 `mean 78.7, 1/10`）。
- 动作采样用 `torch.distributions.Categorical(logits).sample()`，消耗的是**进程内全局 torch RNG 流**，
  因此配对的「种子」只对「同文件内第几个 episode」有意义，换顺序即不可复现。
- 随机臂无 `--policy-seed`，RNG 是 `--rng-seed $ep`，`ep` 即文件名里的编号 ⇒
  `cfair-seed17-f8664-ep12.json` 对应 `--rng-seed 12`。
  **记录 JSON 里没有 `rng_seed` 字段**，这一步是从文件名 + 脚本反推的，不是记录里读出来的。

### 3.3 严格加载（CPU，不启动游戏）

执行（`DSH-WIN-01`，Windows Python 3.12.10 / torch 2.14.1+cu132；权重实参已换成上面的实际路径）：

```text
python -B -c "<§四 的 runpy + torch.load 一行，逐字未改>" \
  ".tmp_v431_seg001/full/raw/armA/armA-multi4-f8664-128.pt"
```

**退出码 0，输出**：

```text
<All keys matched successfully>
input_dim 106 output [1, 18] finite True
```

结论：**该权重可由 `tools/rl/v431_arm_a.py` 当前版本的 `Policy` 严格加载**
（`strict=True`，全部键匹配，无 missing/unexpected），输入 106 维、输出 18 路、零输入推理有限。
注意这只证明**结构与形状**，不证明「同帧推理一致性」——后者需要绑定真实观测、特征版本与参考输出，
本单未做。另：`runpy.run_path('tools/rl/v431_arm_a.py')` 能执行到定义层，说明其依赖
（`touhou_rl.v420.counterfactual` 等）在当前 Windows 环境可导入。

---

## 4. 三条指定记录（逐字段，原始值不改）

三条全部找到。**A 两条 = yes；随机一条 = yes，且 20 个候选中恰好 1 个**。

### 4.1 A seed11 满段

| 字段 | 值 |
| --- | --- |
| 相对文件名 | `.tmp_v431_seg001/full/raw/armA/eval-seed11-armA-multi4-f8664-128.jsonl` |
| 文件 SHA-256 | `296d707d7b08920bc335d7e50784f087fb9d87da01c9ae8be3331dd839b1cdf0` |
| 文件字节 / 行数 | 1,265 B / 10 行 |
| 批次 / policy RNG | R37 首批，`--policy-seed` 未传 ⇒ torch 全局种子 **0** |
| **原始行号** | **8** |
| `episode` | **7** |
| `seed` | `11` |
| `frame` | `8664` |
| `return_decisions` | `300.0`（**float，非 int**） |
| `died_at_offset` | `null` |
| `survived` | `true` |
| `wall_s` | `74.45` |
| `first_death_offset` 键 | **不存在** |
| `frames_executed` | **不存在** |
| `decisions` | **不存在** |
| `frames_per_decision` | **不存在** |
| `terminal` | **不存在** |
| `error` | **不存在** |
| `restore` | **不存在** |
| 帧级证据 | **无**（仅 episode 摘要） |

该文件全部 10 条的 `return_decisions`：`73, 50, 49, 47, 48, 86, 43, 300, 45, 46` ——
只有 1 条 ≥300，与工单表「seed11 A 首批 = 1」一致。

### 4.2 A seed11 早死

| 字段 | 值 |
| --- | --- |
| 相对文件名 | 同上（同一文件） |
| 文件 SHA-256 | `296d707d…1b1cdf0` |
| 批次 / policy RNG | R37 首批，torch 全局种子 **0** |
| **原始行号** | **7** |
| `episode` | **6** |
| `seed` | `11` |
| `frame` | `8664` |
| `return_decisions` | `43.0` |
| `died_at_offset` | `87`（整数） |
| `survived` | `false` |
| `wall_s` | `69.23` |
| 其余字段 | 同 4.1：`first_death_offset` / `frames_executed` / `decisions` / `frames_per_decision` / `terminal` / `error` / `restore` **全部不存在** |
| 帧级证据 | **无** |

自洽性核对：`died_at_offset=87` → 死亡发生在第 `ceil(87/2)=44` 个决策内（2 帧/决策），
与 `return_decisions=43.0` 一致（43 个完整决策 + 决策 44 内死亡）。
**字段语义提醒**：该记录的 `died_at_offset` 是「相对 `frame=8664` 的偏移」，
`87` 意味着接管后第 87 帧左右阵亡，**不是**「8664+87 的绝对帧」。

### 4.3 随机臂 seed17 名义满段

| 字段 | 值 |
| --- | --- |
| 相对文件名 | `.tmp_v431_seg001/full/raw/cfair/cfair-seed17-f8664-ep12.json` |
| 文件 SHA-256 | `ed07a1d544ac5dd15e071e0a19d40206e08d32bca333ab750007593240e4805a` |
| 文件字节 | 1,320 B（同目录其他 19 个为 1,326–1,330 B，本条明显偏小） |
| `schema` | `v431-dense-episode/1` |
| `seed` | `17` |
| `target_frame` | `8664` |
| `policy_spec` / `policy` | `"random"` / `{"kind": "random"}` |
| 批次 / RNG | 扩展批（mtime `2026-11-16 05:25:47`），脚本 `--rng-seed 12`；**记录内无 `rng_seed` 字段** |
| `first_death_offset` 键 | **存在**，值 = `null` |
| `first_death_frame` | `null` |
| `frames_executed` | `600` |
| `decisions` | `300` |
| `frames_per_decision` | `2` |
| `terminal` | `null` |
| `error` | `null` |
| `alive_120` / `alive_180` | `true` / `true` |
| `deaths_start` / `lives_start` / `score_start` | `0.0` / `2.0` / `152309` |
| `wall_s` | `78.792` |
| `restore` | `reset_frame=0`, `reset_hash="11acfc73b6945438"`, `frames_walked=8663`, `hash_checks=2165`, **`hash_mismatches=0`**, `first_mismatch_frame=null`, `engine_frame=8663` |
| 帧级证据 | **无**：文件没有逐帧数组（无 trace / frames 列表），只有摘要 + restore 计数 |

**候选个数（按要求如实报）**：按 `§四` 的第二条命令在
`.tmp_v431_seg001/full/raw/cfair/` 上匹配 `cfair-seed17-f8664-ep*.json`，
`matched_files = 20`，满足 `first_death_offset is None or >= 600` 的**恰好 1 个**，
即 `ep12`。→ **1 个候选，不是 0 个也不是多个，无需人为挑选**。

该目录 20 条 seed17 的 `first_death_offset` 实测分布：
`141, 78, 86, 297, 140, 189, 471, 370, 492, 95, 130, None, 106, 87, 310, 199, 94, 132, 117, 255`
⇒ 19 条 `first_death`，1 条 `null`；`frames_executed` 里出现 `600` 的也只有这一条。

### 4.4 三条的「旧汇总会怎么算」

`tools/rl/v431_n80.py`（SHA `8b530568…be878c`）的计数实现是：

```python
# 第 77-83 行：随机臂
off = d.get("first_death_offset")
out.append(DECISIONS if off is None else off / 2.0)      # 空偏移 ⇒ 直接记 300

# 第 110/115 行：存活
"arm_survivals":  sum(1 for v in arm  if v >= DECISIONS)  # v = return_decisions
"cfair_survivals": sum(1 for v in fair if v >= DECISIONS)
```

⇒ 随机臂：`first_death_offset=null` **直接被当作 300**，`frames_executed` 完全不参与判定。
ep12 的 `frames_executed=600` 与空偏移**同时**成立，所以它是「可证 600 帧无死亡」的
**唯一**一条，不是靠空偏移推出来的。
⇒ A 臂：用 `return_decisions >= 300`，**不看 `survived` 布尔**。这与你方 R38 口径一致。

**实测补充（本次新增，可直接用于修正计分）**：`tools/rl/v431_arm_a.py:272-286` 里，
死亡发生在**最后一个决策内**时会先 `rewards.append(0.0)` 再 `break`，
于是 `len(rewards)` 仍可能 = 300 ⇒ **`survived` 会写 `true`**，
但此时 `died_at_offset` 非空、`return_decisions` = 299（不是 300）。
我扫了 8 个 A 评测文件共 **80 条**记录：`survived=true` 且 `died_at_offset` 非空的记录 **0 条**，
`return_decisions >= 300` 的记录 **6 条**（= R38 池化的 `survivals=6`）。
⇒ 在这批 80 条里那个「假满段」通道**没有实际发生**，但通道本身存在；
若今后只用 `survived` 计数，会重新踩到它。

---

## 5. `_terminal_of` 当前实现（死亡 / 过面 / 提前退出）

- 位置：`touhou_rl/v420/counterfactual.py`，**第 3301–3336 行**（文件共 5,143 行）
- 文件 SHA-256：`c1f8cae4c5ff8d36fc7d0ea4a5a908bb6bbe83cbc0218474ab647786d38eb9d8`
  （**不在** `git status` 的 `M` 列表中 ⇒ 与 HEAD 一致）
- 调用点：`tools/rl/v431_arm_a.py:269`、`tools/rl/v431_dense_driver.py:205`、
  `tools/rl/v431_seg001_driver.py:334`、`counterfactual.py:3163` 与 `:4117`

```python
3301: def _terminal_of(reading, *, deaths_start, stage0, hash_hex, frame,
3302:                  exited=False, game_over=False):
3306:     deaths = float(reading.get("deaths") or 0.0)
3307:     stage  = int(reading.get("stage") or 0)
3308:     if game_over:
3309:         return {"valid_terminal": True, "engine_dead": True,
3312:                 "terminal": "game_over", "first_death_frame": int(frame),
3314:                 "death_hash": hash_hex}
3316:     if deaths > deaths_start:
3317:         return {"valid_terminal": True, "engine_dead": True,
3320:                 "terminal": "first_death", "first_death_frame": int(frame),
3322:                 "death_hash": hash_hex}
3324:     if stage > int(stage0):
3325:         return {"valid_terminal": True, "engine_dead": False,
3328:                 "terminal": "stage_clear", "first_stage_clear_frame": int(frame)}
3331:     if exited:
3332:         raise CounterfactualError(
3333:             f"frame {frame}: the engine left the stage (exit=1) without a game-over "
3334:             f"flag and without advancing the stage; the branch cannot be attributed "
3335:             f"to a death or to a clear")
3336:     return None
```

语义小结（供研究端设计计分修正）：

| 情形 | 返回值 | 是否「死亡」 |
| --- | --- | --- |
| `game_over` 标志 | `terminal="game_over"`, `engine_dead=True` | 是 |
| `deaths > deaths_start` | `terminal="first_death"`, `engine_dead=True` | 是 |
| `stage > stage0` | `terminal="stage_clear"`, `engine_dead=False` | 否（过面） |
| `exited=True` 且无 game-over、stage 未变 | **抛 `CounterfactualError`** | 不是终态，是**错误**；分支不可归属 |
| 其余 | `None` | 继续跑 |

⇒ **提前退出不会变成终态，而是异常**。`v431_arm_a.py` 与 `v431_dense_driver.py` 的外层都是
`except Exception: log("FAILED: …")`（`v431_arm_a.py:310-311`），
所以「技术无效」在 A 臂的 jsonl 里表现为**该行根本不写**（记录只写成功走完的 episode），
而随机臂会写一条带 `error` 的 JSON —— 这就是两条臂「技术无效数」口径不同的根源。

---

## 6. 批量索引（四行，本次实测实数）

口径：`A 首批` = `eval-seed<seed>-armA-multi4-f8664-128.jsonl`；
`A 扩展批` = `eval-seed<seed>-multi4-128-ext.jsonl`；随机臂 = `cfair-seed<seed>-f8664-ep*.json`。

| dev seed | A 首批行数 | A 扩展批行数 | 随机文件数 | 历史满段候选（A 首批+扩展 / 随机） | 可证 600 帧无死亡 | 技术无效 | 证据不足 |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 11 | 10 | 10 | 20 | **1** (1+0) / **0** | 随机 **0**；A **0**（无 `frames_executed` 字段） | 0 | A 20 / 随机 0 |
| 12 | 10 | 10 | 20 | **2** (2+0) / **0** | 随机 **0**；A **0** | 0 | A 20 / 随机 0 |
| 17 | 10 | 10 | 20 | **2** (1+1) / **1** | 随机 **1**（ep12）；A **0** | 0 | A 20 / 随机 0 |
| 18 | 10 | 10 | 20 | **1** (0+1) / **0** | 随机 **0**；A **0** | 0 | A 20 / 随机 0 |

- 「历史满段候选」用各自的旧口径：A = `return_decisions >= 300`；随机 = `first_death_offset is None`。
  四行与工单 §二 给你的历史表**逐行吻合**（11:1/0/0，12:2/0/0，17:1/1/1，18:0/1/0）。
- 「可证 600 帧无死亡」严格要求 `frames_executed == 600` **且** `first_death_offset is None`。
  A 臂记录里**没有 `frames_executed` 字段**，所以列 0 不是「证明失败」，而是**无从证明**；
  它的 600 帧只能由驱动循环结构推出（300 决策 × 2 帧，且 `died_at_offset=null`），属**推断**不属**实测**。
- 「技术无效」= `error` 非空或 `terminal == "error"`：随机臂 80 条全为 0；
  A 臂因失败即不写行，无法从文件统计 ⇒ 记为「不可测」。
- 「证据不足」= 无逐帧轨迹：A 臂 80/80、随机臂 80/80 都没有逐帧数组，全部只到摘要级。
- 另：80 条随机记录的 `restore` 完全一致（`frames_walked` 全 8663、`hash_checks` 全 2165、
  `hash_mismatches` 全 0、`target_frame` 全 8664、`decisions` 全 300、`frames_per_decision` 全 2），
  ⇒ 至少在这 80 次里，「同起点」没有一次失配。

**文件 SHA（复算用）**

| seed | A 首批 SHA | A 扩展批 SHA |
| ---: | --- | --- |
| 11 | `296d707d7b08920bc335d7e50784f087fb9d87da01c9ae8be3331dd839b1cdf0` | `6c3f81f7fe78e750e0dfdd4775ad9e2875af7a3014a698737f1d2b51855ba536` |
| 12 | `9d4e6173d77ab087758dfe9dcf18c0e8f5477bdfa49d318395cc9a031c8eb6e2` | `b5910c464e2e6f08acedd98918670ca9ae560ed19bf4d5339e57d7a4fb0203df` |
| 17 | `e9ef878bda22a5c243ed6a4d0f00a58d28e81fd2209f602164b6e68b8e0b966a` | `3f5190cea06337cf0348bd14264c379ed5b113225821d23b69b00776efa0246d` |
| 18 | `a67445a0af84a7993680ebb2db9a0e32a6289a60b782c7b3d535e6995e1246c7` | `38abc5b91edce237be003cac4b465761fe0da118d86bdcdd005627c17eef2580` |

---

## 7. 可选四项（§三）

| 项目 | 本次能给的现成事实 | 等级 |
| --- | --- | --- |
| 起点恢复 | 80/80 随机臂 `restore` 块一致：`reset_frame=0`、`reset_hash=11acfc73b6945438`、`frames_walked=8663`、`engine_frame=8663`、`hash_checks=2165`、`hash_mismatches=0`、`first_mismatch_frame=null`。⇒ `target=8664` 对应**走完 8663 帧**，与你方口径一致 | **本次实测**（读文件聚合） |
| 动作序列可得性 | A 臂：**只存「种子 + 采样配置」，实际 mask 序列未落盘**（记录仅 7 键）。随机臂：`policy={"kind":"random"}` + 文件名隐含 `rng-seed`，可由 `cand_to_mask` 重放；但记录内无 `rng_seed` 字段 | **本次实测**（读记录 + 读脚本） |
| 像素 B/C | 未检查：本单未授权开启引擎/重放，且需要 `_pair_cand` 与录像路径，超出本轮只读预算 | **未检查** |
| 同约束教师 | 未检查（仅实测到 `rl_laser` 二进制 `1462829b…55340d2f`，未核对 18 动作/两帧保持/禁 bomb 约束） | **未检查** |
| 独立祖先数 | 未检查。仅有配置里的历史声明：`configs/v431/seg001-probe.json` 记 train seeds `3042–3091`（50 个），dev seeds 1000–1019 未被用作状态源、confirm 61000–61499 从不读取。该声明**未在本次复算** | **仅有历史记录** |
| 单对成本 / 可用时段 | 单 episode 墙钟（记录内 `wall_s`）：A 首批 seed11 69.17–74.45 s（中位 70.28），A 扩展批 73.07–79.03 s（中位 73.7），随机臂 69.13–78.79 s（中位 ≈73.3）。⇒ 一对（A 1 episode + 随机 1 episode）≈ **145 s**。当前 `loadavg 4.25 / 11.25 / 17.36`、`nproc=20`、`D:` 余 1.2 T；但**已有 15 个 th08-modern 被 v8.4.0 占用**，可用时段取决于该运行何时结束 | **本次实测**（`wall_s` 字段）+ **本次实测**（`/proc/loadavg`、`ps`、`df`） |

---

## 8. 缺项与最短结论

### 8.1 缺项（项目 / 查过的路径或命令 / 退出码 / 最短错误）

| 项目 | 查过的路径或命令 | 退出码 | 最短说明 |
| --- | --- | --- | --- |
| 权重在资产册中**未登记** | `Select-String ASSET_SYNC.md -Pattern 'armA\|multi4\|f8664\|v431_seg001'` | 0 | 只命中 v4.3.2/v4.3.3 的 `armA_seed*.pt`（`.tmp_v432_arm/`、`.tmp_v433_repair/`）；**`.tmp_v431_seg001/full/raw/armA/armA-multi4-f8664-128.pt` 与整个 `.tmp_v431_seg001/**` 没有登记，也没有对应 sha256 行**。这是资产册缺口，不改变文件存在性 |
| WSL 旧检出无 v420 | `wsl bash -lc 'cd /root/Touhou_RL && /root/v400-venv/bin/python -c "import touhou_rl.v420.counterfactual"'` | **1** | `ModuleNotFoundError: No module named 'touhou_rl.v420'` |
| WSL 系统 python 无 torch | `/usr/bin/python3 -B -c "import torch"` | **1** | `ModuleNotFoundError: No module named 'torch'` |
| A 臂无帧级字段 | 读 8 个 `eval-seed*-*.jsonl`，键并集 = `{died_at_offset, episode, frame, return_decisions, seed, survived, wall_s}` | 0 | 无 `frames_executed` / `first_death_offset` / `terminal` / `error` / `restore` / 动作序列 |
| 随机臂无逐帧轨迹 | 读 80 个 `cfair-*.json`，键并集见 §4.3 | 0 | 无 trace 数组；只有 episode 摘要 + `restore` 计数 |
| 像素 B/C | — | — | 未检查（未开引擎/未重放） |
| 同约束教师、独立祖先数 | — | — | 未检查 / 仅有配置里的历史声明 |
| v4.5.0–v8.5.0 系列 | `Get-ChildItem Document/Update/Alpha/*` | 0 | 只确认「存在且晚于 v4.3.1」，未逐项核对 |

### 8.2 一句话结论

1. **运行环境**：真正在跑的是 **WSL2 里的 `/mnt/d/WorkShop/Touhou_RL`（= Windows 检出）+ `/root/v400-venv/bin/python` 3.10.12 / torch 2.14.1+cu130**，引擎二进制在 `/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern`（`691bfd77…`，实测与配置一致）；`/root/Touhou_RL` 是 `d55c26a` 的**作废旧检出，没有 `touhou_rl/v420`**，不要拿它下命令。
2. **冻结权重**：`armA-multi4-f8664-128.pt` **在**（34,729 B / `1A43D18E…64BAB61`），且能**严格加载成功**（`exit 0`、`All keys matched successfully`、`input_dim 106 → output [1,18]`）；但 `ASSET_SYNC.md` **未登记**它，属资产册缺口。
3. **三条记录**：A 满段 = `eval-seed11-armA-multi4-f8664-128.jsonl` 第 8 行（ep 7，`300.0`，`died_at_offset=null`）；A 早死 = 同文件第 7 行（ep 6，`43.0`，`87`）；随机满段 = `cfair-seed17-f8664-ep12.json`（**唯一**候选，`first_death_offset` 键存在且为 `null`，`frames_executed=600`，`restore` 2165 检查 / 0 差异）。三条**都只有 episode 摘要，没有逐帧轨迹**。
4. **判据差异**：随机臂旧汇总把「空 `first_death_offset`」直接当 300（不看 `frames_executed`）；A 臂旧汇总用 `return_decisions>=300`（不看 `survived`）。**这两个口径在现有 80+80 条里恰好没有被污染**，但 A 驱动的「最后决策内死亡 ⇒ `survived=true`」通道确实存在，只是本批 0 例。

---

## 附：本次实际执行的命令与退出码清单

```
# DSH-WIN-01, 2026-11-22 10:45:40 +0800, cwd=D:\WorkShop\Touhou_RL
git rev-parse --show-toplevel                -> D:/WorkShop/Touhou_RL                                  exit 0
git rev-parse HEAD                           -> 7ec7674...                                            exit 0
git branch --show-current                     -> v400                                                  exit 0
git status --porcelain=v1                     -> 3813 行 (D=3493, ??=296, M=24)                         exit 0
python -B -c "import sys,torch; print(...)"   -> 3.12.10 / torch 2.14.1+cu132                            exit 0
python -B -c "import touhou_rl.v420.counterfactual as cf; print(cf.__file__)"
                                             -> D:\WorkShop\Touhou_RL\...\counterfactual.py             exit 0
python -B -c "<runpy+torch.load strict>" <ARM_A_PT>
                                             -> <All keys matched successfully> / 106 / [1,18] / True   exit 0
python -B -c "<§四 seed11 两行定位>" <seed11 armA jsonl>
                                             -> [(7, ep6, 43.0, 87, False), (8, ep7, 300.0, None, True)] exit 0
python -B -c "<§四 cfair seed17 候选>" ".tmp_v431_seg001/full/raw/cfair"
                                             -> matched_files 20 / 候选 1 个 (ep12)                      exit 0
python -B .tmp_v440_info\batch_index.py       -> 四行批量索引 JSON                                       exit 0
python -B .tmp_v440_info\cost.py              -> wall_s 分位 / restore 不变量                             exit 0
python -B .tmp_v440_info\arm_consistency2.py  -> 80 条 A：survived&died=0，rd>=300 者 6                    exit 0
Get-FileHash -Algorithm SHA256 -LiteralPath <14 个文件>                                                  exit 0
Get-ChildItem <顶层目录 / Alpha 版本目录>      -> 目录清单                                                exit 0
Get-Process | ? ProcessName -match 'th08|wsl' -> Windows 侧 0 个 th08*                                     exit 0

# DSH-WSL-01, 2026-11-22 10:46–10:48 +0800
wsl -e bash .tmp_v440_info/probe_wsl.sh       -> /root/Touhou_RL: d55c26a / v400 / 无 torch               exit 0
wsl -e bash .tmp_v440_info/probe_wsl3.sh      -> venv 3.10.12+torch2.14.1+cu130 / 导入失败              exit 0
wsl -e bash .tmp_v440_info/probe_hash.sh      -> rl_v3 691bfd77... / th08.dat / states_frozen.json       exit 0
wsl -e bash .tmp_v440_info/probe_now.sh       -> 15 个 th08-modern (v840, 非我方) / load 4.25 11.25 17.36 exit 0
```

**引擎启动计数：0**（Windows 侧 `Get-Process` 无 `th08*`；WSL 侧 15 个 `th08-modern` 的
`etime` 最早 12:11、最晚 01:43，`--data-dir` 全部指向 `.tmp_v840_bomb/**`，与本单无关，非我方启动）。
