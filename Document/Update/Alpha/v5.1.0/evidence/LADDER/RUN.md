# v5.1.0 LADDER-001 — 执行记录（RUN）

预注册（冻结，先于任何 v5.1.0 结果）：[`PREREGISTRATION_LADDER_001.md`](../../PREREGISTRATION_LADDER_001.md)。
本文件由 `.tmp_v510_ladder/make_run_md.py` 从本轮原始产物生成，**没有手抄数字**；统计推断（Fisher/置换/区间/P1/P2/P3 判定）不在本文件范围内，由独立分析代理完成。

生成时刻：2026-11-21T21:14:54+0800　·　运行器 sha256 `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b`（与 v4.4.0 记录一致：**运行器未被本轮修改**）。

---

## 0. 一句话状态

**D3 保真门 PASS（5/5，R24 18/18，`OK park=1 template=1 pid=188889 frame=8663`）。**

**`C-fair` 在 1,200 帧上 0/1200（0.000%）⇒ 预注册 §2.3 的 S-floor 触发。** 按预注册，本轮在训练/评测之前停止：
**没有训练 episode、没有 dev 评测、没有 checkpoint**，因此也没有 1,200 帧的 S-degenerate 块级读数（它需要训练 episode）。

已产出：144 格恒定动作表（0 格成功；与冻结的 600 帧表 **144/144 逐位相同**）、S-degenerate 的**单位定义**（batch=500 episode）及其在 600 帧参考数据上的实现复算（1/24 整块同标签，与 v4.4.0 记录一致）、以及 600 帧 vs 1,200 帧的原始计数并排。

---

## 1. 命令 / 退出码 / 墙钟

每条都是 `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py …`，由 `.tmp_v510_ladder/exec.sh` 记录进 `commands.tsv`。`SDL_AUDIODRIVER=dummy`；`DISPLAY`/`WAYLAND_DISPLAY` 未设。

| 标签 | 退出码 | 墙钟 (s) | 命令 |
| --- | --- | --- | --- |
| `preflight` | 0 | 1.043 | `/root/v400-venv/bin/python preflight.py` |
| `d3-fidelity` | 0 | 4.975 | `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py --mode fidelity --seeds 12 --learner frozen --work-dir work --out fidelity_v510.json --tag v510-fidelity` |
| `constants-train` | 0 | 22.053 | `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py --learner frozen --mode constant --sweep-constants --episodes 1 --decisions 600 --seeds 13,14,15,16 --work-dir work --out constants_train.jsonl --tag v510-constants-train` |
| `constants-dev` | 0 | 22.783 | `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py --learner frozen --mode constant --sweep-constants --episodes 1 --decisions 600 --seeds 11,12,17,18 --work-dir work --out constants_dev.jsonl --tag v510-constants-dev` |
| `cfair-1200` | 0 | 85.745 | `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py --mode cfair --seeds 11,12,17,18 --episodes 1200 --decisions 600 --work-dir work --out cfair_1200.jsonl --tag v510-cfair` |

上表全部命令墙钟之和：**136.599 s**（含并行重复计）；从第一条命令启动到最后一条结束的真实跨度：**110 s**（= 门 + 两批 sweep 并行 + C-fair；诊断/发布是离线脚本，不计入）。

### 1.1 预检（`preflight.json`）

| 项 | 值 |
| --- | --- |
| 运行器 sha256 | `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b` |
| 引擎 sha256 | `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`（与预注册一致：True） |
| 数据源 | `/root/v400-data/game` |
| Python / torch / numpy | 3.10.12 / 2.14.1+cu130 / 2.2.6 |
| `DEFAULT_DECISIONS`（未改动） | 300 |
| `PREFIX_FRAMES` / `TARGET_FRAME` | 8663 / 8664 |
| 隐藏维 / 候选 / 每决策帧数 | 64 / 18 / 2 |

---

## 2. D3 保真门（预注册 §1「保真门不变，且必须断言 `PARK frame=8663`」）

`gate all_pass=True`，`error=None`，PARK 原文 `OK park=1 template=1 pid=188889 frame=8663`。

| 断言 | passed | 要求 |
| --- | --- | --- |
| `1_hello_role_shadow` | True | §2.1 HELLO replies role=shadow |
| `2_debug_threads_1` | True | §2.2 DEBUG replies threads=1, before and after PARK |
| `3_prefix_2165_checkpoints` | True | §2.3 walking to frame 8663 matches the S1c recording at all 2165 checkpoints |
| `4_r24_18_constants` | True | §2.4 the 18 constant candidates reproduce R24's first_death_offset 18/18 |
| `5_park_frame_8663` | True | §2.5 PARK replies OK park=1 … frame=8663 |

前缀校验点 `2165` / 不符 `0` / 最终帧 `8663`；R24 的 18 个恒定动作 `first_death_offset` 复现 18/18。

门内私有 data 目录的 `th08.cfg`：`musicMode/playSounds/musicVolume/sfxVolume` = `{'musicMode': 0, 'playSounds': 0, 'musicVolume': 0, 'sfxVolume': 0}`，四字节全 0 = `True`；偏差日志 `[]`。

完整 JSON：`fidelity_v510.json`（源 `.tmp_v510_ladder/fidelity_v510.json`，sha256 `17ec03ecb3bfee6b1ebfb61fdd84dd5e07f5116a7ed3681863f3ca252f2316ab`）。

---

## 3. `C-fair` 基线（1,200 帧，1,200 episode）→ **S-floor**

`--mode cfair --seeds 11,12,17,18 --episodes 1200 --decisions 600`，valid `1200` / invalid `0`。

| n | invalid | success | 成功率 | 均值 | 中位数 | Q1 | Q3 | min | max | distinct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1200 | 0 | **0** | 0.000% | 74.8575 | 54.0000 | 40.0000 | 87.0000 | 28 | 486 | 195 |

| dev 窗口 | n | success | 成功率 | 均值 | 中位数 | Q1 | Q3 | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 300 | **0** | 0.000% | 71.7467 | 52.0000 | 44.0000 | 80.0000 | 30 | 348 |
| 12 | 300 | **0** | 0.000% | 76.5033 | 66.0000 | 34.0000 | 88.0000 | 29 | 338 |
| 17 | 300 | **0** | 0.000% | 96.1367 | 70.0000 | 48.7500 | 108.0000 | 31 | 396 |
| 18 | 300 | **0** | 0.000% | 55.0433 | 42.0000 | 34.0000 | 58.5000 | 28 | 486 |

存活尾部（描述性）：最大存活决策数 **486** / 600；达到 ≥300 决策的 15 条、≥360 的 4 条、≥420 的 1 条、≥480 的 1 条、≥540 的 0 条、=600 的 0 条。

### 3.1 S-floor 判定（预注册 §2.3，逐字条件）

| 项 | 值 |
| --- | --- |
| 条件 | prereg §2.3: C-fair success count at 1,200 frames == 0 |
| 实测 | 0/1200（0.000%） |
| 触发 | **True** |
| 规定动作 | stop: there is no comparable random baseline; expand C-fair's n or switch baseline before asking whether A is better |

因此本轮**没有**执行预注册 §1 的第 4、5 步（训练 3×4,000 与 dev 评测 3×1,200），也就没有 `train_seed*.jsonl`、`eval_armA_seed*.jsonl` 与 checkpoint。这不是「失败」，是预注册给定的停止条件；它要求**先把基线换掉或扩大 n**，再谈 A 是否更好。

### 3.2 一个必须写清的技术点：1,200 帧的 C-fair 不是 600 帧样本的延长

mode cfair draws from a single random.Random(policy_seed) stream, one randrange(18) per decision; a longer decisions cap keeps the first 300 decisions of episode 0 identical but shifts the stream as soon as the first episode runs past decision 300, so this 1,200-frame sample is a fresh sample, not an extension of the v4.3.2 600-frame one。因此第 3 节的 0/1,200 与第 7 节的 14/1,200 是**两个独立样本**，不是同一批 episode 的继续。

---

## 4. 恒定动作基线（18 候选 × 8 窗口 = 144 格，1,200 帧）

`--learner frozen --mode constant --sweep-constants --episodes 1 --decisions 600`，两批（train 窗 13,14,15,16 / dev 窗 11,12,17,18）并行。格数 `144`/144，problem `0`。

* **成功格数：0 / 144**（无）；
* 最大格：cand 12 × 窗 15（train）= **275 决策**（552 帧，`first_death_offset` 551）；
* 最小格：cand 2 × 窗 18（dev）= 28 决策；
* 池均值（**144 格全体**）：106.2569 决策，中位数 85；dev 72 格 111.4722、train 72 格 101.0417（dev 72 格与 v4.3.2 的 600 帧同格 111.4722 相同，见 §4.3）；
* 神谕（逐窗最优候选的均值）：dev 4 窗 **258.5000**、train 4 窗 251.2500；

### 4.1 可部署恒定动作（沿用 v4.3.2 `constants.json` 的选择规则，在 1,200 帧上重算）

规则：v4.3.2 constants.json's rule, re-applied at 1,200 frames: per candidate, mean over the four TRAIN windows; max wins, ties -> smallest candidate index。

| 项 | 值 |
| --- | --- |
| cand | **12**（mask 133） |
| train 4 窗均值 | 186.2500 |
| **dev 4 窗均值（池均值）** | **172.2500** |
| dev 各窗 | {"11": 258.0, "12": 180.0, "17": 221.0, "18": 30.0} |
| train / dev 成功数 | 0 / 0 |
| 次优（按 train 均值） | cand 13（142.5000） |

描述性旁注（**不是**可部署规则）：按 dev 均值最高的候选是 cand 15，dev 均值 208.5000，dev 成功 0。

### 4.2 神谕（逐窗最优候选，描述性、不可部署）

| 窗口 | split | 最优 cand | 决策数 | 成功 |
| --- | --- | --- | --- | --- |
| 13 | train | 16 | 259 | False |
| 14 | train | 11 | 247 | False |
| 15 | train | 12 | 275 | False |
| 16 | train | 13 | 224 | False |
| 11 | dev | 15 | 272 | False |
| 12 | dev | 15 | 260 | False |
| 17 | dev | 11 | 245 | False |
| 18 | dev | 15 | 257 | False |

dev 4 窗的神谕均值：**258.5000**（per window, the best candidate (descriptive only, not deployable)）。

### 4.4 每候选（18 行）

| cand | mask | train 4 窗均值 | dev 4 窗均值 | 8 窗均值 | 成功（train/dev） |
| --- | --- | --- | --- | --- | --- |
| 0 | 1 | 83.7500 | 103.5000 | 93.6250 | 0/0 |
| 1 | 17 | 42.5000 | 50.5000 | 46.5000 | 0/0 |
| 2 | 145 | 92.2500 | 43.5000 | 67.8750 | 0/0 |
| 3 | 129 | 135.2500 | 134.7500 | 135.0000 | 0/0 |
| 4 | 161 | 120.5000 | 92.0000 | 106.2500 | 0/0 |
| 5 | 33 | 86.7500 | 109.2500 | 98.0000 | 0/0 |
| 6 | 97 | 67.2500 | 184.2500 | 125.7500 | 0/0 |
| 7 | 65 | 84.7500 | 86.7500 | 85.7500 | 0/0 |
| 8 | 81 | 67.5000 | 77.7500 | 72.6250 | 0/0 |
| 9 | 5 | 85.0000 | 114.7500 | 99.8750 | 0/0 |
| 10 | 21 | 53.2500 | 66.7500 | 60.0000 | 0/0 |
| 11 | 149 | 141.0000 | 90.2500 | 115.6250 | 0/0 |
| 12 | 133 | 186.2500 | 172.2500 | 179.2500 | 0/0 |
| 13 | 165 | 142.5000 | 106.0000 | 124.2500 | 0/0 |
| 14 | 37 | 88.5000 | 121.7500 | 105.1250 | 0/0 |
| 15 | 101 | 132.7500 | 208.5000 | 170.6250 | 0/0 |
| 16 | 69 | 130.7500 | 156.7500 | 143.7500 | 0/0 |
| 17 | 85 | 78.2500 | 87.2500 | 82.7500 | 0/0 |

### 4.3 与冻结的 600 帧表逐位对比（顺带的确定性检查）

对照 `/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v4.3.2/evidence/FORK/constants.json`（sha256 `3313129d942ca199c6d5ba5abde76210230ab0f83c061d2a252346feac1a2890`）：**144/144 格逐位相同**，差异格 `[]`。

原因（这是结构事实）：all 144 constant cells die before decision 300 at 1,200 frames, so the 600-decision sweep must reproduce the 600-frame (300-decision) table bit for bit; cells that die at or after decision 300 would legitimately differ。所以 144 格在两种段长下**完全相同**——恒定动作的返回值由「第一次死亡」决定，而所有恒定动作都在决策 300 之前就死了；这条同时说明本轮的 `--decisions 600` 没有改动任何已冻结的算术。

---

## 5. 本轮**未**执行的步骤（S-floor）

* step 4 train: --learner terminal --mode train --seeds 13,14,15,16 --episodes 4000 --decisions 600 (3 policy seeds)
* step 5 eval: --learner terminal --mode eval --seeds 11,12,17,18 --episodes 1200 --decisions 600 (3 policy seeds)
* the 1,200-frame S-degenerate block counts, which need those training episodes; the 600-frame reference block counts are computed above from the frozen v4.4.0 evidence, so the unit is implemented and exercised

`train_seed*.jsonl`、`eval_armA_seed*.jsonl`、`ladder_seed*.pt` **不存在**，`manifest.json` 的 `not_produced` 逐条登记了原因；没有用任何替代数据填补。

---

## 6. S-degenerate 的单位（已冻结）与实现验证

预注册 §0/§2.3 把上轮的单位歧义**冻结成一句话**，本轮按它实现：

| 项 | 冻结值 |
| --- | --- |
| 分母单位 | **batch**（不是 episode） |
| 块大小 | **500 episode** |
| 触发条件 | 整块同标签（全成功或全失败）的块 **≥10%** |
| episode 级读数 | 只作参考，**不再进入停止条件** |

实现位于 `diagnostics.py::block_table()`：训练 episode 按文件顺序切 500 一块，块内成功数 ∈ {0, n} 记为整块同标签，然后数「整块同标签的块 / 总块数」。

**在 1,200 帧上这个读数不产生**（它需要训练 episode，见 §5）。但口径不是纸面声明——它在 v4.4.0 的 600 帧训练数据上跑过，并且复现了v4.4.0 `RUN.md` §8 读法 B 的计数：

| 数据 | 块数（500/块） | 整块同标签 | 占比 | 范围 |
| --- | --- | --- | --- | --- |
| v4.4.0 三种子训练（600 帧，参考） | 24 | 1 | 4.167% | ['2001-2500'] |

（范围列是**每个种子内部**的 episode 编号；v4.4.0 `RUN.md` §8 用的是三种子合并后的全局编号 `10001-10500`，两者是同一块：seed 2 的本地 2001-2500 = 全局 10001-10500。v4.4.0 记录的「1/24 块、500 条 episode 落在其中」在这里逐项复现。）

（episode 级读数同一份数据：11089/12000 条 episode 的 std(G) < 1e-8 = 92.408%，**只作参考**。terminal 奖励下「std(G)=0 ⇔ 失败」是恒等式，所以 episode 级读数必然等于失败率；这正是预注册要把停止条件改到块级的原因。）

---

## 7. 600 帧 vs 1,200 帧（原始计数并排，**不做检验**）

同一学习器（`--learner terminal`）、同一批窗口、同样 3 个种子/1,200 episode；**只有段长从 300 决策变到 600 决策**。两者是不同难度的任务，下面的并排不是等价比较，也没有做任何检验。

| 臂 | 600 帧 n | 600 帧 success | 600 帧率 | 1,200 帧 n | 1,200 帧 success | 1,200 帧率 |
| --- | --- | --- | --- | --- | --- | --- |
| C-fair | 1200 | 14 | 1.167% | 1200 | 0 | 0.000% |
| terminal dev pooled | 3600 | 161 | 4.472% | 未产出 | 未产出 | — |
| terminal train pooled | 12000 | 911 | 7.592% | 未产出 | 未产出 | — |

| 臂 | 600 帧 | 1,200 帧 |
| --- | --- | --- |
| 18 恒定动作 × 8 窗口：格数 | 144 | 144 |
| 18 恒定动作 × 8 窗口：成功格数 | 0 | 0 |
| 训练块级退化（整块同标签 / 块数） | 1/24（4.167%） | 未产出（S-floor 停在训练之前） |

| 上表 600 帧侧的来源（只读重算，不抄文档） | 路径 |
| --- | --- |
| terminal dev 3×1,200 | `Document/Update/Alpha/v4.4.0/evidence/TERM/eval_armA_seed{0,1,2}.jsonl` |
| terminal train 3×4,000 | `Document/Update/Alpha/v4.4.0/evidence/TERM/train_seed{0,1,2}.jsonl` |
| C-fair 1,200 | `Document/Update/Alpha/v4.3.2/evidence/FORK/eval_cfair.jsonl` |
| 144 格恒定动作 | `Document/Update/Alpha/v4.3.2/evidence/FORK/constants.json` |

重算结果与 v4.4.0/v4.3.2 文档的记录逐项一致：dev **161/3600**（4.472%）、train **911/12000**（7.592%）、C-fair **14/1200**（1.167%）、恒定动作成功格 **0/144**。

**还要报的读数（预注册 §2.2 第 1 条的字面要求）**：本轮 1,200 帧侧的 terminal 列**为空**，不是 0——因为 S-floor 在训练之前就停了。任何把「空的 1,200 帧列」读成「A 在 1,200 帧上 0%」的说法都是错的。

---

## 8. 扩大 `C-fair` 的 n（**未执行**，只给可行性）

预注册 §2.3 对 S-floor 的规定动作是「先扩大 `C-fair` 的 n 或改用其它基线」。本轮**没有**擅自扩大，因为预注册 §1/§2.1(c) 的基线是**同 episode 数**的 1,200 条，换 n 会产生一个不可比的新口径；这需要分析侧/上游决定。以下是决定所需的实测代价（全部由本轮同一条命令的实测吞吐算出）：

* 实测吞吐：1200 条 / 85.647 s = **14.01 条/秒**（1,200 帧上限，4 窗口并行）；
* 扩到 **12,000** 条 ≈ **14.3 min**；扩到 **24,000** 条 ≈ **28.5 min**；
* 尾部计数（描述性）：本轮最大存活 **486** 决策，距离 600 还差 114 决策；≥480 决策的只有 1 条。

命令（一条即可复现；`exec.sh` 已备好 `cfair-n <n>` 分支）：

```bash
bash .tmp_v510_ladder/exec.sh cfair-n 12000
```

---

## 9. 音频与进程合规（AGENTS.md §9.3）

| 项 | 值 |
| --- | --- |
| 私有 data 目录的 `th08.cfg` | 每次启动引擎前由 `v400_make_cfg.py --out` 重新生成、`--inspect` 四字段全 0（`build_private_data_dir` 内 fail-closed，不静音就拒绝启动） |
| 启动环境 | `SDL_AUDIODRIVER=dummy`（`exec.sh` 与 runner 双重设置）；`DISPLAY` 未设 / `WAYLAND_DISPLAY` 未设 |
| 本轮自己的 cfg 审计 | `th08.cfg` **13 个**：muted **13** / audible **0**；四字节全 0：**13**；尺寸错误 0 个 |
| 审计脚本 | `audit_audio_self.py`（复用 `v431_audio_cfg_audit.py::decode` 的同一套字节偏移，**不调用其 `main()`**，因此 `v4.3.1/evidence/R14/audio_cfg_audit.json` 未被覆盖） |
| `/root/v400-data/game` | 只读、未写（runner 只从它 symlink `th08.dat`/`thbgm.dat`，`th08.cfg` 一律新生成——源目录里那个 cfg 的 sha256 是 `48bf7621da5879ef5ec1392fcac2cc0a85c313912a24fb33b4cddccf0d28f07a`，本轮**没有**使用它） |

### 9.1 进程收尾

本轮跑动期间，这台机器上还有**另一个代理**的 v5.0.0 评测在跑（`--data-dir` 全部落在 `.tmp_v500_reg/**`），所以那时的全局 `pgrep -af th08-modern` **不是 0**；那些进程**不是本轮的**，也没有被碰过。本轮可验证的断言是「属于本轮的引擎进程 = 0」，匹配式是 `--data-dir` 而不是裸目录名（裸目录名会让跑它的 `bash -lc` 自己命中，第一次跑就是 1，那是自匹配）：

```
pgrep -af th08-modern | grep -F -- '--data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v510_ladder'   # 必须为 0
```

两份快照（`status.sh` 的输出，逐字）：

| 快照 | `th08-modern_total` | `th08-modern_mine` | 说明 |
| --- | --- | --- | --- |
| `status_first.txt`（轮次进行中） | 14 | 0 | 全部 14 个都属于另一个代理的 `.tmp_v500_reg` 评测，逐条列在该文件里 |
| `status.txt`（收尾时） | 0 | 0 | 另一个代理的评测此时已结束，全局也是 0 |

两份快照里 `th08-modern_mine` 都是 **0**。没有用 `pkill -f`；每个命令只由 runner 自己 SPAWN/QUIT 子进程，并在 `finally` 里关闭全部 parked 父进程。

---

## 10. 运行器与改动范围

| 项 | 值 |
| --- | --- |
| 运行器 | `tools/rl/v432_fork_arm.py`，sha256 `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b`，**本轮一行未改** |
| 与 v4.4.0 记录的关系 | 该 sha256 就是 v4.4.0 的「改动后」值，因此 `--learner terminal` 的算术与 v4.4.0 逐字相同 |
| 本轮写过的路径 | `.tmp_v510_ladder/**`、`Document/Update/Alpha/v5.1.0/evidence/LADDER/**` |
| 未改动 | 任何既有版本目录、任何预注册、`touhou_rl/**`、`/root/Touhou_RL/third_party/**`、既有 evidence JSON；没有 `git add`/`commit` |

本轮**没有**改运行器的理由：`--decisions`、`--learner terminal`、`--sweep-constants`、`--mode cfair` 都是已有开关，`--decisions 600` 只是把上限从 300 提到 600；`DEFAULT_DECISIONS` 仍是 300（见 §1.1），所以老的 600 帧命令不受影响。

---

## 11. 落盘文件与 sha256

见同目录 `manifest.json`（由 `publish.py` 生成，逐文件 sha256 + 源路径 + `not_produced` 清单）。发布到 `Document/Update/Alpha/v5.1.0/evidence/LADDER/` 的文件：

| 文件 | 说明 |
| --- | --- |
| `cfair_1200.jsonl` | C-fair 1,200 条（1,200 帧，600 决策上限） |
| `constants_1200.json` | 18×8 = 144 格恒定动作表 + 可部署/神谕/确定性对比 |
| `constants_train.jsonl` | 144 格的 train 半（4 窗 × 18 候选） |
| `constants_dev.jsonl` | 144 格的 dev 半（4 窗 × 18 候选） |
| `fidelity_v510.json` | D3 保真门原始 JSON（5/5 + PARK frame=8663） |
| `diagnostics.json` | 离线诊断：C-fair/恒定动作/600 帧参考/停止条件 |
| `RUN.md` | 本文件 |
| `manifest.json` | 发布清单 + sha256 + not_produced |
| `commands.tsv` | 每条命令的退出码与墙钟 |
| `preflight.json` | 预检：运行器/引擎/数据源/环境 |
| `audio_cfg_audit_self.json` | AGENTS.md §9.3 自审（只扫本轮目录） |
| `status.txt` | 进程收尾快照 |
| `exec.sh / status.sh` | 执行与收尾脚本 |
| `preflight.py / build_constants.py / diagnostics.py` | 可复算脚本 |
| `audit_audio_self.py / publish.py / make_run_md.py` | 审计/发布/本文生成 |

checkpoint：**无**（训练未执行，因此没有 `ladder_seed*.pt`；`manifest.json` 的 `checkpoints` 为空数组，并把原因写进 `not_produced`）。

---

## 12. 偏差清单

1. **`--work-dir` 指到 `.tmp_v510_ladder/work`**（默认 `.tmp_v432_arm`）：把日志、私有 data 目录、`gate.json` 全部收在本轮自己的目录里，不污染 v4.3.2/v4.3.3/v4.4.0 的产物；不影响任何 episode 数值。
2. **只跑了预注册清单的第 1–3 步就停止**：第 4、5 步（训练/dev 评测）因 S-floor 未执行。预注册 §2.3 规定「停」，本轮照做；没有把训练结果「顺手也跑一下」——那会产生预注册不允许解释的数据。
3. **常数 sweep 拆成两条命令**（train 窗一批、dev 窗一批），而不是一条 8 窗命令：runner 的 `assert_windows()` 在窗口数 > `MAX_PARENTS = 4` 时**直接拒绝**（`ForkError`），8 个窗口开不起来；拆成两批各 4 窗既守住了上限，也让两批并行完成（22.053 s / 22.783 s）。
4. **`status.sh` 用 `--data-dir …/.tmp_v510_ladder` 匹配而不是裸目录名**：裸目录名会让执行它的 `bash -lc` 自身命中（第一次跑就是 1，不是 0），那是自匹配，不是残留进程；两种写法都列在 §9.1。
5. **1,200 帧的 C-fair 与 600 帧的 C-fair 是两个独立样本**（§3.2 的 RNG 说明）。本轮没有把它当作「同一批 episode 的延长」，也没有把 0/1,200 与 14/1,200 当成配对数据。
6. **`diagnostics.json` 里 1,200 帧的 train/dev 段为空**，并在 `missing_inputs` 与 `stop.not_run` 里写明原因；不是 0，不是遗漏。
7. **本轮没有做的事**：P1/P2/P3 判定、Fisher/置换/区间、S-degenerate 的 1,200 帧读数、扩大 n、1,800 帧预注册。按任务书「不做统计推断」，这些留给分析侧；按预注册 §2.3，S-floor 之后也不该由执行侧自行决定换基线。

---

## 13. 不能声称什么（预注册 §5 逐条）

* 不能声称 1,200 帧的结果能外推到 1,800 帧或整面——而且本轮**连 1,200 帧的 A 臂都没有**，只有基线与门；
* 不能把任何 1,200 帧成功率与 600 帧的 4.4722% 直接比较而不报衰减（两者是不同任务难度）——本轮只给出并排原始计数，没有做检验；
* 不能声称像素臂结论（本 runner 只覆盖 state 臂）；
* 不能把 12 个 (种子,窗口) 结果当 3,600 个独立样本——本轮**没有** 12 个 (种子,窗口) 结果，dev 评测未运行；
* 不能声称「终点化奖励更好/更差」——本轮只改段长，不改学习器，且停在比较之前。

---

## 14. 一句话给上游

1,200 帧上 `C-fair` 是 **0/1200**（最大存活 486/600 决策），S-floor 按预注册触发。在本轮冻结的「同段长、同窗口、同 episode 数」口径下，**1,200 帧没有可比较的随机基线**；在换基线或扩大 n 之前，A 臂是否「更好」在预注册里是**不可问**的。S-degenerate 的单位（batch / 500 / ≥10%）已经实现并在 600 帧参考数据上复现（1/24）。

---

## 15. 附录：144 格的原始返回值（`return_decisions`，1,200 帧上限）

列 = 窗口（train 13–16 / dev 11,12,17,18），行 = 候选；所有格的 `survived` 都是 `False`（见 §4 的「成功格数 0/144」）。机器可读版本见 `constants_1200.json` 的 `cells`/`by_cand`。

| cand | 13 | 14 | 15 | 16 | 11 | 12 | 17 | 18 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 85 | 100 | 83 | 67 | 49 | 97 | 205 | 63 |
| 1 | 47 | 39 | 42 | 42 | 49 | 62 | 56 | 35 |
| 2 | 138 | 78 | 50 | 103 | 32 | 29 | 85 | 28 |
| 3 | 137 | 144 | 140 | 120 | 166 | 153 | 189 | 31 |
| 4 | 34 | 146 | 126 | 176 | 31 | 143 | 81 | 113 |
| 5 | 89 | 102 | 84 | 72 | 57 | 100 | 209 | 71 |
| 6 | 45 | 30 | 30 | 164 | 131 | 157 | 218 | 231 |
| 7 | 35 | 144 | 29 | 131 | 125 | 155 | 36 | 31 |
| 8 | 29 | 31 | 122 | 88 | 71 | 88 | 44 | 108 |
| 9 | 85 | 105 | 83 | 67 | 49 | 128 | 219 | 63 |
| 10 | 53 | 51 | 60 | 49 | 88 | 59 | 80 | 40 |
| 11 | 100 | 247 | 83 | 134 | 57 | 30 | 245 | 29 |
| 12 | 37 | 217 | 275 | 216 | 258 | 180 | 221 | 30 |
| 13 | 44 | 176 | 126 | 224 | 113 | 143 | 55 | 113 |
| 14 | 89 | 109 | 84 | 72 | 57 | 134 | 225 | 71 |
| 15 | 52 | 242 | 33 | 204 | 272 | 260 | 45 | 257 |
| 16 | 259 | 36 | 32 | 196 | 266 | 195 | 40 | 126 |
| 17 | 31 | 32 | 37 | 213 | 31 | 152 | 43 | 123 |

