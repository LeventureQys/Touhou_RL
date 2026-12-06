# v5.4.0 XLADDER-30S-001 — 执行记录（RUN）

预注册（冻结，先于任何 v5.4.0 结果）：[`PREREGISTRATION_XLADDER_30S_001.md`](../../PREREGISTRATION_XLADDER_30S_001.md)。
本文件由 `.tmp_v540_x30/py/make_run_md.py` 从本轮原始产物生成，**没有手抄数字**；统计推断（置换/Fisher/区间/P1–P4 判定）**不在本文件范围内**，由独立分析代理完成。**本轮零训练**：没有训练 episode、没有新 checkpoint、**没有改任何代码**。

生成时刻：2026-11-21T22:16:09+0800　·　运行器 sha256 `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b`（与 v4.4.0/v5.1.0/v5.2.0 记录一致，`preflight.json` 的 `runner_unchanged_vs_v520` 逐位比对为 `True`）；`S` 评测实现 sha256 `978c7cca4bb551509c30b1cae58967f1ceca21051bbb464b5f8c6e6744eb9420`（= v5.2.0 加了 `--decisions` 之后的那份，**本轮未再改**）。

---

## 0. 一句话状态

**D3 保真门 PASS（5/5，R24 18/18，`PASS: §2.1-§2.5 hold on this binary and data dir`）。** **ckpt 断言 PASS（6/6，与 v5.2.0 的 `ckpt_assertions.json` 以及上游登记表逐位相同）。**

* `C-fair` 基线 `B`（**本轮实测**，900 决策上限）：n=1200，均值 **74.8575**，中位数 **54.0000**，max **486**，达到 300 决策 **15** 条，达到 600 决策 **0** 条，满段 900 **0** 条。
* `T`（终点化 RL，`--learner terminal`）：n=3600，均值 **89.9475**，中位数 **46.0000**，达到 300 决策 **152** 条，达到 600 决策 **1** 条，满段 900 **0** 条，最长 **649** 决策。
* `S` stochastic（反事实监督，σ 采样）：n=3600，均值 **125.6944**，中位数 **54.0000**，达到 300 决策 **494** 条，达到 600 决策 **4** 条，满段 900 **0** 条，最长 **604** 决策。
* `S` greedy（反事实监督，argmax；**描述性**，每格只跑 1 条）：n=12，均值 **179.5000**，中位数 **162.0000**，达到 300 决策 **3** 条，满段 900 **0** 条，最长 **397** 决策。

> **`S-floor` 触发（预注册 §3）**：基线 `B` 的**达到 600 决策**条数 = 0。按冻结规则，`P2` 降级为「**≥1 条**即算超过」，并在报告中明确「基线为 0 ⇒ P2 只剩 1 bit」；**本轮不停止**（`P1`/`P3` 仍可判定）。

数据完整性自检（离线脚本）：**无问题**（逐文件 `decisions_cap=900`、行数按臂断言、`invalid=0`、行内 `ckpt_sha256` 与断言一致）。

**基线 `B` 与 v5.1.0 冻结的 600 决策基线逐字段相同**：IDENTICAL sample: no frozen C-fair episode reached 600 decisions, so raising the cap to 900 reproduces every episode record field for field（逐行比对 1200 行 × 13 个字段，差异 0 条；两份文件的 `decisions_cap` 分别是 [600] 与 [900]，`max_return` 都是 486）。这不是巧合，也不是重跑同一个文件：`C-fair` 的动作流是 `random.Random(policy_seed).randrange(18)` 的固定顺序，而 v5.1.0 的**没有任何一条** episode 活过 600 决策，所以把上限从 600 抬到 900 在数学上不可能改变任何记录。

---

## 1. 命令 / 退出码 / 墙钟

每条命令都是 `/root/v400-venv/bin/python …`（WSL Ubuntu，root），由 `.tmp_v540_x30/exec.sh` 记录进 `commands.tsv`。`SDL_AUDIODRIVER=dummy`；`DISPLAY`/`WAYLAND_DISPLAY` 未设。三个 `T` 策略种子**并行**（各自 4 个 parked 父进程、各自私有 data 目录）；三个 `S` 种子同样并行。

| 标签 | 退出码 | 墙钟 (s) | 起止 | 命令 |
| --- | --- | --- | --- | --- |
| `preflight` | 0 | 1.292 | 2026-11-21T22:01:43+08:00 → 2026-11-21T22:01:44+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/py/preflight.py` |
| `ckpt-assert` | 0 | 0.090 | 2026-11-21T22:01:47+08:00 → 2026-11-21T22:01:47+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/py/ckpt_assert.py` |
| `d3-fidelity` | 0 | 4.836 | 2026-11-21T22:01:48+08:00 → 2026-11-21T22:01:53+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --mode fidelity --seeds 12 --learner frozen --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/fidelity_v540.json --tag v540-fidelity` |
| `b-cfair` | 0 | 84.207 | 2026-11-21T22:01:57+08:00 → 2026-11-21T22:03:21+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --mode cfair --seeds 11,12,17,18 --episodes 1200 --decisions 900 --policy-seed 0 --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/cfair_1800.jsonl --tag v540-cfair` |
| `t-eval-seed2` | 0 | 190.810 | 2026-11-21T22:03:24+08:00 → 2026-11-21T22:06:35+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 2 --episodes 1200 --decisions 900 --load-policy /mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/eval_T_seed2.jsonl --tag v540-t-seed2` |
| `t-eval-seed0` | 0 | 245.252 | 2026-11-21T22:03:24+08:00 → 2026-11-21T22:07:29+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 0 --episodes 1200 --decisions 900 --load-policy /mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed0.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/eval_T_seed0.jsonl --tag v540-t-seed0` |
| `t-eval-seed1` | 0 | 263.492 | 2026-11-21T22:03:24+08:00 → 2026-11-21T22:07:47+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 1 --episodes 1200 --decisions 900 --load-policy /mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed1.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/eval_T_seed1.jsonl --tag v540-t-seed1` |
| `s-greedy-seed2` | 0 | 14.319 | 2026-11-21T22:09:17+08:00 → 2026-11-21T22:09:31+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v450_cf_label.py --mode eval --mode-kind greedy --seed 2 --episodes 1 --split dev --decisions 900 --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed2/round2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/eval_S_greedy_seed2.jsonl --tag v540-s-greedy-seed2` |
| `s-greedy-seed1` | 0 | 14.763 | 2026-11-21T22:09:17+08:00 → 2026-11-21T22:09:31+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v450_cf_label.py --mode eval --mode-kind greedy --seed 1 --episodes 1 --split dev --decisions 900 --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed1/round2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/eval_S_greedy_seed1.jsonl --tag v540-s-greedy-seed1` |
| `s-greedy-seed0` | 0 | 15.029 | 2026-11-21T22:09:17+08:00 → 2026-11-21T22:09:32+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v450_cf_label.py --mode eval --mode-kind greedy --seed 0 --episodes 1 --split dev --decisions 900 --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed0/round2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/eval_S_greedy_seed0.jsonl --tag v540-s-greedy-seed0` |
| `s-stochastic-seed1` | 0 | 252.281 | 2026-11-21T22:07:52+08:00 → 2026-11-21T22:12:05+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v450_cf_label.py --mode eval --mode-kind stochastic --seed 1 --episodes 300 --split dev --decisions 900 --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed1/round2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/eval_S_stochastic_seed1.jsonl --tag v540-s-stochastic-seed1` |
| `s-stochastic-seed2` | 0 | 275.911 | 2026-11-21T22:07:52+08:00 → 2026-11-21T22:12:28+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v450_cf_label.py --mode eval --mode-kind stochastic --seed 2 --episodes 300 --split dev --decisions 900 --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed2/round2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/eval_S_stochastic_seed2.jsonl --tag v540-s-stochastic-seed2` |
| `s-stochastic-seed0` | 0 | 319.570 | 2026-11-21T22:07:52+08:00 → 2026-11-21T22:13:12+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v450_cf_label.py --mode eval --mode-kind stochastic --seed 0 --episodes 300 --split dev --decisions 900 --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed0/round2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/eval_S_stochastic_seed0.jsonl --tag v540-s-stochastic-seed0` |
| `audio-audit-self` | 0 | 0.417 | 2026-11-21T22:13:14+08:00 → 2026-11-21T22:13:14+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/py/audit_audio_self.py --root /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30 --out /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/audio_cfg_audit_self.json` |
| `process-status` | 0 | 0.048 | 2026-11-21T22:13:14+08:00 → 2026-11-21T22:13:14+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/py/audit_audio_self.py --processes-only --root /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30 --out /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/status.json` |
| `audio-audit-self` | 0 | 0.509 | 2026-11-21T22:15:14+08:00 → 2026-11-21T22:15:14+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/py/audit_audio_self.py --root /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30 --out /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/audio_cfg_audit_self.json` |
| `process-status` | 0 | 0.059 | 2026-11-21T22:15:14+08:00 → 2026-11-21T22:15:14+08:00 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/py/audit_audio_self.py --processes-only --root /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30 --out /mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/status.json` |

上表全部命令墙钟之和：**1682.885 s**（含并行重复计）。

在飞并行说明：`t` 与 `s-stochastic`/`s-greedy` 各自是 3 个后台 runner；`run` 逐条把 rc/墙钟写进 TSV，父 shell 用 `wait` 汇总。基线 `b-cfair` 独占跑完（84 s 量级），`s-stochastic` 与 `s-greedy` 同批并行。

## 2. D3 保真门（预注册 §1 `S-fork`；`--mode fidelity --seeds 12 --learner frozen`）

`gate all_pass=True`，`error=None`，门墙钟 `4.091` s，`run_wall_s` `4.719` s。

| 断言 | passed | 要求 |
| --- | --- | --- |
| `1_hello_role_shadow` | True | §2.1 HELLO replies role=shadow |
| `3_prefix_2165_checkpoints` | True | §2.3 walking to frame 8663 matches the S1c recording at all 2165 checkpoints |
| `2_debug_threads_1` | True | §2.2 DEBUG replies threads=1, before and after PARK |
| `5_park_frame_8663` | True | §2.5 PARK replies OK park=1 … frame=8663 |
| `4_r24_18_constants` | True | §2.4 the 18 constant candidates reproduce R24's first_death_offset 18/18 |

前缀校验点 `2165` / 不符 `0` / 最终帧 `8663`；`reset_hash` `83d953750afaea5a`（期望 `83d953750afaea5a`），`post_park_parent` 的 8664 帧哈希 `3ee412312d87c336`（期望 `3ee412312d87c336`，match `True`）。R24 的 18 个恒定动作 `first_death_offset` 复现 18/18：`[195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520, 391, 304]`。

PASS 断言数 **5/5**。门内私有 data 目录的 `th08.cfg` 四字段全 0 = `True`（60 字节，sha256 `cc062cfbf9fd2c14…`，`{"musicMode": 0, "playSounds": 0, "musicVolume": 0, "sfxVolume": 0}`）；启动环境 `{"SDL_AUDIODRIVER": "dummy", "DISPLAY": null, "WAYLAND_DISPLAY": null}`。

## 3. ckpt 断言（预注册 §1 / §3 `S-ckpt`）

**主登记表 = v5.2.0 的** `Document/Update/Alpha/v5.2.0/evidence/XLADDER/ckpt_assertions.json`（任务书要求：6 份 sha256 必须与该文件逐位相同，其自身 sha256 `9782a842d91098650ab4ec332b5afcaa78a17b747da86684a06c10b08e9be383`）。另外**独立**从上游登记表重算一遍（`T` 从 v4.4.0 `RUN.md` §12 的 markdown 表，`S` 从 v4.5.0 `train_index.json` 的 `runs.seed{k}_round2.ckpt.sha256`），三方必须一致。

| 臂 | 种子 | 路径 | v5.2.0 登记 sha256 | 实测 sha256 | 与 v5.2.0 一致 | 与上游一致 | 匹配 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T | 0 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed0.pt` | `45915385dc6ea6bc1db3d66f8ab64817f2c34f7a016e09cce72b78a8a84ce195` | `45915385dc6ea6bc1db3d66f8ab64817f2c34f7a016e09cce72b78a8a84ce195` | True | True | True |
| T | 1 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed1.pt` | `5ddace76a5d3791c366308424694905b38cdeb5c3bd0b5a98700ba161436a191` | `5ddace76a5d3791c366308424694905b38cdeb5c3bd0b5a98700ba161436a191` | True | True | True |
| T | 2 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed2.pt` | `dd2b54c5d751062d0917e0fcb9c3d16c935ae26caac74843ee64494d6eabf8c4` | `dd2b54c5d751062d0917e0fcb9c3d16c935ae26caac74843ee64494d6eabf8c4` | True | True | True |
| S | 0 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed0/round2.pt` | `4abee069d087872e0a2d726cc975850d760e90a705ddcbee60ea91268e5e61dc` | `4abee069d087872e0a2d726cc975850d760e90a705ddcbee60ea91268e5e61dc` | True | True | True |
| S | 1 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed1/round2.pt` | `a93746bb5d123165e77e0271edfc1efcdb21931e9e2d706e5a22d613c5476ca4` | `a93746bb5d123165e77e0271edfc1efcdb21931e9e2d706e5a22d613c5476ca4` | True | True | True |
| S | 2 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed2/round2.pt` | `c69960fcbbd888e9b252d3fa685c22a6730f8dd637dcfc9edab45491d218fa01` | `c69960fcbbd888e9b252d3fa685c22a6730f8dd637dcfc9edab45491d218fa01` | True | True | True |

总判定：`all_match = True` — PASS: 6/6 checkpoints match the v5.2.0 registry and the upstream registries bit for bit。

### 3.1 运行器冻结与**并发改动**（`runner_watch.json`）

| 项 | 值 |
| --- | --- |
| 本轮 `preflight.py` 记录的运行器 sha256 | `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b` |
| 本轮**冻结副本**（pin 到自己目录） | `.tmp_v540_x30/tools_frozen/v432_fork_arm.frozen.py`，sha256 `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b`，与 preflight 一致 = `True` |
| **本轮结束后**磁盘上的运行器 | sha256 `cf8d38a42ecff34b9c734dc7d3ef359b57e6998a876fde299e8c164c212342fa`，105347 字节，mtime `2026-11-21T22:13:09+0800`，与本轮使用的不再相同 = `True` |
| `git diff --no-index` 摘要 | .../rl/v432_fork_arm.py}                           / 282 ++++++++++++++++++++-； 1 file changed, 279 insertions(+), 3 deletions(-) |
| `quantiles()` 是否逐字节相同 | `True`（619 vs 619 字节） |
| 本轮是否写过 `tools/rl/**` | **没有**（`wrote_to_tools_rl = False`） |
| 时间线 | the live file moved AFTER every engine command of this round had been launched, so no episode of this round ran the moved code |

说明：`tools/rl/v432_fork_arm.py` 在本轮 `preflight.py`（22:01:43）与本轮最后一条引擎命令启动（`s-stochastic`，22:07:52）时都是 `ae43ec9c…`；**22:13:09**（本轮所有引擎命令都已结束后）它被**同一检出里的另一个进程**重写成 `cf8d38a4…`（105,347 字节）。Python 进程在启动时就把模块编译进内存，所以本轮所有 episode 跑的是 `ae43ec9c…`；改动之后唯一再导入运行器的，是本轮自己的离线 `diagnostics.py`，它只用到 `quantiles()` 一个符号，而该函数在两版里**逐字节相同**（上面这一行就是证据），且本轮已改为从冻结副本导入。本轮**没有**编辑、也没有恢复这个文件——这条只记录，不修正。


## 4. 基线 `B`（`--mode cfair`，900 决策 / 1,800 帧上限，1,200 episode）

### 4.1 池化

| n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥150 | ≥300 | ≥450 | ≥600 | ≥750 | ≥900 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | 1200 | 74.8575 | 54.0000 | 40.0000 | 87.0000 | 28 | 486 | 104 | 15 | 1 | 0 | 0 | 0 |

### 4.2 每窗口（300 条/格）

| 窗口 | n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥150 | ≥300 | ≥450 | ≥600 | ≥750 | ≥900 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 300 | 71.7467 | 52.0000 | 44.0000 | 80.0000 | 30 | 348 | 21 | 4 | 0 | 0 | 0 | 0 |
| 12 | 300 | 76.5033 | 66.0000 | 34.0000 | 88.0000 | 29 | 338 | 23 | 3 | 0 | 0 | 0 | 0 |
| 17 | 300 | 96.1367 | 70.0000 | 48.7500 | 108.0000 | 31 | 396 | 51 | 6 | 0 | 0 | 0 | 0 |
| 18 | 300 | 55.0433 | 42.0000 | 34.0000 | 58.5000 | 28 | 486 | 9 | 2 | 1 | 0 | 0 | 0 |

### 4.3 与 v5.1.0 冻结基线的逐字段一致性

| 项 | 值 |
| --- | --- |
| 冻结文件 | `Document/Update/Alpha/v5.1.0/evidence/LADDER/cfair_1200.jsonl`（sha256 `0f612abd620ef39759554d4a809de135d2e4ec070f3d1c12244d6cc5bf864632`） |
| 本轮文件 | `.tmp_v540_x30/cfair_1800.jsonl`（sha256 `161566c796b06cd756e5cce7702b7fba91b784837f08b49bb14cf5c388d2b297`） |
| 比对字段 | `['episode', 'policy_seed', 'window', 'decision_frames', 'return_decisions', 'survived', 'frames', 'first_death_offset', 'first_death_frame', 'terminal', 'decisions_executed', 'invalid', 'arm_kind']` |
| 比对行数 | 1200 vs 1200 |
| 差异条数 | 0 |
| 判定 | IDENTICAL sample: no frozen C-fair episode reached 600 decisions, so raising the cap to 900 reproduces every episode record field for field |

## 5. `T`（终点化 RL，`--learner terminal`）：3,600 条 episode（900 决策上限）

### T 池化

| n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥150 | ≥300 | ≥450 | ≥600 | ≥750 | ≥900 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T | 3600 | 89.9475 | 46.0000 | 34.0000 | 107.0000 | 28 | 649 | 660 | 152 | 2 | 1 | 0 | 0 |

### T 每 (种子, 窗口)

| 种子 | 窗口 | n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥150 | ≥300 | ≥450 | ≥600 | ≥750 | ≥900 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 11 | 300 | 84.0233 | 70.0000 | 35.0000 | 88.0000 | 31 | 362 | 42 | 4 | 0 | 0 | 0 | 0 |
| 0 | 12 | 300 | 123.4200 | 99.5000 | 34.5000 | 172.0000 | 29 | 388 | 82 | 12 | 0 | 0 | 0 | 0 |
| 0 | 17 | 300 | 113.2433 | 55.0000 | 44.0000 | 181.2500 | 37 | 493 | 82 | 26 | 1 | 0 | 0 | 0 |
| 0 | 18 | 300 | 57.6600 | 32.0000 | 31.0000 | 35.2500 | 29 | 649 | 22 | 7 | 1 | 1 | 0 | 0 |
| 1 | 11 | 300 | 70.2900 | 45.0000 | 38.7500 | 60.0000 | 31 | 400 | 28 | 11 | 0 | 0 | 0 | 0 |
| 1 | 12 | 300 | 124.4500 | 98.5000 | 32.0000 | 165.7500 | 29 | 392 | 76 | 29 | 0 | 0 | 0 | 0 |
| 1 | 17 | 300 | 171.5400 | 186.5000 | 77.0000 | 246.0000 | 38 | 378 | 163 | 34 | 0 | 0 | 0 | 0 |
| 1 | 18 | 300 | 54.4467 | 32.0000 | 31.0000 | 39.0000 | 29 | 392 | 20 | 9 | 0 | 0 | 0 | 0 |
| 2 | 11 | 300 | 56.1000 | 45.0000 | 43.0000 | 50.2500 | 36 | 310 | 13 | 2 | 0 | 0 | 0 | 0 |
| 2 | 12 | 300 | 71.8933 | 40.0000 | 31.0000 | 93.0000 | 29 | 356 | 32 | 6 | 0 | 0 | 0 | 0 |
| 2 | 17 | 300 | 109.9167 | 62.5000 | 42.0000 | 177.2500 | 33 | 431 | 91 | 12 | 0 | 0 | 0 | 0 |
| 2 | 18 | 300 | 42.3867 | 36.0000 | 31.0000 | 40.0000 | 28 | 284 | 9 | 0 | 0 | 0 | 0 | 0 |

### T 每策略种子

| 种子 | n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥150 | ≥300 | ≥450 | ≥600 | ≥750 | ≥900 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1200 | 94.5867 | 56.0000 | 33.0000 | 113.0000 | 29 | 649 | 228 | 49 | 2 | 1 | 0 | 0 |
| 1 | 1200 | 105.1817 | 58.0000 | 34.0000 | 138.0000 | 29 | 400 | 287 | 83 | 0 | 0 | 0 | 0 |
| 2 | 1200 | 70.0742 | 44.0000 | 35.0000 | 61.0000 | 28 | 431 | 145 | 20 | 0 | 0 | 0 | 0 |

### T 每格条数（分子 = 达到阈值，分母 = 该格 n）

**达到 300 决策**

| 种子 \ 窗口 | 11 | 12 | 17 | 18 |
| --- | --- | --- | --- | --- |
| 0 | 4/300 | 12/300 | 26/300 | 7/300 |
| 1 | 11/300 | 29/300 | 34/300 | 9/300 |
| 2 | 2/300 | 6/300 | 12/300 | 0/300 |

**达到 600 决策**

| 种子 \ 窗口 | 11 | 12 | 17 | 18 |
| --- | --- | --- | --- | --- |
| 0 | 0/300 | 0/300 | 0/300 | 1/300 |
| 1 | 0/300 | 0/300 | 0/300 | 0/300 |
| 2 | 0/300 | 0/300 | 0/300 | 0/300 |

## 6. `S` stochastic（反事实监督，σ 采样）：3,600 条 episode（900 决策上限）

### S stochastic 池化

| n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥150 | ≥300 | ≥450 | ≥600 | ≥750 | ≥900 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S_stochastic | 3600 | 125.6944 | 54.0000 | 37.0000 | 164.0000 | 29 | 604 | 969 | 494 | 141 | 4 | 0 | 0 |

### S_stochastic 每 (种子, 窗口)

| 种子 | 窗口 | n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥150 | ≥300 | ≥450 | ≥600 | ≥750 | ≥900 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 11 | 300 | 69.4967 | 43.0000 | 36.0000 | 48.2500 | 31 | 572 | 26 | 12 | 5 | 0 | 0 | 0 |
| 0 | 12 | 300 | 260.1067 | 179.0000 | 130.0000 | 424.0000 | 30 | 604 | 191 | 106 | 46 | 2 | 0 | 0 |
| 0 | 17 | 300 | 195.0133 | 121.5000 | 62.0000 | 358.0000 | 36 | 572 | 148 | 108 | 11 | 0 | 0 | 0 |
| 0 | 18 | 300 | 55.5167 | 34.0000 | 32.0000 | 40.0000 | 29 | 574 | 15 | 9 | 5 | 0 | 0 | 0 |
| 1 | 11 | 300 | 63.2967 | 48.0000 | 43.0000 | 54.0000 | 31 | 474 | 16 | 5 | 1 | 0 | 0 | 0 |
| 1 | 12 | 300 | 143.0567 | 104.5000 | 36.0000 | 161.2500 | 30 | 577 | 84 | 41 | 21 | 0 | 0 | 0 |
| 1 | 17 | 300 | 188.4233 | 108.5000 | 52.0000 | 354.0000 | 40 | 601 | 139 | 92 | 16 | 1 | 0 | 0 |
| 1 | 18 | 300 | 48.5600 | 34.0000 | 31.0000 | 40.0000 | 29 | 517 | 10 | 6 | 4 | 0 | 0 | 0 |
| 2 | 11 | 300 | 59.6867 | 37.0000 | 32.0000 | 45.0000 | 30 | 486 | 20 | 12 | 2 | 0 | 0 | 0 |
| 2 | 12 | 300 | 177.9533 | 148.0000 | 125.0000 | 208.0000 | 36 | 584 | 145 | 21 | 6 | 0 | 0 | 0 |
| 2 | 17 | 300 | 174.5567 | 118.5000 | 51.0000 | 246.2500 | 35 | 602 | 142 | 71 | 23 | 1 | 0 | 0 |
| 2 | 18 | 300 | 72.6667 | 35.0000 | 32.0000 | 78.2500 | 29 | 534 | 33 | 11 | 1 | 0 | 0 | 0 |

### S_stochastic 每策略种子

| 种子 | n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥150 | ≥300 | ≥450 | ≥600 | ≥750 | ≥900 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1200 | 145.0333 | 62.0000 | 37.0000 | 185.2500 | 29 | 604 | 380 | 235 | 67 | 2 | 0 | 0 |
| 1 | 1200 | 110.8342 | 51.0000 | 36.0000 | 116.0000 | 29 | 601 | 249 | 144 | 42 | 1 | 0 | 0 |
| 2 | 1200 | 121.2158 | 67.0000 | 37.0000 | 170.2500 | 29 | 602 | 340 | 115 | 32 | 1 | 0 | 0 |

### S_stochastic 每格条数（分子 = 达到阈值，分母 = 该格 n）

**达到 300 决策**

| 种子 \ 窗口 | 11 | 12 | 17 | 18 |
| --- | --- | --- | --- | --- |
| 0 | 12/300 | 106/300 | 108/300 | 9/300 |
| 1 | 5/300 | 41/300 | 92/300 | 6/300 |
| 2 | 12/300 | 21/300 | 71/300 | 11/300 |

**达到 600 决策**

| 种子 \ 窗口 | 11 | 12 | 17 | 18 |
| --- | --- | --- | --- | --- |
| 0 | 0/300 | 2/300 | 0/300 | 0/300 |
| 1 | 0/300 | 0/300 | 1/300 | 0/300 |
| 2 | 0/300 | 0/300 | 1/300 | 0/300 |

## 7. `S` greedy（反事实监督，argmax；描述性）：12 条 episode（900 决策上限，每格 1 条）

### S greedy 池化

| n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥150 | ≥300 | ≥450 | ≥600 | ≥750 | ≥900 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S_greedy | 12 | 179.5000 | 162.0000 | 53.7500 | 292.2500 | 31 | 397 | 6 | 3 | 0 | 0 | 0 | 0 |

### S_greedy 每 (种子, 窗口)

| 种子 | 窗口 | n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥150 | ≥300 | ≥450 | ≥600 | ≥750 | ≥900 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 11 | 1 | 102.0000 | 102.0000 | 102.0000 | 102.0000 | 102 | 102 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0 | 12 | 1 | 397.0000 | 397.0000 | 397.0000 | 397.0000 | 397 | 397 | 1 | 1 | 0 | 0 | 0 | 0 |
| 0 | 17 | 1 | 366.0000 | 366.0000 | 366.0000 | 366.0000 | 366 | 366 | 1 | 1 | 0 | 0 | 0 | 0 |
| 0 | 18 | 1 | 32.0000 | 32.0000 | 32.0000 | 32.0000 | 32 | 32 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 11 | 1 | 60.0000 | 60.0000 | 60.0000 | 60.0000 | 60 | 60 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 12 | 1 | 279.0000 | 279.0000 | 279.0000 | 279.0000 | 279 | 279 | 1 | 0 | 0 | 0 | 0 | 0 |
| 1 | 17 | 1 | 332.0000 | 332.0000 | 332.0000 | 332.0000 | 332 | 332 | 1 | 1 | 0 | 0 | 0 | 0 |
| 1 | 18 | 1 | 38.0000 | 38.0000 | 38.0000 | 38.0000 | 38 | 38 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 11 | 1 | 31.0000 | 31.0000 | 31.0000 | 31.0000 | 31 | 31 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 12 | 1 | 236.0000 | 236.0000 | 236.0000 | 236.0000 | 236 | 236 | 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | 17 | 1 | 59.0000 | 59.0000 | 59.0000 | 59.0000 | 59 | 59 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 18 | 1 | 222.0000 | 222.0000 | 222.0000 | 222.0000 | 222 | 222 | 1 | 0 | 0 | 0 | 0 | 0 |

### S_greedy 每策略种子

| 种子 | n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥150 | ≥300 | ≥450 | ≥600 | ≥750 | ≥900 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 4 | 224.2500 | 234.0000 | 84.5000 | 373.7500 | 32 | 397 | 2 | 2 | 0 | 0 | 0 | 0 |
| 1 | 4 | 177.2500 | 169.5000 | 54.5000 | 292.2500 | 38 | 332 | 2 | 1 | 0 | 0 | 0 | 0 |
| 2 | 4 | 137.0000 | 140.5000 | 52.0000 | 225.5000 | 31 | 236 | 2 | 0 | 0 | 0 | 0 | 0 |

### S_greedy 每格条数（分子 = 达到阈值，分母 = 该格 n）

**达到 300 决策**

| 种子 \ 窗口 | 11 | 12 | 17 | 18 |
| --- | --- | --- | --- | --- |
| 0 | 0/1 | 1/1 | 1/1 | 0/1 |
| 1 | 0/1 | 0/1 | 1/1 | 0/1 |
| 2 | 0/1 | 0/1 | 0/1 | 0/1 |

**达到 600 决策**

| 种子 \ 窗口 | 11 | 12 | 17 | 18 |
| --- | --- | --- | --- | --- |
| 0 | 0/1 | 0/1 | 0/1 | 0/1 |
| 1 | 0/1 | 0/1 | 0/1 | 0/1 |
| 2 | 0/1 | 0/1 | 0/1 | 0/1 |

## 8. 满段 900 决策（1,800 帧）的逐条清单

合计 **0** 条；按臂：`{"B": 0, "T": 0, "S_stochastic": 0, "S_greedy": 0}`。

（本轮**没有**任何 episode 走满 900 决策，因此清单为空。）

### 8.1 达到 600 决策（1,200 帧）但未满段的 episode（`P2` 的分子，逐条）

合计 **5** 条；按臂：`{"B": 0, "T": 1, "S_stochastic": 4, "S_greedy": 0}`。（满段 900 的条数是 0，所以这张表就是全部 ≥600 的行。）

| 臂 | 种子 | 窗口 | episode | return_decisions | frames | survived | terminal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S_stochastic | 0 | 12 | 52 | 600 | 1202 | False | first_death |
| S_stochastic | 0 | 12 | 76 | 604 | 1209 | False | first_death |
| S_stochastic | 1 | 17 | 1 | 601 | 1203 | False | first_death |
| S_stochastic | 2 | 17 | 103 | 602 | 1205 | False | first_death |
| T | 0 | 18 | 699 | 649 | 1299 | False | first_death |

## 9. 一致性自检（运行器 summary vs 原始 jsonl 的重算）

| 臂 | 种子 | summary status | summary n | summary 均值 | 重算均值 | summary 活满 900 | cap | n/均值/活满/cap/ckpt | invalid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | — | complete | 1200 | 74.8575 | 74.8575 | 0 | 900 | True/True/True/True/None | 0 |
| T | 0 | complete | 1200 | 94.5867 | 94.5867 | 0 | 900 | True/True/True/True/True | 0 |
| T | 1 | complete | 1200 | 105.1817 | 105.1817 | 0 | 900 | True/True/True/True/True | 0 |
| T | 2 | complete | 1200 | 70.0742 | 70.0742 | 0 | 900 | True/True/True/True/True | 0 |
| S_stochastic | 0 | complete | 1200 | 145.0333 | 145.0333 | 0 | 900 | True/True/True/True/True | 0 |
| S_stochastic | 1 | complete | 1200 | 110.8342 | 110.8342 | 0 | 900 | True/True/True/True/True | 0 |
| S_stochastic | 2 | complete | 1200 | 121.2159 | 121.2158 | 0 | 900 | True/True/True/True/True | 0 |
| S_greedy | 0 | complete | 4 | 224.2500 | 224.2500 | 0 | 900 | True/True/True/True/True | 0 |
| S_greedy | 1 | complete | 4 | 177.2500 | 177.2500 | 0 | 900 | True/True/True/True/True | 0 |
| S_greedy | 2 | complete | 4 | 137.0000 | 137.0000 | 0 | 900 | True/True/True/True/True | 0 |

**全部一致 = `True`**。

### 9.1 `S` greedy 的确定性（12 行 = 12 个 (种子,窗口) × 1 条）

greedy 是 `argmax`，引擎与起点固定 ⇒ 同一 (种子,窗口) 的每次 episode 走**完全相同**的轨迹；v5.2.0 §8.2 已实测 3,600 行只有 12 个不同结果。本轮据此**每格只跑 1 条**：12 行、distinct outcomes **12**、每格 distinct `{"0/11": 1, "0/12": 1, "0/17": 1, "0/18": 1, "1/11": 1, "1/12": 1, "1/17": 1, "1/18": 1, "2/11": 1, "2/12": 1, "2/17": 1, "2/18": 1}`。**这 12 条是 12 个描述，不是 12 个样本。**

## 10. 与 v5.2.0（600 决策 / 1,200 帧）并排：**只比同阈值比率**

左侧是 v5.2.0 **已发布文件**的重算，右侧是本轮 900 决策的实测。**两份数据是不同的任务长度**；按预注册 §6，**原始均值/中位数不可直接比较**（删失上限 600 vs 900 决策，机械抬高），本表因此只把**同一阈值上的比率**放在一起。

| 臂 | 600 决策：达到 300 决策 | 900 决策：达到 300 决策 | 600 决策：达到 600 决策 | 900 决策：达到 600 决策 | 900 决策：达到 900 决策（满段） |
| --- | --- | --- | --- | --- | --- |
| B | 15/1200 = 1.2500% | 15/1200 = 1.2500% | 0/1200 = 0.0000% | 0/1200 = 0.0000% | 0/1200 = 0.0000% |
| T | 153/3600 = 4.2500% | 152/3600 = 4.2222% | 1/3600 = 0.0278% | 1/3600 = 0.0278% | 0/3600 = 0.0000% |
| S_stochastic | 504/3600 = 14.0000% | 494/3600 = 13.7222% | 5/3600 = 0.1389% | 4/3600 = 0.1111% | 0/3600 = 0.0000% |
| S_greedy | 900/3600 = 25.0000% | 3/12 = 25.0000% | 0/3600 = 0.0000% | 0/12 = 0.0000% | 0/12 = 0.0000% |

（`B` 行的左半来自 `Document/Update/Alpha/v5.1.0/evidence/LADDER/cfair_1200.jsonl`，`T`/`S` 行的左半来自 `Document/Update/Alpha/v5.2.0/evidence/XLADDER/eval_*.jsonl`；全部由 `baseline_repro.py` 重算，不是抄文档。本轮 `B` 与冻结基线逐字段相同（§4.3），所以 `B` 的两侧分母不同但**样本是同一批**。`S_greedy` 本轮只有 12 行，其比率的分母是 12 而不是 3,600——**该行不可与左列的 3,600 相除比较**。）

右侧分母：`B` = 1200，`T` = 3600，`S_stochastic` = 3600，`S_greedy` = 12。

## 11. 音频与进程合规（AGENTS.md §9.3）

| 项 | 值 |
| --- | --- |
| 私有 data 目录的 `th08.cfg` | 每次启动引擎前由 `v400_make_cfg.py --out` 重新生成、`--inspect` 四字段全 0（两个 runner 内部 fail-closed，不静音就拒绝启动） |
| 启动环境 | `{"SDL_AUDIODRIVER": "dummy", "DISPLAY": null, "WAYLAND_DISPLAY": null}` |
| 本轮自己的 cfg 审计 | `th08.cfg` **41** 个：muted **41** / audible **0**；四字段全 0：**41**；尺寸错误 0 个 |
| 审计脚本 | `audit_audio_self.py`（复用 `v431_audio_cfg_audit.py::decode` 的同一套字节偏移，**不调用其 `main()`**，因此 `v4.3.1/evidence/R14/audio_cfg_audit.json` 未被覆盖） |
| 审计范围 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30`（只扫本轮自己的目录） |
| `/root/v400-data/game` | 只读、未写（runner 只从它 symlink `th08.dat`/`thbgm.dat`，`th08.cfg` 一律新生成） |

### 11.1 进程收尾

断言是「属于本轮的引擎进程数 = 0」，匹配式是 `--data-dir` 而不是裸目录名（裸目录名会让跑它的 `bash -lc` 自己命中，那是自匹配）。全机可能有别的代理的进程，那些**不是本轮的**、也没有被碰过；本轮**没有** `pkill -f`、没有 `kill`。

| 快照 | `th08-modern` total | `th08-modern` mine | 说明 |
| --- | --- | --- | --- |
| `preflight.json`（轮次开始前） | 0 | 0 | 开始前基线 |
| `status.json`（收尾时） | 9 | 0 | 断言成立 = True |

收尾快照里属于**别人**的引擎进程（本轮未触碰）：

```
42748 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work/data/v550-ab-after-frozen/w0 --rl-control 0,1 --rl-role shadow
42753 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work/data/v550-ab-after-frozen/w0 --rl-control 0,1 --rl-role shadow
42756 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work/data/v550-ab-after-frozen/w1 --rl-control 0,1 --rl-role shadow
42764 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work/data/v550-ab-after-frozen/w1 --rl-control 0,1 --rl-role shadow
42767 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work/data/v550-ab-after-frozen/w2 --rl-control 0,1 --rl-role shadow
42787 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work/data/v550-ab-after-frozen/w2 --rl-control 0,1 --rl-role shadow
42790 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work/data/v550-ab-after-frozen/w3 --rl-control 0,1 --rl-role shadow
42795 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work/data/v550-ab-after-frozen/w3 --rl-control 0,1 --rl-role shadow
42886 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v550_th/work/data/v550-ab-after-frozen/w3 --rl-control 0,1 --rl-role shadow
```

## 12. 落盘文件与 sha256

见同目录 `manifest.json`（由 `publish.py` 生成：逐文件 sha256 + 源路径 + 只读输入与 checkpoint 的 sha256）。`publish.py` **只复制不移动**，所以发布副本与 `.tmp_v540_x30/` 的工作副本逐字节相同（`manifest.json` 每行的 `identical_to_source`）。

| 发布文件名 | 行数 | sha256 | 与源逐字节相同 |
| --- | --- | --- | --- |
| `cfair_1800.jsonl` | 1200 | `161566c796b06cd756e5cce7702b7fba91b784837f08b49bb14cf5c388d2b297` | True |
| `eval_T_seed0.jsonl` | 1200 | `f18edee35a139c1ea2702687a9a8f994d1764817a0e20ae5157a436342c5fa5b` | True |
| `eval_T_seed1.jsonl` | 1200 | `c2c0a3d50356ef7d0920085bbf827e775a01643821132e70665cf54c88f7d997` | True |
| `eval_T_seed2.jsonl` | 1200 | `2185d3585a3def94c059765f26d5d5a456815057610aa7b24a210fc8bc004115` | True |
| `eval_S_stochastic_seed0.jsonl` | 1200 | `923f885972b6abe0e7b0984fc73f1bd2d05f6fb9f87689d659537b46b06a206c` | True |
| `eval_S_stochastic_seed1.jsonl` | 1200 | `c60ce918a11b5107d2bfbc27decd62a405274da93cca10c2530072f0ca7aa5e5` | True |
| `eval_S_stochastic_seed2.jsonl` | 1200 | `467bce2d9966abd2a37f30c8b3c3ce77ae712ca30efa8ea2c0d8841bfdcb1f70` | True |
| `eval_S_greedy_seed0.jsonl` | 4 | `0d6a5683f5fffa64e209f63670abf1619eecf4b52aafaa872c5b73158a4ef6ce` | True |
| `eval_S_greedy_seed1.jsonl` | 4 | `675c0a8f1a9a0b1f5d9fb34cf028fafde413834494c656a677abf4ccb1be094f` | True |
| `eval_S_greedy_seed2.jsonl` | 4 | `e47cf83e9da0c0b9649734dba9282807d88d0326133875c41a1316575313715d` | True |
| `ckpt_assertions.json` | — | `a1bcc927af626ceb6c64e7b36a1d19f3ee9a0a230c5ad7ee13c08d0f14544803` | True |
| `diagnostics.json` | — | `d2212f19019fbbd9119263e0661e2305ef4e8896c091ea6fa07050679f1dcfbc` | True |
| `runner_watch.json` | — | `db37e9dbb45393aee60af16fef84842d99a73291b756b99b8b747a98a8c380a0` | True |
| `baseline_repro.json` | — | `2033dcc17edbd6c0c4b9090fdedb97e58c9f4459a1cffb4cbfc3e48e3943fa78` | True |
| `arms_vs_v520.json` | — | `7822c805064ccd88910fb4612222b9bccd23051694eacfe83e1cdb0823070760` | True |
| `preflight.json` | — | `eea23b89e6d13d5a60e990694a75cfe52c7bde7711fc421fde1522c244c58db5` | True |
| `fidelity_v540.json` | — | `b96507015b75b7b70ac85bab31ec422b6dfcd627220b776a67f2bb730368a4c0` | True |
| `audio_cfg_audit_self.json` | — | `3ce9e13999126804f5c900c9fa900ed62a1a5f898d12d17d7e67e818e0b872ae` | True |
| `status.json` | — | `741b8cab888c778470836bd00578542d5a88d12912c16c160e5d1f662d950c2d` | True |
| `commands.tsv` | — | `1983a89ebbe19f058b3450ccea6481d842faff02f3d33a470c2581a5a85d4497` | True |

只读输入（`manifest.json` 的 `read_only_inputs`）：

| 标签 | 路径 | sha256 |
| --- | --- | --- |
| `engine` | `/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern` | `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6` |
| `T_ckpt_seed0` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed0.pt` | `45915385dc6ea6bc1db3d66f8ab64817f2c34f7a016e09cce72b78a8a84ce195` |
| `T_ckpt_seed1` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed1.pt` | `5ddace76a5d3791c366308424694905b38cdeb5c3bd0b5a98700ba161436a191` |
| `T_ckpt_seed2` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed2.pt` | `dd2b54c5d751062d0917e0fcb9c3d16c935ae26caac74843ee64494d6eabf8c4` |
| `S_ckpt_seed0` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed0/round2.pt` | `4abee069d087872e0a2d726cc975850d760e90a705ddcbee60ea91268e5e61dc` |
| `S_ckpt_seed1` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed1/round2.pt` | `a93746bb5d123165e77e0271edfc1efcdb21931e9e2d706e5a22d613c5476ca4` |
| `S_ckpt_seed2` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed2/round2.pt` | `c69960fcbbd888e9b252d3fa685c22a6730f8dd637dcfc9edab45491d218fa01` |
| `runner` | `/mnt/d/WorkShop/Touhou_RL/.tmp_v540_x30/tools_frozen/v432_fork_arm.frozen.py` | `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b` |
| `runner_live_after_round` | `/mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py` | `cf8d38a42ecff34b9c734dc7d3ef359b57e6998a876fde299e8c164c212342fa` |
| `S_eval_impl` | `/mnt/d/WorkShop/Touhou_RL/tools/rl/v450_cf_label.py` | `978c7cca4bb551509c30b1cae58967f1ceca21051bbb464b5f8c6e6744eb9420` |
| `make_cfg` | `/mnt/d/WorkShop/Touhou_RL/tools/rl/v400_make_cfg.py` | `a8c2aabcdda5e5ad1d77e1df6b95d83ff7cab5243d1e757556903d83f1306817` |
| `audio_audit` | `/mnt/d/WorkShop/Touhou_RL/tools/rl/v431_audio_cfg_audit.py` | `a1c8e4306805b34afd1119c2a3c4883bf43c48a7e0795048decf11751083befa` |
| `prereg` | `/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v5.4.0/PREREGISTRATION_XLADDER_30S_001.md` | `6fef69b7558473698daf644d4d059fd2654427618af5fd846fe4d05aa912cc8c` |
| `v520_ckpt_assertions` | `/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v5.2.0/evidence/XLADDER/ckpt_assertions.json` | `9782a842d91098650ab4ec332b5afcaa78a17b747da86684a06c10b08e9be383` |
| `v520_RUN` | `/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v5.2.0/evidence/XLADDER/RUN.md` | `6be63e5b362e54ec10213e8fa3ead8e3814d7464c3487ac51fdf3b2d076a70e3` |
| `v510_cfair_1200` | `/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v5.1.0/evidence/LADDER/cfair_1200.jsonl` | `0f612abd620ef39759554d4a809de135d2e4ec070f3d1c12244d6cc5bf864632` |

checkpoint：**没有新增**（零训练）。六个输入 checkpoint 的 sha256 见 §3。

## 13. 偏差清单

1. **没有改任何代码。** `tools/rl/v432_fork_arm.py` 与 `tools/rl/v450_cf_label.py` 的 sha256 分别是 `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b` 与 `978c7cca4bb551509c30b1cae58967f1ceca21051bbb464b5f8c6e6744eb9420`，与 v5.2.0 记录逐位相同（`preflight.json` 的 `runner_unchanged_vs_v520` 两项都是 `True` / `True`）。`v450_cf_label.py` 的 `--decisions` 开关是 v5.2.0 加的（默认仍是 300），本轮只使用、没有再次修改。
2. **`T` 臂的执行口径是策略自身的采样（`Categorical.sample()`），不是 argmax**，与 v4.4.0 dev 评测、v5.2.0 逐字相同（运行器的 eval 路径没有 argmax 开关）。因此 `T` 的读数是「该 checkpoint 在自身采样分布下的表现」。
3. **`S` greedy 本轮每格只跑 1 条**（`--episodes 1`，即每 (种子,窗口) 1 episode，共 12 行），依据是 v5.2.0 §8.2 的实测：greedy 的 3,600 行只有 12 个不同结果。因此 greedy 的池化统计量 n=12，其比率**不可**与 3,600 分母的臂相除比较；本文件把它当**描述性**补充（预注册 §1 的括号、§6 最后一条）。
4. **`S` 臂的 stochastic 生成器种子沿用 v4.5.0 的 `seed*1000+7`**。1,800 帧的样本因此**不是** 1,200 帧样本的延长：一旦某个 episode 越过决策 600，随机流就移位了。这与 v5.1.0 §3.2 对 `C-fair` 的说明、v5.2.0 §14.4 是同一个结构事实；本轮不把它当配对数据。
5. **`--work-dir` 指向 `.tmp_v540_x30/work`**（默认 `.tmp_v432_arm` / `.tmp_v450_cf`）：把日志、私有 data 目录、`gate.json`、summary 全部收在本轮自己的目录里，不污染 v4.3.2/v4.3.3/v4.4.0/v4.5.0/v5.2.0 的产物；不影响任何 episode 数值。
6. **基线 `B` 是 900 决策上限下重跑的，但样本与 v5.1.0 冻结的 600 决策基线逐字段相同**（§4.3，差异 0 条）。原因是 `C-fair` 的动作流是固定顺序的 `random.Random` 抽样，且 v5.1.0 没有任何 episode 活过 600 决策。这一点在 §10 的并排里被显式使用：`B` 的两侧分母不同（1,200），**样本相同**。
7. **`S-floor` 已触发**：基线达到 600 决策的条数是 0（§4.1）。按预注册 §3 本轮**不停止**，但 `P2` 只剩 1 bit，若分析侧要做 Fisher 必须先看这条。
8. `diagnostics.json` 的完整性自检把每个文件的 `decisions_cap`、行数、`invalid`、行内 `ckpt_sha256` 都断言了一遍；本轮的问题是 `[]`。
9. `tools/rl/__pycache__/` 下可能新增 `v450_cf_label*.pyc` / `v432_fork_arm*.pyc`，那是 Python 导入的副产物（与 v4.4.0 §13、v5.2.0 §14.8 同类）；没有改 `touhou_rl/**`、没有改任何既有版本目录或预注册、没有 `git add`/`commit`、没有删除或移动任何资产。
10. **`tools/rl/v432_fork_arm.py` 在本轮结束后被同一检出里的另一个进程重写**（`ae43ec9c…` → `cf8d38a4…`，22:13:09，+279/−3 行）。本轮所有引擎命令都在该时刻之前启动，跑的是 `ae43ec9c…`；冻结副本已 pin 到 `.tmp_v540_x30/tools_frozen/v432_fork_arm.frozen.py`，逐字节相同；离线 `diagnostics.py` 只用到 `quantiles()`，该函数在两版里逐字节相同，且已改为从冻结副本导入。**本轮没有编辑也没有恢复这个文件。** 详见 §3.1 与 `runner_watch.json`。

## 14. 不能声称什么（预注册 §6 逐条）

* 不能声称「学会了 30 s 的躲弹幕」——满段（900 决策）本轮计数见 §8：`T` = 0/3600，`S`-stochastic = 0/3600，基线 `B` = 0/1200；
* 不能把 30 s 的均值与 20 s 的均值直接比较（删失上限不同，机械抬高，`CROSS_ROUND_5.md` 已量化）；§10 因此只列**同一阈值上的比率**；
* 可比的只有**同一阈值上的比率**（达到 300 / 600 决策）与**同预算内的**均值；
* 不能声称像素臂结论（两个 runner 都只覆盖 state 臂）；
* 不能把 12 条 greedy 当 12 个独立样本，也不能当 3,600 条；
* 本文件**没有**做 P1/P2/P3/P4 的判定，也没有做任何检验（Fisher/置换/区间）；这些属于分析侧。

## 15. 一句话给上游

在 **900 决策（1,800 帧）预算**、同一批 dev 窗口（11/12/17/18）、起点 frame 8663、每 (种子,窗口) 300 条、**零训练、零代码改动**的口径下：基线 `C-fair` 均值 74.8575、中位数 54.0000、达到 300 决策 15/1200、达到 600 决策 **0/1200（`S-floor`）**、满段 900 0；`T` 均值 89.9475、中位数 46.0000、达到 300 决策 152/3600、达到 600 决策 1/3600、满段 900 0；`S`-stochastic 均值 125.6944、中位数 54.0000、达到 300 决策 494/3600、达到 600 决策 4/3600、满段 900 0；`S`-greedy（描述性，n=12）均值 179.5000、中位数 162.0000、达到 300 决策 3/12、满段 900 0。以上都是原始计数与描述性统计，**没有检验，没有判定**。

