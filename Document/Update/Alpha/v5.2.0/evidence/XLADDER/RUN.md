# v5.2.0 XLADDER-001 — 执行记录（RUN）

预注册（冻结，先于任何 v5.2.0 结果）：[`PREREGISTRATION_XLADDER_001.md`](../../PREREGISTRATION_XLADDER_001.md)。
本文件由 `.tmp_v520_x/py/make_run_md.py` 从本轮原始产物生成，**没有手抄数字**；统计推断（置换/Fisher/区间/P1/P2/P3 判定）**不在本文件范围内**，由独立分析代理完成。**本轮零训练**：没有训练 episode、没有新 checkpoint。

生成时刻：2026-11-21T21:40:31+0800　·　运行器 sha256 `ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b`（与 v4.4.0/v5.1.0 记录一致：**本轮未改运行器**）。

---

## 0. 一句话状态

**D3 保真门 PASS（5/5，R24 18/18，`OK park=1 template=1 pid=1428 frame=8663`）。** **ckpt 断言 PASS（6/6 逐位匹配登记 sha256）。**

* T（终点化 RL，`--learner terminal`）：n=3600，均值 **90.1172**，中位数 **46.0000**，达到 300 决策 **153** 条，活满 600 决策 **1** 条，最长 **600** 决策。
* S stochastic（反事实监督，σ 采样）：n=3600，均值 **127.8628**，中位数 **55.0000**，达到 300 决策 **504** 条，活满 600 决策 **5** 条，最长 **600** 决策。
* S greedy（反事实监督，argmax；描述性）：n=3600，均值 **179.5000**，中位数 **162.0000**，达到 300 决策 **900** 条，活满 600 决策 **0** 条，最长 **397** 决策。
* `C-fair`（冻结基线，**未重跑**）：n=1,200，均值 74.8575，中位数 54.0000，达到 300 决策 **15** 条，最长 486 决策。

数据完整性自检（离线脚本）：**无问题**（逐文件 `decisions_cap=600`、行数 300×4、`invalid=0`、行内 `ckpt_sha256` 与断言一致）。

---

## 1. 命令 / 退出码 / 墙钟

每条命令都是 `/root/v400-venv/bin/python …`，由 `.tmp_v520_x/exec.sh` 记录进 `commands.tsv`。`SDL_AUDIODRIVER=dummy`；`DISPLAY`/`WAYLAND_DISPLAY` 未设。三个策略种子**并行**（各自 4 个 parked 父进程、各自私有 data 目录）。

| 标签 | 退出码 | 墙钟 (s) | 命令 |
| --- | --- | --- | --- |
| preflight | 0 | 2.655 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/py/preflight.py` |
| d3-fidelity | 0 | 4.868 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --mode fidelity --seeds 12 --learner frozen --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/fidelity_v520.json --tag v520-fidelity` |
| ab-before-stochastic | 2 | 1.333 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/before_run/v450_cf_label.py --mode eval --mode-kind stochastic --seed 0 --episodes 10 --split dev --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/ab/ab_before_s0.jsonl --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/abwork --tag v520-ab-s0` |
| ab-after-stochastic | 2 | 1.422 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v450_cf_label.py --mode eval --mode-kind stochastic --seed 0 --episodes 10 --split dev --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/ab/ab_after_s0.jsonl --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/abwork --tag v520-ab-s0` |
| ab-before-stochastic | 0 | 19.381 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/before_run/v450_cf_label.py --mode eval --mode-kind stochastic --seed 0 --episodes 10 --split dev --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed0/round2.pt --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/ab/ab_before_s0.jsonl --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/abwork --tag v520-ab-s0` |
| ab-after-stochastic | 0 | 18.514 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v450_cf_label.py --mode eval --mode-kind stochastic --seed 0 --episodes 10 --split dev --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed0/round2.pt --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/ab/ab_after_s0.jsonl --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/abwork --tag v520-ab-s0` |
| t-eval-seed2 | 0 | 225.292 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 2 --episodes 1200 --decisions 600 --load-policy /mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/t_T_seed2.jsonl --tag v520-t-seed2` |
| t-eval-seed0 | 0 | 297.772 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 0 --episodes 1200 --decisions 600 --load-policy /mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed0.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/t_T_seed0.jsonl --tag v520-t-seed0` |
| t-eval-seed1 | 0 | 320.795 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v432_fork_arm.py --learner terminal --mode eval --seeds 11,12,17,18 --policy-seed 1 --episodes 1200 --decisions 600 --load-policy /mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed1.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/t_T_seed1.jsonl --tag v520-t-seed1` |
| s-stochastic-seed1 | 0 | 338.266 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v450_cf_label.py --mode eval --mode-kind stochastic --seed 1 --episodes 300 --split dev --decisions 600 --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed1/round2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/eval_S_stochastic_seed1.jsonl --tag v520-s-stochastic-seed1` |
| s-stochastic-seed2 | 0 | 366.564 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v450_cf_label.py --mode eval --mode-kind stochastic --seed 2 --episodes 300 --split dev --decisions 600 --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed2/round2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/eval_S_stochastic_seed2.jsonl --tag v520-s-stochastic-seed2` |
| s-stochastic-seed0 | 0 | 429.268 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v450_cf_label.py --mode eval --mode-kind stochastic --seed 0 --episodes 300 --split dev --decisions 600 --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed0/round2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/eval_S_stochastic_seed0.jsonl --tag v520-s-stochastic-seed0` |
| s-greedy-seed2 | 0 | 348.600 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v450_cf_label.py --mode eval --mode-kind greedy --seed 2 --episodes 300 --split dev --decisions 600 --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed2/round2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/eval_S_greedy_seed2.jsonl --tag v520-s-greedy-seed2` |
| s-greedy-seed1 | 0 | 429.405 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v450_cf_label.py --mode eval --mode-kind greedy --seed 1 --episodes 300 --split dev --decisions 600 --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed1/round2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/eval_S_greedy_seed1.jsonl --tag v520-s-greedy-seed1` |
| s-greedy-seed0 | 0 | 527.757 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/tools/rl/v450_cf_label.py --mode eval --mode-kind greedy --seed 0 --episodes 300 --split dev --decisions 600 --ckpt /mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed0/round2.pt --work-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/work --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/eval_S_greedy_seed0.jsonl --tag v520-s-greedy-seed0` |
| audio-audit-self | 0 | 0.547 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/py/audit_audio_self.py --root /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/audio_cfg_audit_self.json` |
| process-status | 0 | 0.059 | `/root/v400-venv/bin/python /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/py/audit_audio_self.py --processes-only --root /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x --out /mnt/d/WorkShop/Touhou_RL/.tmp_v520_x/status.json` |

上表全部命令墙钟之和：**3332.498 s**（含并行重复计）；从第一条命令启动（2026-11-21T21:19:33+08:00）到最后一条结束（2026-11-21T21:35:03+08:00）。诊断、发布与本文生成是离线脚本，不计入。

**关于 A/B 的两行 `rc=2`**：`exec.sh ab` 的第一次尝试少传了 `--ckpt`，两侧都在 **1.3 s** 内因 `policy checkpoint not found` 退出（`rc=2`）——checkpoint 校验发生在任何引擎启动之前，所以那两次**没有产生任何 episode 数据**；补上 `--ckpt` 后重跑即表中后两行（`rc=0`、19.4 s / 18.5 s）。两次失败都原样留在 `commands.tsv` 里，没有被删除或改写。

## 2. D3 保真门（预注册 §1 `S-fork`；`--mode fidelity --seeds 12 --learner frozen`）

`gate all_pass=True`，`error=None`，PARK 原文 `OK park=1 template=1 pid=1428 frame=8663`。

| 断言 | passed | 要求 |
| --- | --- | --- |
| `1_hello_role_shadow` | True | §2.1 HELLO replies role=shadow |
| `3_prefix_2165_checkpoints` | True | §2.3 walking to frame 8663 matches the S1c recording at all 2165 checkpoints |
| `2_debug_threads_1` | True | §2.2 DEBUG replies threads=1, before and after PARK |
| `5_park_frame_8663` | True | §2.5 PARK replies OK park=1 … frame=8663 |
| `4_r24_18_constants` | True | §2.4 the 18 constant candidates reproduce R24's first_death_offset 18/18 |

前缀校验点 `2165` / 不符 `0` / 最终帧 `8663`；R24 的 18 个恒定动作 `first_death_offset` 复现 18/18：`[195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520, 391, 304]`。

门内私有 data 目录的 `th08.cfg`：`{"musicMode": 0, "playSounds": 0, "musicVolume": 0, "sfxVolume": 0}`，四字段全 0 = `True`，60 字节；启动环境 `{"SDL_AUDIODRIVER": "dummy", "DISPLAY": null, "WAYLAND_DISPLAY": null}`；门墙钟 4.745 s。

重复 SPAWN 逐帧一致（附加检查，非 §2）：`[(0, True, True), (15, True, True)]`。

---

## 3. ckpt 断言（预注册 §3 `S-ckpt`）

登记值**从证据文件里读出来**（`T` 从 v4.4.0 `RUN.md` §12 的 checkpoint 表，`S` 从 v4.5.0 `train_index.json` 的 `runs.seed{k}_round2.ckpt.sha256`），不是手抄；随后与本机文件逐位比对。

| 臂 | 种子 | 路径 | 登记 sha256 | 实测 sha256 | 匹配 |
| --- | --- | --- | --- | --- | --- |
| T | 0 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed0.pt` | `45915385dc6ea6bc1db3d66f8ab64817f2c34f7a016e09cce72b78a8a84ce195` | `45915385dc6ea6bc1db3d66f8ab64817f2c34f7a016e09cce72b78a8a84ce195` | True |
| T | 1 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed1.pt` | `5ddace76a5d3791c366308424694905b38cdeb5c3bd0b5a98700ba161436a191` | `5ddace76a5d3791c366308424694905b38cdeb5c3bd0b5a98700ba161436a191` | True |
| T | 2 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/term_seed2.pt` | `dd2b54c5d751062d0917e0fcb9c3d16c935ae26caac74843ee64494d6eabf8c4` | `dd2b54c5d751062d0917e0fcb9c3d16c935ae26caac74843ee64494d6eabf8c4` | True |
| S | 0 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed0/round2.pt` | `4abee069d087872e0a2d726cc975850d760e90a705ddcbee60ea91268e5e61dc` | `4abee069d087872e0a2d726cc975850d760e90a705ddcbee60ea91268e5e61dc` | True |
| S | 1 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed1/round2.pt` | `a93746bb5d123165e77e0271edfc1efcdb21931e9e2d706e5a22d613c5476ca4` | `a93746bb5d123165e77e0271edfc1efcdb21931e9e2d706e5a22d613c5476ca4` | True |
| S | 2 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v450_cf/ckpt/seed2/round2.pt` | `c69960fcbbd888e9b252d3fa685c22a6730f8dd637dcfc9edab45491d218fa01` | `c69960fcbbd888e9b252d3fa685c22a6730f8dd637dcfc9edab45491d218fa01` | True |

总判定：`all_match = True`（任务书冻结前缀 `4abee069…` / `a93746bb…` / `c69960fc…` 全部逐位匹配）。

---

## 4. `S` 臂评测实现的唯一改动：新增 `--decisions`（默认不变）

| 项 | 值 |
| --- | --- |
| 改动前 sha256 | `b18ce9045e19f40d193c04452bf22b6bc0ab64bfef62f1605fffdcc30772f09a` |
| 改动后 sha256 | `978c7cca4bb551509c30b1cae58967f1ceca21051bbb464b5f8c6e6744eb9420` |
| 完整 diff | `v450_cf_label.diff`（+9 / −1） |
| 改动内容 | `mode_eval()` 读 `decisions = int(args.decisions)`（默认 `DECISIONS`=300）、把它传给 `run_episode()`、在 summary 里记 `decisions_cap`、parser 新增一个可选 `--decisions`。**没有别的改动**。 |
| 为什么必须加 | `v450_cf_label.py` 的 eval 子命令把 `DECISIONS` 常量写死在 `run_episode(decisions=DECISIONS)` 里，没有开关就无法在 600 决策预算下评测；按任务书「若必须加开关，只新增且默认不变」处理。 |
| 默认是否改变 | **没有**：默认值仍是 300，见下 A/B。 |

### 4.1 默认中性 A/B（同一 `--tag`、两侧各 40 episode、都不传 `--decisions`）

| 项 | before（改动前副本） | after（改动后） |
| --- | --- | --- |
| 脚本 sha256 | `b18ce9045e19f40d193c04452bf22b6bc0ab64bfef62f1605fffdcc30772f09a` | `978c7cca4bb551509c30b1cae58967f1ceca21051bbb464b5f8c6e6744eb9420` |
| 行数 | 40 | 40 |
| 均值决策 | 126.0250 | 126.0250 |
| 活满 300 | 9 | 9 |

比较 **22** 个字段（忽略 `['wall_s', 'spawn_ms', 'handle', 'spawn_reply', 'quit_reply', 'template']`）：差异 **0** 条 ⇒ **PASS: the new switch changes nothing at its default (identical decision sequences on all 40 episodes)**。

---

## 5. T（终点化 RL，`--learner terminal`）：3600 条 episode（600 决策上限）

### 5.1 池化

| n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥300 | ≥360 | ≥420 | ≥480 | =600 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3600 | 90.1172 | 46.0000 | 34.0000 | 107.0000 | 28 | 600 | 153 | 40 | 3 | 2 | 1 |

### 5.2 每 (种子, 窗口)：300 条/格

| 种子 | 窗口 | n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥300 | ≥360 | ≥420 | ≥480 | =600 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 11 | 300 | 84.1200 | 71.0000 | 35.0000 | 88.0000 | 31 | 419 | 4 | 2 | 0 | 0 | 0 |
| 0 | 12 | 300 | 123.4667 | 93.5000 | 32.7500 | 172.0000 | 29 | 388 | 14 | 5 | 0 | 0 | 0 |
| 0 | 17 | 300 | 115.0133 | 56.0000 | 44.0000 | 183.0000 | 37 | 493 | 25 | 3 | 1 | 1 | 0 |
| 0 | 18 | 300 | 57.7833 | 32.0000 | 31.0000 | 37.7500 | 29 | 600 | 7 | 3 | 1 | 1 | 1 |
| 1 | 11 | 300 | 70.2900 | 45.0000 | 38.7500 | 60.0000 | 31 | 400 | 11 | 4 | 0 | 0 | 0 |
| 1 | 12 | 300 | 124.4500 | 98.5000 | 32.0000 | 165.7500 | 29 | 392 | 29 | 18 | 0 | 0 | 0 |
| 1 | 17 | 300 | 171.5400 | 186.5000 | 77.0000 | 246.0000 | 38 | 378 | 34 | 2 | 0 | 0 | 0 |
| 1 | 18 | 300 | 54.4467 | 32.0000 | 31.0000 | 39.0000 | 29 | 392 | 9 | 1 | 0 | 0 | 0 |
| 2 | 11 | 300 | 56.1000 | 45.0000 | 43.0000 | 50.2500 | 36 | 310 | 2 | 0 | 0 | 0 | 0 |
| 2 | 12 | 300 | 71.8933 | 40.0000 | 31.0000 | 93.0000 | 29 | 356 | 6 | 0 | 0 | 0 | 0 |
| 2 | 17 | 300 | 109.9167 | 62.5000 | 42.0000 | 177.2500 | 33 | 431 | 12 | 2 | 1 | 0 | 0 |
| 2 | 18 | 300 | 42.3867 | 36.0000 | 31.0000 | 40.0000 | 28 | 284 | 0 | 0 | 0 | 0 | 0 |

### 5.3 每策略种子（1,200 条）

| 种子 | n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥300 | ≥360 | ≥420 | ≥480 | =600 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1200 | 95.0958 | 57.0000 | 33.0000 | 113.0000 | 29 | 600 | 50 | 13 | 2 | 2 | 1 |
| 1 | 1200 | 105.1817 | 58.0000 | 34.0000 | 138.0000 | 29 | 400 | 83 | 25 | 0 | 0 | 0 |
| 2 | 1200 | 70.0742 | 44.0000 | 35.0000 | 61.0000 | 28 | 431 | 20 | 2 | 1 | 0 | 0 |

### 5.4 每格「达到 300 决策」的条数（0–300）

| 种子 \ 窗口 | 11 | 12 | 17 | 18 |
| --- | --- | --- | --- | --- |
| 0 | 4 | 14 | 25 | 7 |
| 1 | 11 | 29 | 34 | 9 |
| 2 | 2 | 6 | 12 | 0 |

---

## 6. S stochastic（反事实监督，σ 采样）：3600 条 episode（600 决策上限）

### 6.1 池化

| n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥300 | ≥360 | ≥420 | ≥480 | =600 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3600 | 127.8628 | 55.0000 | 37.0000 | 169.0000 | 29 | 600 | 504 | 377 | 230 | 116 | 5 |

### 6.2 每 (种子, 窗口)：300 条/格

| 种子 | 窗口 | n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥300 | ≥360 | ≥420 | ≥480 | =600 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 11 | 300 | 69.4967 | 43.0000 | 36.0000 | 48.2500 | 31 | 572 | 12 | 12 | 5 | 2 | 0 |
| 0 | 12 | 300 | 256.4700 | 178.5000 | 130.0000 | 424.0000 | 31 | 600 | 101 | 95 | 80 | 33 | 2 |
| 0 | 17 | 300 | 202.9700 | 172.0000 | 62.7500 | 356.0000 | 36 | 572 | 112 | 71 | 22 | 13 | 0 |
| 0 | 18 | 300 | 60.0500 | 34.0000 | 32.0000 | 40.0000 | 29 | 574 | 11 | 11 | 7 | 6 | 0 |
| 1 | 11 | 300 | 63.2967 | 48.0000 | 43.0000 | 54.0000 | 31 | 474 | 5 | 4 | 3 | 0 | 0 |
| 1 | 12 | 300 | 143.0567 | 104.5000 | 36.0000 | 161.2500 | 30 | 577 | 41 | 35 | 33 | 17 | 0 |
| 1 | 17 | 300 | 199.5600 | 118.5000 | 52.0000 | 356.0000 | 41 | 600 | 102 | 71 | 29 | 10 | 1 |
| 1 | 18 | 300 | 47.9967 | 34.0000 | 31.0000 | 41.0000 | 29 | 517 | 5 | 5 | 3 | 2 | 0 |
| 2 | 11 | 300 | 59.6867 | 37.0000 | 32.0000 | 45.0000 | 30 | 486 | 12 | 11 | 2 | 1 | 0 |
| 2 | 12 | 300 | 177.9533 | 148.0000 | 125.0000 | 208.0000 | 36 | 584 | 21 | 13 | 8 | 6 | 0 |
| 2 | 17 | 300 | 180.8467 | 121.0000 | 51.0000 | 246.2500 | 35 | 600 | 70 | 47 | 36 | 25 | 2 |
| 2 | 18 | 300 | 72.9700 | 35.0000 | 32.0000 | 78.5000 | 29 | 534 | 12 | 2 | 2 | 1 | 0 |

### 6.3 每策略种子（1,200 条）

| 种子 | n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥300 | ≥360 | ≥420 | ≥480 | =600 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1200 | 147.2467 | 66.0000 | 37.0000 | 194.0000 | 29 | 600 | 236 | 189 | 114 | 54 | 2 |
| 1 | 1200 | 113.4775 | 51.0000 | 36.0000 | 121.5000 | 29 | 600 | 153 | 115 | 68 | 29 | 1 |
| 2 | 1200 | 122.8642 | 67.0000 | 36.0000 | 175.0000 | 29 | 600 | 115 | 73 | 48 | 33 | 2 |

### 6.4 每格「达到 300 决策」的条数（0–300）

| 种子 \ 窗口 | 11 | 12 | 17 | 18 |
| --- | --- | --- | --- | --- |
| 0 | 12 | 101 | 112 | 11 |
| 1 | 5 | 41 | 102 | 5 |
| 2 | 12 | 21 | 70 | 12 |

---

## 7. S greedy（反事实监督，argmax；描述性）：3600 条 episode（600 决策上限）

### 7.1 池化

| n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥300 | ≥360 | ≥420 | ≥480 | =600 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3600 | 179.5000 | 162.0000 | 53.7500 | 292.2500 | 31 | 397 | 900 | 600 | 0 | 0 | 0 |

### 7.2 每 (种子, 窗口)：300 条/格

| 种子 | 窗口 | n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥300 | ≥360 | ≥420 | ≥480 | =600 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 11 | 300 | 102.0000 | 102.0000 | 102.0000 | 102.0000 | 102 | 102 | 0 | 0 | 0 | 0 | 0 |
| 0 | 12 | 300 | 397.0000 | 397.0000 | 397.0000 | 397.0000 | 397 | 397 | 300 | 300 | 0 | 0 | 0 |
| 0 | 17 | 300 | 366.0000 | 366.0000 | 366.0000 | 366.0000 | 366 | 366 | 300 | 300 | 0 | 0 | 0 |
| 0 | 18 | 300 | 32.0000 | 32.0000 | 32.0000 | 32.0000 | 32 | 32 | 0 | 0 | 0 | 0 | 0 |
| 1 | 11 | 300 | 60.0000 | 60.0000 | 60.0000 | 60.0000 | 60 | 60 | 0 | 0 | 0 | 0 | 0 |
| 1 | 12 | 300 | 279.0000 | 279.0000 | 279.0000 | 279.0000 | 279 | 279 | 0 | 0 | 0 | 0 | 0 |
| 1 | 17 | 300 | 332.0000 | 332.0000 | 332.0000 | 332.0000 | 332 | 332 | 300 | 0 | 0 | 0 | 0 |
| 1 | 18 | 300 | 38.0000 | 38.0000 | 38.0000 | 38.0000 | 38 | 38 | 0 | 0 | 0 | 0 | 0 |
| 2 | 11 | 300 | 31.0000 | 31.0000 | 31.0000 | 31.0000 | 31 | 31 | 0 | 0 | 0 | 0 | 0 |
| 2 | 12 | 300 | 236.0000 | 236.0000 | 236.0000 | 236.0000 | 236 | 236 | 0 | 0 | 0 | 0 | 0 |
| 2 | 17 | 300 | 59.0000 | 59.0000 | 59.0000 | 59.0000 | 59 | 59 | 0 | 0 | 0 | 0 | 0 |
| 2 | 18 | 300 | 222.0000 | 222.0000 | 222.0000 | 222.0000 | 222 | 222 | 0 | 0 | 0 | 0 | 0 |

### 7.3 每策略种子（1,200 条）

| 种子 | n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥300 | ≥360 | ≥420 | ≥480 | =600 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1200 | 224.2500 | 234.0000 | 84.5000 | 373.7500 | 32 | 397 | 600 | 600 | 0 | 0 | 0 |
| 1 | 1200 | 177.2500 | 169.5000 | 54.5000 | 292.2500 | 38 | 332 | 300 | 0 | 0 | 0 | 0 |
| 2 | 1200 | 137.0000 | 140.5000 | 52.0000 | 225.5000 | 31 | 236 | 0 | 0 | 0 | 0 | 0 |

### 7.4 每格「达到 300 决策」的条数（0–300）

| 种子 \ 窗口 | 11 | 12 | 17 | 18 |
| --- | --- | --- | --- | --- |
| 0 | 0 | 300 | 300 | 0 |
| 1 | 0 | 0 | 300 | 0 |
| 2 | 0 | 0 | 0 | 0 |

---

## 8. 一致性自检（运行器 summary、greedy 确定性）

### 8.1 每个种子：运行器自己写的 `summary.json` vs 本文件对原始 `jsonl` 的重算

| 臂 | 种子 | status | summary n | summary 均值 | 重算均值 | summary 活满 600 | summary cap | n/均值/活满/cap/ckpt 一致 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `T` | 0 | complete | 1200 | 95.0958 | 95.0958 | 1 | 600 | True/True/True/True/True |
| `T` | 1 | complete | 1200 | 105.1817 | 105.1817 | 0 | 600 | True/True/True/True/True |
| `T` | 2 | complete | 1200 | 70.0742 | 70.0742 | 0 | 600 | True/True/True/True/True |
| `S`-stochastic | 0 | complete | 1200 | 147.2467 | 147.2467 | 2 | 600 | True/True/True/True/True |
| `S`-stochastic | 1 | complete | 1200 | 113.4775 | 113.4775 | 1 | 600 | True/True/True/True/True |
| `S`-stochastic | 2 | complete | 1200 | 122.8642 | 122.8642 | 2 | 600 | True/True/True/True/True |
| `S`-greedy | 0 | complete | 1200 | 224.2500 | 224.2500 | 0 | 600 | True/True/True/True/True |
| `S`-greedy | 1 | complete | 1200 | 177.2500 | 177.2500 | 0 | 600 | True/True/True/True/True |
| `S`-greedy | 2 | complete | 1200 | 137.0000 | 137.0000 | 0 | 600 | True/True/True/True/True |

**全部一致 = `True`**（9/9 个 summary；`T` 的 episode 行里没有 `ckpt_sha256` 字段，checkpoint 出处由运行器写进 `summary.json` 的 `arm.loaded_policy.sha256`，即上表最后一列）。

### 8.2 `S` greedy 的确定性（**3,600 行 = 12 条轨迹 × 300 次重复**）

greedy 是 `argmax`，引擎与起点固定 ⇒ 同一 (种子,窗口) 的每次 episode 走**完全相同**的轨迹。实测：3600 行只有 **12** 个不同的 `(return_decisions, survived, first_death_offset)`；每格 distinct = `[1]`。预注册 §6 的「不能把 12 个 (种子,窗口) 的 greedy 结果当 3,600 个独立样本」说的就是这件事，本节把计数摊开。

---

## 9. 与 `C-fair` 并排（原始计数 / 描述性统计，**不做检验**）

`C-fair` 来自 v5.1.0 冻结文件 `Document/Update/Alpha/v5.1.0/evidence/LADDER/cfair_1200.jsonl`（sha256 `0f612abd620ef39759554d4a809de135d2e4ec070f3d1c12244d6cc5bf864632`），**本轮未重跑**，只是用同一套统计定义重算了一遍。

| 臂 | n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥300 | ≥360 | ≥420 | ≥480 | =600 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `C-fair` | 1200 | 74.8575 | 54.0000 | 40.0000 | 87.0000 | 28 | 486 | 15 | 4 | 1 | 1 | 0 |
| `T` | 3600 | 90.1172 | 46.0000 | 34.0000 | 107.0000 | 28 | 600 | 153 | 40 | 3 | 2 | 1 |
| `S`-stochastic | 3600 | 127.8628 | 55.0000 | 37.0000 | 169.0000 | 29 | 600 | 504 | 377 | 230 | 116 | 5 |
| `S`-greedy | 3600 | 179.5000 | 162.0000 | 53.7500 | 292.2500 | 31 | 397 | 900 | 600 | 0 | 0 | 0 |

### 9.1 相对 `C-fair` 的**原始计数差**（臂 − C-fair；不做检验）

| 臂 | n | Δ≥300 | Δ≥360 | Δ≥420 | Δ≥480 | Δ=600(≥600) | Δ均值 | Δ中位数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `T` | 3600 | 138 | 36 | 2 | 1 | 1 | 15.2597 | -8.0000 |
| `S`-stochastic | 3600 | 489 | 373 | 229 | 115 | 5 | 53.0053 | 1.0000 |
| `S`-greedy | 3600 | 885 | 596 | -1 | -1 | 0 | 104.6425 | 108.0000 |

> 三列「Δ」都是整数计数差；两列 `Δ均值/Δ中位数` 是两个描述性统计量的算术差，**不是检验统计量**，也不是效果量。n 不同（1,200 vs 3,600），本表不做任何检验。

### 9.2 `C-fair` 每窗口（同一定义，仅供对照）

| 窗口 | n | 均值 | 中位数 | Q1 | Q3 | min | max | ≥300 | ≥360 | ≥420 | ≥480 | =600 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 300 | 71.7467 | 52.0000 | 44.0000 | 80.0000 | 30 | 348 | 4 | 0 | 0 | 0 | 0 |
| 12 | 300 | 76.5033 | 66.0000 | 34.0000 | 88.0000 | 29 | 338 | 3 | 0 | 0 | 0 | 0 |
| 17 | 300 | 96.1367 | 70.0000 | 48.7500 | 108.0000 | 31 | 396 | 6 | 2 | 0 | 0 | 0 |
| 18 | 300 | 55.0433 | 42.0000 | 34.0000 | 58.5000 | 28 | 486 | 2 | 2 | 1 | 1 | 0 |

---

## 10. 存活尾部（预注册 P4 的描述性量：≥360 / ≥420 / ≥480）

| 臂 | n | ≥300 | ≥360 | ≥420 | ≥480 | ≥540 | =600 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `C-fair` | 1200 | 15 (1.2500%) | 4 (0.3333%) | 1 (0.0833%) | 1 (0.0833%) | 0 (0.0000%) | 0 |
| `T` | 3600 | 153 (4.2500%) | 40 (1.1111%) | 3 (0.0833%) | 2 (0.0556%) | 1 (0.0278%) | 1 |
| `S`-stochastic | 3600 | 504 (14.0000%) | 377 (10.4722%) | 230 (6.3889%) | 116 (3.2222%) | 47 (1.3056%) | 5 |
| `S`-greedy | 3600 | 900 (25.0000%) | 600 (16.6667%) | 0 (0.0000%) | 0 (0.0000%) | 0 (0.0000%) | 0 |

### 10.1 活满 600 决策（1,200 帧）的 episode，逐条

| 臂 | 种子 | 窗口 | episode | frames | decisions_executed | survived | terminal | invalid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `T` | 0 | 18 | 699 | 1200 | 600 | True | — | False |
| `S`-stochastic | 0 | 12 | 52 | 1200 | 600 | True | — | False |
| `S`-stochastic | 0 | 12 | 157 | 1200 | 600 | True | — | False |
| `S`-stochastic | 1 | 17 | 1 | 1200 | 600 | True | — | False |
| `S`-stochastic | 2 | 17 | 103 | 1200 | 600 | True | — | False |
| `S`-stochastic | 2 | 17 | 298 | 1200 | 600 | True | — | False |

---

## 11. 600 决策（1,200 帧）vs 冻结的 300 决策（600 帧）：并排原始计数，**不做检验**

左列是冻结的 600 帧证据（v4.4.0 `eval_armA_seed*.jsonl` / v4.5.0 `eval_{stochastic,greedy}.jsonl`，只读重算），右列是本轮 1,200 帧预算下的同一臂。两者是**不同任务长度**，不是等价比较。

| 臂 | 600 帧 n / 成功(≥300) | 600 帧均值 | 600 帧中位数 | 1,200 帧 n | 达到 300 决策 | 活满 600 决策 | 1,200 帧均值 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `T` | 3600 / 成功 161 | 89.3356 | 46.0000 | 3600 | 153 | 1 | 90.1172 |
| `S`-stochastic | 3600 / 成功 484 | 108.2825 | 53.0000 | 3600 | 504 | 5 | 127.8628 |
| `S`-greedy | 3600 / 成功 900 | 163.2500 | 162.0000 | 3600 | 900 | 0 | 179.5000 |

（600 帧侧「有成功的 (种子,窗口) 格数」：`T`=12/12, `S`-stochastic=12/12, `S`-greedy=3/12；1,200 帧侧的逐格计数见 §5.4/§6.4/§7.4，两者分母不同。）

**这两列是两个独立样本，不是同一批 episode 的延长。** `T` 600 帧侧 161/3600 vs 1,200 帧侧「达到 300 决策」153/3600；`S`-stochastic 484/3600 vs 504/3600——两边数值不同既可能来自段长，也可能来自随机流在越过决策 300 之后移位（与 v5.1.0 §3.2 对 `C-fair` 的说明同一结构）。`S`-greedy 没有随机性，所以它的 300 决策前缀逐位相同、两列相等（900/3600 vs 900/3600）。

---

## 12. 音频与进程合规（AGENTS.md §9.3）

| 项 | 值 |
| --- | --- |
| 私有 data 目录的 `th08.cfg` | 每次启动引擎前由 `v400_make_cfg.py --out` 重新生成、`--inspect` 四字段全 0（两个 runner 内部 fail-closed，不静音就拒绝启动） |
| 启动环境 | `{"SDL_AUDIODRIVER": "dummy", "DISPLAY": null, "WAYLAND_DISPLAY": null}` |
| 本轮自己的 cfg 审计 | `th08.cfg` **41** 个：muted **41** / audible **0**；四字段全 0：**41**；尺寸错误 0 个 |
| 审计脚本 | `audit_audio_self.py`（复用 `v431_audio_cfg_audit.py::decode` 的同一套字节偏移，**不调用其 `main()`**，因此 `v4.3.1/evidence/R14/audio_cfg_audit.json` 未被覆盖） |
| 审计范围 | `/mnt/d/WorkShop/Touhou_RL/.tmp_v520_x`（只扫本轮自己的目录） |
| `/root/v400-data/game` | 只读、未写（runner 只从它 symlink `th08.dat`/`thbgm.dat`，`th08.cfg` 一律新生成） |

### 12.1 进程收尾

断言是「属于本轮的引擎进程数 = 0」，匹配式是 `--data-dir` 而不是裸目录名（裸目录名会让跑它的 `bash -lc` 自己命中，那是自匹配）。全机可能有别的代理的进程，那些**不是本轮的**、也没有被碰过；本轮**没有** `pkill -f`。

| 快照 | `th08-modern_total` | `th08-modern_mine` | 说明 |
| --- | --- | --- | --- |
| `preflight.json`（轮次开始前） | 0 | 0 | 开始前基线 |
| `status.json`（收尾时） | 1 | 0 | 断言成立 = True |

收尾快照（`status.json` @ `2026-11-21T21:35:03+0800`）里属于**别人**的引擎进程（本轮未触碰；别的代理在跑，进程数会随它们的进度变化）：

```
14750 /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern --data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v530_t20/work/data/v530-fidelity/w0 --rl-control 0,1 --rl-role shadow
```

---

## 13. 落盘文件与 sha256

见同目录 `manifest.json`（由 `.tmp_v520_x/py/publish.py` 生成：逐文件 sha256 + 源路径 + 只读输入与 checkpoint 的 sha256）。下表是本轮的 9 份原始 `eval_*.jsonl`（sha256 与源文件相同，`publish.py` 只复制不移动）：

| 臂 | 种子 | 发布文件名 | 源文件 | 行数 | invalid | sha256 |
| --- | --- | --- | --- | --- | --- | --- |
| `T` | 0 | `eval_T_seed0.jsonl` | `t_T_seed0.jsonl` | 1200 | 0 | `cece7c1e8d1e361be7526e7a4537a49d58c03690fafbc97d51be495a992b0674` |
| `T` | 1 | `eval_T_seed1.jsonl` | `t_T_seed1.jsonl` | 1200 | 0 | `571faf8173048aa8ba506dac2b9901726efc0a5f80f67ba5bfc4e21fd0a576e4` |
| `T` | 2 | `eval_T_seed2.jsonl` | `t_T_seed2.jsonl` | 1200 | 0 | `3ca30d4cd9a4c6f22290652251b7d06b0db573470c9b709935876aed8c528dba` |
| `S_stochastic` | 0 | `eval_S_stochastic_seed0.jsonl` | `eval_S_stochastic_seed0.jsonl` | 1200 | 0 | `0983e4addbfeb08e426099ab4717434df4dbd08c0a0b98e63b416cd8ca525ea4` |
| `S_stochastic` | 1 | `eval_S_stochastic_seed1.jsonl` | `eval_S_stochastic_seed1.jsonl` | 1200 | 0 | `d6d1b24daf2f4923f70348f0cd8fb79450a11b58017d2185e56c93e036af8c5d` |
| `S_stochastic` | 2 | `eval_S_stochastic_seed2.jsonl` | `eval_S_stochastic_seed2.jsonl` | 1200 | 0 | `c88d5381704b9a7d175ed8b7d019be51fc7799f43578b7db52145bb92bbbffd5` |
| `S_greedy` | 0 | `eval_S_greedy_seed0.jsonl` | `eval_S_greedy_seed0.jsonl` | 1200 | 0 | `3053d8305726911c27e7e96fffba4a4b3122e5fb5d953153c5cf45be9cd2c87a` |
| `S_greedy` | 1 | `eval_S_greedy_seed1.jsonl` | `eval_S_greedy_seed1.jsonl` | 1200 | 0 | `a47596c0a32348b1eb72bbd4764783f51efe90bd22b1fcc9e7ad48e5f8bc1f44` |
| `S_greedy` | 2 | `eval_S_greedy_seed2.jsonl` | `eval_S_greedy_seed2.jsonl` | 1200 | 0 | `ded7f31d38de59422a068482d8b8a5b293320ad0d279e692c81b3474221b4aa0` |

checkpoint：**没有新增**（零训练）。六个输入 checkpoint 的 sha256 见 §3 与 `manifest.json` 的 `read_only_inputs`。

### 13.1 发布后校验（`verify_publish.json`）

`verify_publish.py` 在发布之后重算一遍：`manifest.json` 里每个文件的 sha256、9 份原始 `eval_*.jsonl` 与 `.tmp_v520_x/` 源文件**逐字节相同**、每个文件 1,200 行、`decisions_cap == 600`、`invalid == false`、六个冻结 ckpt 重算仍与登记值一致、以及本轮引擎进程数 = 0。判定写在 `verify_publish.json` 的 `passed` 与 `problems` 里。

---

## 14. 偏差清单

1. **`S` 臂给 `v450_cf_label.py` 加了一个开关 `--decisions`**（默认仍是 300）：它的 eval 子命令把 `DECISIONS` 常量写死在 `run_episode()` 调用里，没有开关就无法在 600 决策预算下评测。这是任务书允许的唯一一处代码改动，改动前后 sha256、完整 diff（+9/−1）与**默认中性 A/B（40/40 episode 决策序列逐字段相同）** 见 §4。
2. **`T` 臂的执行口径是策略自身的采样（`Categorical.sample()`），不是 argmax**。预注册 §1 的括号写「`T` 用 greedy（其执行本来就是 argmax）」，但运行器 `v432_fork_arm.py` 的 eval 路径没有 argmax 开关——它就是 v4.4.0 dev 评测用的同一条路径（也就是产出 161/3,600 的那一条）。本轮**没有**为它加开关（加了就会改变臂的行为）。因此 `T` 的读数是「该 checkpoint 在自身采样分布下的表现」，与 v4.4.0 的 600 帧读法一致。
3. **`--work-dir` 指向 `.tmp_v520_x/work`**（默认 `.tmp_v432_arm` / `.tmp_v450_cf`）：把日志、私有 data 目录、`gate.json`、summary 全部收在本轮自己的目录里，不污染 v4.3.2/v4.3.3/v4.4.0/v4.5.0 的产物；不影响任何 episode 数值。
4. **`S` 臂的 stochastic 生成器种子沿用 v4.5.0 的 `seed*1000+7`**。1,200 帧的样本因此**不是** 600 帧样本的延长：一旦某个 episode 越过决策 300，随机流就移位了。这与 v5.1.0 §3.2 对 `C-fair` 的说明是同一个结构事实；本轮不把它当配对数据，也没有做任何检验。
5. **`T` 臂 policy seed 与 ckpt 一一对应**（`--policy-seed k` + `term_seedk.pt`），与 v4.4.0 dev 评测的命令形状逐字相同，只是 `--decisions` 从 300 变 600。
6. **`S` greedy 的描述性口径**：预注册 §1 写明 greedy 只作描述性补充。本文件照此只给原始计数与描述性统计，不把它当主终点，也不把 12 个 (种子,窗口) 的 greedy 结果当 3,600 个独立样本（见 §15 与 §8.2）。
7. **`diagnostics.json` 的完整性自检**把每个文件的 `decisions_cap`、行数、`invalid`、行内 `ckpt_sha256` 都断言了一遍；本轮的问题是 `[]`。
8. **`tools/rl/__pycache__/v450_cf_label*.pyc`** 是 `python -m py_compile` 的副产物（与 v4.4.0 §13 同类）；没有改 `touhou_rl/**`、没有改任何既有版本目录或预注册、没有 `git add`/`commit`、没有删除或移动任何资产。
9. **越界写入检查**（`footprint.json`，以本轮第一个产物为时间标记 `.tmp_v520_x/py/ckpt_assert.py` @ 2026-11-21T21:18:11`）：冻结目录里晚于标记的文件 **2** 个，其中**属于本轮的 0 个**；另外 2 个是**同时在跑的其他代理**写的（`['Document/Update/Alpha/v5.0.0/evidence/REG/manifest.json', 'Document/Update/Alpha/v5.0.0/evidence/REG/RUN.md']`，同一个窗口里还有 v5.3.0 的预注册与另一份 `.tmp_v530_t20` 训练进程），判定 `pass=True`。同一文件里重算了引擎、六个 ckpt、两个代码文件的 sha256。

---

## 15. 不能声称什么（预注册 §6 逐条）

* 不能声称「学会了 20 s 的躲弹幕」——本轮只是把 10 s 的技能放到更长预算里测；
* 不能把「均值更高」读成「任务成功率更高」（两者可反向，`R52`）；
* 不能声称像素臂结论（两个 runner 都只覆盖 state 臂）；
* 不能把 12 个 (种子,窗口) 的 greedy 结果当 3,600 个独立样本；
* 不能与 `C-fair` 的 600 帧数字（1.167%）直接比 P2 的 1.25%（两者分子分母不同，本轮的 P2 基线是 **15/1,200 = 1.25%**，来自 1,200 帧预算下的同一批 `C-fair` 数据）；
* 本文件**没有**做 P1/P2/P3/P4 的判定，也没有做任何检验（Fisher/置换/区间）；这些属于分析侧。

---

## 16. 一句话给上游

在 **600 决策（1,200 帧）预算**、同一批 dev 窗口（11/12/17/18）、起点 frame 8663、每 (种子,窗口) 300 条、**零训练**的口径下：`T` 均值 90.1172、中位数 46.0000、达到 300 决策 153/3600、活满 600 决策 1；`S`-stochastic 均值 127.8628、中位数 55.0000、达到 300 决策 504/3600、活满 600 决策 5；`S`-greedy 均值 179.5000、中位数 162.0000、达到 300 决策 900/3600、活满 600 决策 0。冻结的 `C-fair` 基线为均值 74.8575、中位数 54.0000、达到 300 决策 15/1,200、最长 486。以上都是原始计数与描述性统计，**没有检验，没有判定**。

