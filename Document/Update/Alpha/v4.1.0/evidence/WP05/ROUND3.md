# WP05.10 — 第 3 轮 DAgger 采集（v410 B0-20k / obs-v3，β=0.5）

状态：**已完成采集（目标 ≥50,000 decisions 已达标：50,787）**。本文件与
`round3.json` 都**不训练、不评测、不做 G410-2**：没有更新任何参数，没有跑
G410-2 确认集（60000-60199 未读），没有跑 dev-20，没有 arm 比较。第 3 轮是
**β=0.5**（每决策 50 % 概率执行教师动作、50 % 执行学生 argmax），访问的是
**师生混合分布**：既不是纯教师分布，也**不是**学生自主闭环。

- 上游（只读）：`Document/Update/Alpha/v4.1.0/evidence/WP05/ROUND2.md` /
  `round2.json`（第 2 轮 β=0.5，52,500）、`EVAL_BETA05_20K.md` /
  `train_beta05_20k.json`（本轮的 20k 步学生）。
- 采集器：`tools/rl/v410_dagger_collect.py`，SHA-256
  `3b55f2996bd31e02618a84a6d37f4a6466f946c522f1e530a1c63b1ba20f608f`（**未修改**）。
- 学生（输入）：`.tmp_v410_wp05_train_beta05_20k/b0_s0_dagger_step20000.pt`，
  2,941,293 B，SHA-256
  `15ae1fd5b9a6e0cbbddfd668bb342444bdb44db123b5f7e56abf3c5e7215bd95`，
  schema `v410-wp04-bc-arm-checkpoint/1`，arm `B0`，`ProbeNet` 731,802 参数（obs-v3），
  `steps=20000`，`seed=0`，`epochs=1`。
- 引擎：`/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern`，SHA-256
  `691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6`
  （采集器 `--expected-engine-sha` 强制校验通过）。
- obs 契约：`obs-v3`，digest
  `ef2fbd15385f26f425db2bfe855d105ee009023acb08c26916e811963553a105`；
  `play96x112 (4,112,96)` / `hud (1,56,160)` / `act_hist (8,18)`，
  `decision_frames=2`，`frame_stack=4`。
- 数据模板：`/root/v400-data/game`（只读；每 episode 派生私有
  `data/env-<seed>`、`data/shadow-<seed>`）。
- 权威证据：`Document/Update/Alpha/v4.1.0/evidence/WP05/round3.json`
  （SHA-256 `f1c6b8dbef230699a23e9db63132d1ac52431be3c16ea72fad8f3c9e91cf303c`，
  93,330 B）；运行目录 `.tmp_v410_wp05_round3/`（shards / logs / 两份批次报告 /
  恢复报告 / 审计，**不入库**，被 `.gitignore` 的 `.tmp_*/` 覆盖）。

**一句话**：15 集 = **50,787 decisions / 101,574 frames**，注入 **25,527**
（**0.502629**，β=0.5），教师可用 **50,787/50,787 = 1.0**，师生一致 39,055
（76.900 %）/ 不一致 **11,732（0.231004）**，每决策前后 HASH 对齐
**101,574/101,574 = 1.0**（0 mismatch）；14 集 `stop_reason=decisions`，
1 集 `stop_reason=death_stop`（seed 2048，1,787 decisions）；collector 口径
wall **8,837.21 s**（shell 口径 9,090 s）。

---

## 1. 参数映射（与工单字面参数的差异，必须先读）

采集器**没有** `--target-decisions`（本轮未改采集器）。等价的开关是
`--seeds`（支持区间）、`--decisions`（每集决策上限）、`--max-seconds`（整轮 wall 预算）：

| 工单要求 | 实际参数 |
|---|---|
| target-decisions ≥ 50,000 | **无该开关**：由 episodes × decisions 隐含；本轮 15 集 × 3,500 上限，实际 50,787 |
| decisions=3,500（每集上限） | `--decisions 3500` |
| max-frames=20,000 | `--max-frames 20000` |
| beta=0.5 | `--beta 0.5` |
| seeds | batchA `--seeds 2040-2054`；被 SIGTERM 后 batchB `--seeds 2044-2054`（2040-2043 已落盘） |
| stage 0 / normal / fast / stop-on-death | `--stage 0 --difficulty normal --mode fast`（`--stop-on-death` 默认开） |
| max-seconds=9,000 | batchA 9,000；batchB 9,000（均未触发截断） |
| 报告路径 | `.tmp_v410_wp05_round3/round3_batchA.json`（未写出，见 §2）/ `round3_batchA_recovered.json` / `round3_batchB.json` |

其余固定项：`--device cpu`、`--rng-seed 0`（每集 `rng_seed = 0 + seed`）、
`--trim-transition`（默认开）、`--keep-labelled-segment` 关、`--continue-on-error` 开。
seed 合法性由采集器 `check_seed` 强制：seeds 2040-2054 均 ≥ 21，不在 confirm
`60000-60199`、不在 dev `1000-1099`、不在 D410-S1 语料 `1-20`。

## 2. 机器状态、争用时间线、中止与恢复（本轮最重要的过程事实）

按要求开工前做了空闲确认；采集中途又出现两波**外部**任务，导致一次父代理主动
SIGTERM 和一次恢复采集。时间线（UTC，2026-11-13）：

| 时间 | 事件 | load(1m) |
|---|---|---|
| 07:05:22 | **空闲确认**：`v410_teacher_fast20`/`v410_student_eval`/`v410_dagger_collect`/`v400_teacher` 进程计数全为 0 | 0.38 |
| 07:05:30 | 单集计时探针（scratch `seed 3000`，独立 shard-root，**不进数据**）启动 | 0.11 |
| 07:13:00 | 探针结束：**433.121 s / 3,500 decisions**，exit 0 | — |
| 07:13:05 | **batchA 启动**（seeds 2040-2054，`--max-seconds 9000`） | 11.2（探针余波） |
| 07:20:19 | seed 2040 落盘：419.023 s | ~8 |
| 07:30:35 | seed 2041 落盘：**601.110 s**（当时未见 v410/v400 竞争进程，未捕获确切原因，与 round2 的 611 s 同类） | ~8 |
| 07:30:59 | **外部任务**：`v410_student_eval.py --checkpoint .tmp_v410_wp05_classweight/b0_s0_dagger_step5000.pt --seeds 1000-1019`（非本代理启动） | → 22–26 |
| 07:49:21 | seed 2042 落盘：**1,092.202 s**（争用最重；采集器 ~1,200 % CPU、两个引擎被压到 ~7 %/2.7 %） | 22–26 |
| 07:59:02 | seed 2043 落盘：565.070 s | ~20 |
| 08:06:49 | **父代理 SIGTERM batchA**（exit 143）：为让 tie-break 的 dev-20 评测（seeds 1000-1019，3600 s 上限）先跑。seed 2044 采集中被杀（约 7 min 46 s），未落盘；原始 `round3_batchA.json` **从未写出** | 12.9 |
| 08:07:12 | tie-break `v410_student_eval.py --checkpoint .tmp_v410_wp05_tiebreak/b0_s0_dagger_step5000.pt --seeds 1000-1019` 启动 | — |
| 08:15:35 | tie-break 结束（`.tmp_v410_wp05_tiebreak/eval_dev20.json` 写出） | 3.84 |
| 08:26:23 | **再次空闲确认**：四个 v410 进程计数全为 0，load 0.03 | 0.03 |
| 08:26:27 | **batchB 启动**（seeds 2044-2054，`--max-seconds 9000`） | 0.11 |
| 08:26–09:42 | 干净口径：2044 407.547 s、2045 419.008、2046 413.820、2047 409.115、2049 412.001、2050 407.037、2053 535.858 | ~14 |
| 09:40:27 | seed 2052 落盘：**897.142 s**（该时段 load 17–22，`ps` 只看到本采集器与两个引擎，未捕获确切原因；候选是宿主侧 IO/其它非 WSL 进程） | 17–22 |
| 10:01:17 | **外部任务**：`python -m touhou_rl.v420.reslot ... --seeds 10 --run-id T02d`（v4.2 reslot，非本代理启动） | ~20 |
| 10:07:35 | seed 2054 落盘：**975.154 s**（与上面的 v420 reslot 进程重叠） | 22.7 |
| 10:04:13 | **batchB 结束，exit 0**（11/11 集全部产出 shard，未触发 wall 预算截断） | 22.7 |
| 10:04:13 | batchA 的 4 集 + batchB 的 11 集 = 15 集，50,787 ≥ 50,000 | — |

端到端：07:05:30 → 10:04:13 = **10,723 s（2 h 58 min 43 s）**；其中
batchA 3,224 s（含被杀的 seed 2044 空转）、两批之间的调度空档 1,178 s
（08:06:49–08:26:27）、batchB shell 5,866 s。

**batchA 的报告为何是“重建”的**：采集器只在整轮结束时写 `--out`，SIGTERM 发生在
seed 2044 执行中，因此 `round3_batchA.json` 不存在。4 个幸存 shard 的记录由
`.tmp_v410_wp05_round3/recover_batchA.py` 从**采集器自己写的 `shard.json`** +
采集器 stdout 的 `wall=` 行重建（`record_source=reconstructed_from_shard_json`，
批次级 `recovered: true`、`aborted: {killed_at, killed_by, in_flight_seed,
seeds_not_collected, raw_report_written:false}`）。**没有估算任何数值**，且这 4 个
shard 同样通过 §5 的独立审计。重建报告 SHA-256
`b3dfd97bf127cb34fb8352980782e4dba3b65ba04b8be4bb399af81753d06d18`。
seed 2044 的 partial staging 在后来的 batchB 里由采集器自己清掉并重采，未删除任何
已落盘 shard。

## 3. 实际命令与退出码

均在 `cd /mnt/d/WorkShop/Touhou_RL` 下执行，包在
`xvfb-run -a -s "-screen 0 1024x768x24"` 里。

计时探针（只用于单集计时，**不产出数据**；`timing/` 独立 shard-root，`exit 0`）：

```bash
xvfb-run -a -s "-screen 0 1024x768x24" /root/v400-venv/bin/python \
  tools/rl/v410_dagger_collect.py \
  --checkpoint .tmp_v410_wp05_train_beta05_20k/b0_s0_dagger_step20000.pt \
  --seeds 3000 --beta 0.5 --decisions 3500 --max-frames 20000 \
  --stage 0 --difficulty normal --mode fast \
  --engine /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern \
  --data-dir /root/v400-data/game \
  --data-root .tmp_v410_wp05_round3/timing/data \
  --shard-root .tmp_v410_wp05_round3/timing \
  --work-dir .tmp_v410_wp05_round3/timing/logs \
  --continue-on-error --max-seconds 1800 \
  --out .tmp_v410_wp05_round3/timing/timing_probe.json
# EXIT 0；seed 3000：3500 decisions / 7000 frames / 1728 inj (0.493714) /
# 799 disagreement / HASH 7000/7000 / wall 433.121 s
```

批次 A（主跑；**被父代理 SIGTERM**，`EXIT_CODE=143`，无原始报告）：

```bash
xvfb-run -a -s "-screen 0 1024x768x24" /root/v400-venv/bin/python \
  tools/rl/v410_dagger_collect.py \
  --checkpoint .tmp_v410_wp05_train_beta05_20k/b0_s0_dagger_step20000.pt \
  --seeds 2040-2054 --beta 0.5 --decisions 3500 --max-frames 20000 \
  --stage 0 --difficulty normal --mode fast \
  --engine /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern \
  --data-dir /root/v400-data/game \
  --data-root .tmp_v410_wp05_round3/data \
  --shard-root .tmp_v410_wp05_round3 \
  --work-dir .tmp_v410_wp05_round3/logs \
  --continue-on-error --max-seconds 9000 \
  --out .tmp_v410_wp05_round3/round3_batchA.json
# EXIT_CODE=143（08:06:49Z 被 SIGTERM；4 集完成 = 14,000 decisions；无原始报告）
```

批次 B（中止后**从 seed 2044 恢复**；`EXIT_CODE=0`）：

```bash
xvfb-run -a -s "-screen 0 1024x768x24" /root/v400-venv/bin/python \
  tools/rl/v410_dagger_collect.py \
  --checkpoint .tmp_v410_wp05_train_beta05_20k/b0_s0_dagger_step20000.pt \
  --seeds 2044-2054 --beta 0.5 --decisions 3500 --max-frames 20000 \
  --stage 0 --difficulty normal --mode fast \
  --engine /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern \
  --data-dir /root/v400-data/game \
  --data-root .tmp_v410_wp05_round3/data \
  --shard-root .tmp_v410_wp05_round3 \
  --work-dir .tmp_v410_wp05_round3/logs \
  --continue-on-error --max-seconds 9000 \
  --out .tmp_v410_wp05_round3/round3_batchB.json
# EXIT_CODE=0（11/11 集全部产出 shard，未触发 wall 预算截断）；报告 47,519 B，SHA e1fbc752…2b14df3
```

诊断探针（**不是数据**，只为确认争用机理）：在 batchA 争用期间以
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`
跑 seed 3001 / 350 decisions，得到 109.393 s（≈3.2 decisions/s），与 batchA 当时的
3.2 decisions/s **相同** → OpenMP 线程数不是瓶颈，最终采集**没有**使用这些环境覆盖。
该探针 shard 在 `timing2/`，不计入数据集。

**没有 batchC**：batchA 的 14,000 + batchB 的 36,787 = 50,787 ≥ 50,000，
`round3.json.round3.stopped_on_wall_budget=false`，`seeds_not_collected=[]`。

## 4. 真实结果

| 指标 | 值 |
|---|---|
| episodes（有 shard） | **15**（计划 15：seeds 2040-2054） |
| episodes 失败 | 0 |
| decisions（标注决策点） | **50,787**（目标 50,000，`target_met=true`；余量 787） |
| frames（提交帧） | 101,574（每决策 2 帧） |
| injection_rate（实测） | **0.502629**（25,527/50,787，β=0.5，偏差 **+0.002629**；每集 0.4851–0.5206） |
| teacher_available | **50,787/50,787 = 1.0**（无 unlabelable 决策，无 `teacher_unavailable` 集） |
| agreement（师生首动作一致） | **39,055**（76.900 %） |
| disagreement | **11,732**（**23.100 %**，`disagreement_rate=0.231004`） |
| HASH 对齐（每决策前后各一次） | **101,574/101,574 equal，0 mismatched，rate=1.0** |
| stop_reason | **14 × decisions + 1 × death_stop**（seed 2048） |
| 采集器 wall（两批内部计时之和） | **8,837.21 s**（batchA 3,224.0 + batchB 5,613.21） |
| 其中落在 episode 内的 wall | **8,290.157 s**（15 集相加）；其余 547.053 s 是每批启动/收尾 |
| shell 起止时钟合计 | **9,090 s**（A 07:13:05→08:06:49 = 3,224 s；B 08:26:27→10:04:13 = 5,866 s） |
| 端到端（含探针、中止、等待） | 07:05:30→10:04:13 = **10,723 s（2 h 58 min 43 s）** |
| 吞吐（含争用，collector 口径） | **5.7469 decisions/s**（50,787 / 8,837.21） |
| 吞吐（干净口径） | **8.35–8.60 decisions/s**（3,500 decisions / 407–419 s；见 §4.1 的 2044-2047/2049/2050） |
| 单集 wall | min **223.816 s**（2048 死亡早停）/ median 419.023 / mean 552.677 / max **1,092.202** |
| 数据体量 | shards **2,773,301,293 B（2.6 GiB）** + data 1.4 MB |

### 4.1 每 episode

| seed | decisions | frames | injections | rate | agreement | disagreement | HASH equal/total | stop | wall_s | record |
|---|---|---|---|---|---|---|---|---|---|---|
| 2040 | 3500 | 7000 | 1808 | 0.516571 | 2785 | 715 | 7000/7000 | decisions | 419.023 | reconstructed |
| 2041 | 3500 | 7000 | 1755 | 0.501429 | 2557 | 943 | 7000/7000 | decisions | 601.110 | reconstructed |
| 2042 | 3500 | 7000 | 1701 | 0.486000 | 2571 | 929 | 7000/7000 | decisions | 1092.202 | reconstructed |
| 2043 | 3500 | 7000 | 1776 | 0.507429 | 2806 | 694 | 7000/7000 | decisions | 565.070 | reconstructed |
| 2044 | 3500 | 7000 | 1786 | 0.510286 | 2760 | 740 | 7000/7000 | decisions | 407.547 | collector |
| 2045 | 3500 | 7000 | 1760 | 0.502857 | 2725 | 775 | 7000/7000 | decisions | 419.008 | collector |
| 2046 | 3500 | 7000 | 1768 | 0.505143 | 2809 | 691 | 7000/7000 | decisions | 413.820 | collector |
| 2047 | 3500 | 7000 | 1775 | 0.507143 | 2720 | 780 | 7000/7000 | decisions | 409.115 | collector |
| 2048 | **1787** | **3574** | 884 | 0.494684 | 1326 | 461 | 3574/3574 | **death_stop** | 223.816 | collector |
| 2049 | 3500 | 7000 | 1766 | 0.504571 | 2701 | 799 | 7000/7000 | decisions | 412.001 | collector |
| 2050 | 3500 | 7000 | 1741 | 0.497429 | 2606 | 894 | 7000/7000 | decisions | 407.037 | collector |
| 2051 | 3500 | 7000 | 1733 | 0.495143 | 2625 | 875 | 7000/7000 | decisions | 512.254 | collector |
| 2052 | 3500 | 7000 | 1754 | 0.501143 | 2694 | 806 | 7000/7000 | decisions | 897.142 | collector |
| 2053 | 3500 | 7000 | 1822 | 0.520571 | 2749 | 751 | 7000/7000 | decisions | 535.858 | collector |
| 2054 | 3500 | 7000 | 1698 | 0.485143 | 2621 | 879 | 7000/7000 | decisions | 975.154 | collector |

观测事实（**不是能力结论**）：14 集在 3,500 决策（7,000 帧 ≈ 117 s 游戏时间）内
没有触发 `death_stop` / `stage_clear` / `frame_cap`；**seed 2048 在第 1,787
个决策（3,574 帧）触发 `death_stop`**，是三轮 DAgger 里第一集因死亡早停的
episode（该 episode 仍写出完整 shard，`stop_reason=death_stop`）。因此本轮
episode 长度不齐（1,787 vs 3,500），总决策 50,787 的余量只有 787。
`teacher_available=1.0` 只覆盖这 50,787 个被访问状态，**不代表**教师对所有状态都可用。

## 5. 独立审计（不依赖采集器自报）

`.tmp_v410_wp05_round3/audit_round3.py`（SHA-256
`40bcc45b312f6465582cd5b2d66d20f3736f3a01d15f1ef547f4cb4ec908ea41`）只读
`shard.json` + `labels.jsonl` + `obs/*.npy` 重算（结果
`.tmp_v410_wp05_round3/audit_round3.json`，SHA-256
`25b6c559834f9b659798bd972fd5290196c1c334b1d30386f123927ce0309912`，69,451 B）：
**15 个 shard、50,787 行全过，`verdict=ok`、`problems=[]`、`complete=true`**。

| 检查 | 结果 |
|---|---|
| `labels.jsonl` 行数 = `decisions` = obs 行数（每 shard） | 15/15 通过（总 50,787 行） |
| `labels.jsonl` / `shard.json` / 三平面 `.npy` sha256 = manifest | 15/15 通过 |
| obs 形状/dtype：`(N,4,112,96)`、`(N,1,56,160)`、`(N,8,18)` uint8 | 15/15 通过 |
| manifest `frames == 2 × decisions`、`frames_per_decision == 2` | 15/15 通过 |
| manifest alignment：`boundaries == 2 × decisions`、equal = boundaries、mismatched = 0 | 15/15 通过 |
| `injected == (draw < beta=0.5)` | **50,787/50,787**（0 违例） |
| **draw 序列可由 `np.random.default_rng(seed)` 逐值复现**，且 `draw_sequence_sha256` 可重算 | **50,787/50,787**（0 违例） |
| `executed == teacher`（注入时）/ `executed == student, bomb=0`（未注入时），`mixing_source` 相符 | **50,787/50,787**（0 违例） |
| `agreement == (student_cand == teacher_cand)` 且 `teacher_available == (chosen_plan != None)` | **50,787/50,787**（0 违例） |
| 行内 `beta` 均为 0.5、`decision`/`obs_row`/`frame`/`frames_advanced` 单调自洽 | 0 违例 |
| `hash_pre == env_hash_pre` 且 `hash_post == env_hash_post`，四个 hash 均为 16-hex | **101,574/101,574**（0 违例，rate **1.0**） |
| `act_hist[t]` = 实际执行动作 `a[t-8..t-1]` 的 one-hot（bomb 不入历史，越界补零行） | 0 违例 |
| `query_status` 与 `verified_mask` 严格互逆 | 50,787/50,787（0 违例） |
| 教师通道：`raw_geo_score` 18 维有限、`verified.first_action` 与 `verified_mask` 一致、`chosen_verified` 正确 | 0 违例 |
| **`student_cand` 用 checkpoint 重推理**（ProbeNet argmax on 存储 obs，~//255 归一化） | **50,787/50,787 逐行相等（0 违例）** |
| per-episode `stop_reason` 合法（14 decisions / 1 death_stop） | 15/15 通过 |

审计与采集器报告**独立吻合**（`round3.json.round3.collector_vs_audit.all_match=true`，
逐项 decisions / injections / teacher_available / agreement / disagreement /
HASH boundaries / equal / mismatched 全等）。审计的 `injection_rate=0.502629`、
`disagreement_rate=0.231004` 与 `round3.json` 完全一致；这也从数据侧证明 β=0.5
是**实测**的（不是把注入率写成 1.0 的伪造）。计时探针 shard（seed 3000，3,500 行）
也用同一脚本单独审过（`--target-decisions 0`，verdict=ok，student 重推理 3,500/3,500
相等），说明脚本在独立 shard 上同样成立。

审计脚本的自检性：它不复用采集器的任何统计函数，只读 shard 文件；`student_cand`
重推理与 draw 复现是采集器**没有自我报告过**的两个独立证据维度。

## 6. 数据布局（运行目录，不入库）

```
.tmp_v410_wp05_round3/
  shards/dagger-s0d1seed2040 … dagger-s0d1seed2054/      # 15 个，合计 2,773,301,293 B
    shard.json      # decisions/frames/β/injection/alignment/checkpoint/engine/obs/labels
    labels.jsonl    # 每决策一行：draw/injected/student_cand/teacher_cand/executed_cand
                    #   + 原始教师 raw_geo_score/verified/verified_mask/chosen_plan
                    #   + resources/events/query_status/survival_status(deferred)
                    #   + hash_pre/hash_post/env_hash_pre/env_hash_post/hashes_equal_*
    obs/play96x112.npy (N,4,112,96)  obs/hud.npy (N,1,56,160)  obs/act_hist.npy (N,8,18)
  data/env-<seed>/ data/shadow-<seed>/   # 每集私有引擎数据目录（score.dat 不复用）
  logs/batchA.log logs/batchB.log logs/batchA.exit(143) logs/batchB.exit(0)
  logs/monitor.log logs/timing_probe.log logs/omp_probe.log logs/audit_round3.log
  round3_batchB.json                    # 采集器原始报告（11 集，exit 0）
  round3_batchA_recovered.json          # 2040-2043 的重建记录（exit 143，显式标注 recovered）
  timing/timing_probe.json              # 计时探针记录（seed 3000，不是数据）
  timing2/omp_probe.json                # OMP 诊断探针（seed 3001，不是数据）
  audit_round3.py audit_round3.json     # 独立审计脚本与结果
  recover_batchA.py derive_round3.py    # 批次恢复 / 证据合并脚本
  monitor.sh sample_cpu.sh threads.sh diagnose_contention.sh abort_facts.sh ...
```

shard key 由采集器生成：`dagger-s0d1seed<seed>`（stage 0 / difficulty 1）。

## 7. 限制（必须与结论一起读）

1. **β=0.5 是混合分布**：每 3,500 决策中约 1,750 次执行教师动作、约 1,750 次执行
   学生动作，数据里两者都有。它比第 1 轮（β=1.0，纯教师）更接近学生分布，但**不是**
   学生闭环。
2. **不是 β=0 轮**：纯学生执行轮尚未开始，本轮不能替代它。
3. **不是 G410-2**：没有跑确认集 60000-60199，没有过关率、没有死亡率的门判定。
4. **未训练**：采集器不更新参数、不写 checkpoint；本文件不含任何模型结论。
   50,787 条数据是**后续训练的输入**，本轮没有用它训练。
5. **batchA 的 4 条记录是重建的**：原始 `round3_batchA.json` 因 SIGTERM 从未写出。
   重建只读采集器写的 `shard.json` 与它自己 stdout 的 `wall=` 行；数据本身
   （labels/obs/HASH/student 重推理）由 §5 的独立审计验证，未做任何估算或补写。
6. **wall 口径被争用污染**：batchA 的 3,224 s 含 seed 2044 被杀的 ~466 s 空转；
   2041/2042/2052/2054 的 601/1,092/897/975 s 是异常值（2042 与 classweight eval
   重叠；2054 与 v420 reslot 重叠；2041/2052 未捕获确切原因，候选是宿主侧 IO/其它
   非 WSL 进程），其余 9 集为 407–566 s。所有吞吐数字**同时**给出含争用与干净两种口径。
7. **seed 2048 因死亡早停**（1,787 decisions / 3,574 frames，`stop_reason=death_stop`）：
   数据仍完整、审计通过，但 episode 长度不齐，总决策余量只有 787（50,787 - 50,000）。
8. **只有自然开局**：WP05.3 的 50/30/20 起点采样与 WP05.4 的聚合采样仍未实现，
   这批数据只有“关首自然开局”这一类起点。
9. **单阶段**：只跑 `stage 0 / normal / team 0`，没有其它阶段/难度。
10. **`teacher_available=1.0` 的取值范围**：只覆盖 20k 步学生在 β=0.5 下访问到的
    50,787 个状态；不能外推成“教师对所有状态可用”。
11. **每 shard 的 `not_claimed` 是 WP05.0 的 smoke 样板文字**（如“this smoke collects
    <=600”）：采集器（只读、本轮不得修改）把它硬编码进 `shard.json`。本轮权威免责
    声明是 `round3.json` 的 `not_claimed_round3`；`round3.json.not_claimed` 仍是
    采集器原文，故意不改写，以便读者看出差异来源。
12. **`teacher.decision_frames=2`**：v410 每决策执行教师 2-slot 计划的第 1 个 slot，
    第 2 个 slot 只用于打标签；这是 obs-v3 的决策周期约束。
13. **运行目录不入库**：`round3.json`/`ROUND3.md` 是唯一入库产物；shards（2.6 GiB）、
    logs、原始批次报告、审计 JSON 都在 `.tmp_v410_wp05_round3/`，被 `.gitignore`
    的 `.tmp_*/` 覆盖。

## 8. not_claimed

- 不是 G410-2（v4.1.0 验收门），未测量、未尝试；
- 不是 50k β=0 轮（本轮 β=0.5，仍有半数教师动作）；
- 不是训练、不是评测、不是 arm 比较、不是选模；
- 不声称学生变强、不声称配方有效、不给任何模型结论；
- 不声称 round 2（52.5k）与 round 3（50.787k）哪个更好——本轮没有训练也没有评测；
- 不声称起点/聚合采样的 50/30/20 已验证；
- 不声称 `survival_status` 通道（留给 v410 relabel 阶段）；
- 不读 confirm split `60000-60199`，不读 dev pool，不重采 D410-S1 语料。

## 9. 下一建议

1. **训练（不属于本工作包）**：用本轮 50,787（β=0.5，20k 步学生访问的分布）与
   round 2 的 52,500（β=0.5，50k 步学生）、round 1 的 56,000（β=1.0）、S1 的
   46,397 行做混合；混合比例与轮次权重必须**先预注册**，不要事后挑。
2. **β=0 轮要单独预注册**：纯学生闭环会出现死亡/过关导致的 episode 长度不均
   （本轮 2048 已出现 death_stop），需要先定好“每集上限 / 总决策数 / 失败集是否计入”
   的口径；若要 50k 目标，建议按“有 shard 的 decisions 总数”验收并预留 >5 % 余量。
3. **采集与其它重任务串行**：本轮两波外部任务（classweight dev-20、tie-break dev-20、
   v4.2 reslot）把 ~1 h 的干净工作量拖成 2 h 59 min 端到端，并导致一次 SIGTERM +
   恢复。建议在启动 50k 级采集前把评测/教师数据生产排到别的时段，并在 batch 开始后
   用 `load`/`ps` 做前后各一次记录。
4. **不要重跑 seeds 2040-2054**：shard 已存在，采集器会 fail-closed 拒绝覆盖；
   需要补充数据时用新 seed（2055+）或新 shard-root，且**不得覆盖**已有 shard。
5. **relabel 阶段**补 `survival_status`；本轮 15 个 shard 的行里该字段仍是 `deferred`。
6. 若要把吞吐固化成预算常数，用本轮干净口径 **407–419 s/集（≈8.35–8.60 decisions/s）**，
   不要用含争用的 5.75 decisions/s；11 集批次的 wall 预算建议 ≥ 9,000 s。
