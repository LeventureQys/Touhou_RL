# WP05.13 — tie-break 重新标目标：5,000 步 B0 + 20 dev（探索性）

> **一句话**：52,500 条 DAgger 决策里 **34,732 条**（66.16 %，即全部 idle 行）从 idle 改标为“打平集合里的非 idle 动作”，DAgger 的 idle 目标从 **66.16 %** 降到 **0.00 %**（混label 先验只剩 S1 的 8.79 %）；20 dev 的 idle 从 62.84 % 掉到 **18.50 %**，但仍是 **0/20 过关**、mean 1721.3（5k none 1689.1）。

> **边界**：这是 **WP05.13 的探索性受控实验**，不是 G410-2，不设门、不是过关率、不是 development score。**被改标的方向从未被引擎验证**——教师只验证了每条决策的 chosen 候选——所以“并列方向同样安全”本文件不主张；结果只用于判断 tie-break 先验假设。另外，**确定性轮换把标签噪声推得很高**（改标行条件熵下限 E[ln k] = 2.63），因此本臂的离线 loss/top1 与 5k none 不可直接比较。

生成时间：`2026-11-13T08:04:31Z`（dev 数据 `2026-11-13T08:15:28Z`）　·　证据：[`train_tiebreak.json`](train_tiebreak.json)　·　运行目录：`.tmp_v410_wp05_tiebreak/`　·　自检：**43/43** 通过

---

## 0. 关键数字

| 项 | 值 |
|---|---|
| 被改标行数 | **34,732 / 52,500 = 66.16 %** |
| 未被改标的 idle 行 | 0 |
| chosen 不在自己最大值集合的行 | 0 |
| 打平集合大小 18 / 2 / 1 | 23,404 / 2,429 / 11,287 |
| DAgger idle 目标 | 34,732 → 0 |
| DAgger focus 目标 | 3.46 % → 40.46 % |
| 训练 | 5,000 × 128 = 640,000；loss 2.0346、top1 0.3554、macroR 0.2387 |
| checkpoint | `adc4fa9b8b5f2b57e059a99f81e0082156737593db92f962adabc1f07857e4d0` |
| 20 dev 过关 | **0/20**（20×death_stop） |
| 20 dev frames | mean **1721.30**、median 1592.0、min 1163、max 3063、sd 463.41 |
| 20 dev idle | **18.50 %**（逐局均值 19.24 %） |
| 20 dev unique actions | mean 14.7 |
| 对照 5k none | 0/20、mean 1689.1、idle 62.84 % → Δmean +32.2（+1.91 %）、Δidle -44.35 pp |

## 1. 设计与被改标的行

| 项 | 规则 |
|---|---|
| 分数还原 | `true[i] = raw_geo_score[i] + discount * (i != chosen); raw_geo_score is stored post-discount` |
| discount | **5.0**（`shard.json:teacher.unverified_discount`） |
| epsilon | **1e-06** |
| 打平集合 | `{i : max(true) - true[i] <= epsilon}` |
| 触发条件 | chosen == 0 (idle), idle is inside the maximiser set, and the maximiser set contains at least one candidate != 0 |
| 目标选择 | `non_idle_tied[(row_index + stable_row_hash(shard, row)) % len(non_idle_tied)]; stable_row_hash = first 16 hex digits of sha256('<shard>:<row>')` |
| non-idle 定义 | candidate != 0; candidate 9 (focus-idle) is a non-idle candidate by this definition and is recorded separately in the histogram |
| 其它行 | every row outside the gate keeps its original chosen |

18 类目标分布（DAgger 52,500 行）：

| # | 动作 | 原标签 | 改标后 | Δ | 改标后占比 |
|---|---|---|---|---|---|
| 0 | `idle` | 34,732 | 0 | -34,732 | 0.00 % |
| 1 | `N` | 410 | 2,902 | +2,492 | 5.53 % |
| 2 | `NE` | 1,696 | 3,350 | +1,654 | 6.38 % |
| 3 | `E` | 5,447 | 7,218 | +1,771 | 13.75 % |
| 4 | `SE` | 425 | 2,121 | +1,696 | 4.04 % |
| 5 | `S` | 473 | 3,087 | +2,614 | 5.88 % |
| 6 | `SW` | 1,714 | 3,390 | +1,676 | 6.46 % |
| 7 | `W` | 5,419 | 7,154 | +1,735 | 13.63 % |
| 8 | `NW` | 365 | 2,036 | +1,671 | 3.88 % |
| 9 | `focus-idle` | 0 | 2,690 | +2,690 | 5.12 % |
| 10 | `focus-N` | 40 | 2,667 | +2,627 | 5.08 % |
| 11 | `focus-NE` | 573 | 2,282 | +1,709 | 4.35 % |
| 12 | `focus-E` | 447 | 2,526 | +2,079 | 4.81 % |
| 13 | `focus-SE` | 127 | 1,914 | +1,787 | 3.65 % |
| 14 | `focus-S` | 56 | 2,639 | +2,583 | 5.03 % |
| 15 | `focus-SW` | 363 | 2,221 | +1,858 | 4.23 % |
| 16 | `focus-W` | 131 | 2,315 | +2,184 | 4.41 % |
| 17 | `focus-NW` | 82 | 1,988 | +1,906 | 3.79 % |

改标后 focus-idle（候选 9）2,690 行、focus 合计 40.46 %；水平 E+W 27.38 %、竖直 N+S 11.41 %、斜向 20.76 %。

与 `IDLE_DIAG.md` §7 交叉核对：全打平桶（18）**23,404** 完全一致；其余桶与诊断的精确相等口径逐桶差 ≤ 2（差值只来自本计划用 epsilon 容差、诊断用精确相等的 5 行）；idle 标签总数 34,732 与诊断一致，且 idle 从不是唯一最大值。

逐 shard：

| seed | shard | 行数 | idle 原标签 | 改标 | 改标占比 |
|---|---|---|---|---|---|
| 2025 | `dagger-s0d1seed2025` | 3,500 | 2,340 | 2,340 | 66.86 % |
| 2026 | `dagger-s0d1seed2026` | 3,500 | 2,321 | 2,321 | 66.31 % |
| 2027 | `dagger-s0d1seed2027` | 3,500 | 2,211 | 2,211 | 63.17 % |
| 2028 | `dagger-s0d1seed2028` | 3,500 | 2,256 | 2,256 | 64.46 % |
| 2029 | `dagger-s0d1seed2029` | 3,500 | 2,401 | 2,401 | 68.60 % |
| 2030 | `dagger-s0d1seed2030` | 3,500 | 2,287 | 2,287 | 65.34 % |
| 2031 | `dagger-s0d1seed2031` | 3,500 | 2,318 | 2,318 | 66.23 % |
| 2032 | `dagger-s0d1seed2032` | 3,500 | 2,274 | 2,274 | 64.97 % |
| 2033 | `dagger-s0d1seed2033` | 3,500 | 2,435 | 2,435 | 69.57 % |
| 2034 | `dagger-s0d1seed2034` | 3,500 | 2,370 | 2,370 | 67.71 % |
| 2035 | `dagger-s0d1seed2035` | 3,500 | 2,394 | 2,394 | 68.40 % |
| 2036 | `dagger-s0d1seed2036` | 3,500 | 2,266 | 2,266 | 64.74 % |
| 2037 | `dagger-s0d1seed2037` | 3,500 | 2,349 | 2,349 | 67.11 % |
| 2038 | `dagger-s0d1seed2038` | 3,500 | 2,209 | 2,209 | 63.11 % |
| 2039 | `dagger-s0d1seed2039` | 3,500 | 2,301 | 2,301 | 65.74 % |

## 2. 训练（与 5k none 预算完全相同）

| 项 | tie-nonidle | 5k none |
|---|---|---|
| steps × batch | 5,000 × 128 = 640,000 | 同上 |
| S1 / DAgger | 128,000 / 512,000 | 同上 |
| loss | **2.0346** | 0.6586 |
| top1 | **0.3554** | 0.7993 |
| macroR | **0.2387** | 0.2733 |
| 吞吐 | 2441.47 samples/s | 1,512.83 samples/s |
| GPU 峰值 | 252.11 MiB | 252.11 MiB |
| checkpoint | `adc4fa9b8b5f2b57e059a99f81e0082156737593db92f962adabc1f07857e4d0` | `692fdc61dc473ff10657d2a0b1a37434d3b24561fedb9798a41a38086bdbd120` |

loss 实际看到的采样标签先验：idle 8.79 %、focus 35.69 %；DAgger 流 top1 0.2928、S1 流 top1 0.6059。

**loss/top1 与 5k none 不可直接比**：确定性轮换让相邻（几乎相同的冻结）状态拿到不同目标，改标行的条件熵下限是 **E[ln k] = 2.6313**（打平集合均值 14.56），整条 DAgger 流的下限约 **1.9108**（未改标行按 5k none 的 DAgger loss 0.5024 计）。观测 DAgger 流 loss 2.2032、top1 0.2928（17 类均匀 chance 5.88 %），说明模型已拟合到接近这个标签噪声地板，而不是“只差步数”。

## 3. 20 dev（seeds 1000-1019，S1N，`--stop-on-death`）

| seed | frames | idle 占比 | unique | 结果 |
|---|---|---|---|---|
| 1000 | 1354 | 20.38 % | 15 | death_stop |
| 1001 | 2281 | 18.23 % | 16 | death_stop |
| 1002 | 1558 | 22.34 % | 12 | death_stop |
| 1003 | 1163 | 20.27 % | 14 | death_stop |
| 1004 | 1285 | 22.24 % | 15 | death_stop |
| 1005 | 1368 | 19.01 % | 14 | death_stop |
| 1006 | 1395 | 22.49 % | 15 | death_stop |
| 1007 | 1886 | 15.69 % | 16 | death_stop |
| 1008 | 1831 | 17.03 % | 14 | death_stop |
| 1009 | 1980 | 17.47 % | 16 | death_stop |
| 1010 | 1583 | 16.92 % | 16 | death_stop |
| 1011 | 1471 | 19.97 % | 13 | death_stop |
| 1012 | 1416 | 22.88 % | 14 | death_stop |
| 1013 | 1658 | 20.87 % | 13 | death_stop |
| 1014 | 1820 | 16.92 % | 16 | death_stop |
| 1015 | 1601 | 24.72 % | 14 | death_stop |
| 1016 | 1532 | 22.98 % | 12 | death_stop |
| 1017 | 1614 | 21.44 % | 16 | death_stop |
| 1018 | 2567 | 11.06 % | 16 | death_stop |
| 1019 | 3063 | 11.81 % | 17 | death_stop |

| 聚合 | 值 |
|---|---|
| 过关 | **0/20 = 0.00 %** |
| frames | mean **1721.30**、median 1592.0、min 1163、max 3063、sd 463.41 |
| idle | pooled **18.50 %**、逐局均值 19.24 % |
| unique actions | mean 14.7（12–17） |
| 决策数 | 17,218 |
| 终止原因 | 20×death_stop |
| 逐局 wall time 合计 | 480.6 s |

## 4. 对照组

| 臂 | 预算 | loss | top1 | macroR | 过关 | mean | median | idle | unique |
|---|---|---|---|---|---|---|---|---|---|
| tie-nonidle 5k（本文件） | 5k | 2.0346 | 0.3554 | 0.2387 | 0/20 | 1721.30 | 1592.0 | 18.50 % | 14.7 |
| none 5k（WP05.8） | 5k | 0.6586 | 0.7993 | 0.2733 | 0/20 | 1689.10 | 1605.0 | 62.84 % | 12.5 |
| idle-cap 5k（WP05.12） | 5k | 0.6568 | 0.7973 | 0.3142 | 0/20 | 1693.30 | 1610.5 | 59.77 % | 10.2 |
| none 20k（WP05.9） | 20k | 0.3245 | 0.9005 | 0.5904 | 0/20 | 1714.65 | 1619.5 | 60.87 % | 12.45 |

配对（同 20 个 seed，tie-nonidle − 5k none）：**9 长 / 11 短**，mean +32.20 帧（+1.91 %）、median -13.0、idle -44.35 pp；分布变宽而不是整体变长：min 1163（5k none 1530）、max 3063（2213）、sd 463.4（5k none 204.4）。

## 5. 读法与限制

**读法**：tie-break 先验被推到极端（DAgger idle 目标 0 %、混label 先验 8.79 %），20 dev 的 idle 从 62.84 % 掉到 18.50 %，但过关仍是 0/20、mean 1721.3（+1.91 %）。所以在这套 5k 预算/语料下，**把 idle 标签全部翻向移动并不能解锁过关**：tie-break 先验是 idle 标签的来源，但不是 0/20 的唯一原因。

**H1 检验（dev idle 是否跟随标签先验）**：先验从 61.72 % 改到 8.79 %，dev idle 落在 18.50 %（先验差 +9.71 pp；5k none 为 +1.13 pp）。方向支持 H1（idle 跟着先验一起下行），但本臂残差明显变大：先验不再是唯一约束，闭环状态分布（以及 S1 半 43.96 % 的 idle）也在贡献。

**限制**（全部同样重要）：

- only the DAgger half is re-labelled; the D410-S1 half keeps its own labels, so the mix prior is 8.79 % idle (S1 43.96 % x 20 %), not 0 %
- the teacher never emitted candidate 9 (focus-idle) in 52,500 rows, but the literal non-idle pool includes it: 2,690 rows are re-labelled to focus-idle
- the 18-way geometry score has no focus discrimination on 23,488 rows, so the rotation puts about half of the moved rows on a focus action; the DAgger focus target share rises from 3.46 % to 40.46 %
- a row whose chosen candidate is not among the recovered maximisers is left untouched (0 rows in this corpus)
- the score recovery depends on the documented conventions unverified_discount = 5.0 and verify_k = 1 read from shard.json; if either is wrong the tie sets change
- the offline loss/top1 are not comparable with the 5k-none arm: the rotation makes the changed rows' conditional entropy at least 2.6313 CE, so a lower fit is expected by construction
- the dev episodes ran after the round-3 collection was stopped by the parent (not by this task); the wait is recorded in the run log

## 6. 复现

```text
python -m touhou_rl.v410.dagger.tiebreak --shards-root .tmp_v410_wp05_round2/shards --seeds 2025-2039 --out .tmp_v410_wp05_tiebreak/tiebreak_plan.json --rows-out .tmp_v410_wp05_tiebreak/tiebreak_rows.jsonl
python -m touhou_rl.v410.dagger.train train --steps 5000 --batch-size 128 --seed 0 --s1-share 0.2 --device auto --shard-seeds 2025-2039 --shards-root .tmp_v410_wp05_round2/shards --labels-dir .tmp_v410_wp05_train_beta05_5k/labels --workdir .tmp_v410_wp05_tiebreak --target-mode tie-nonidle --out .tmp_v410_wp05_tiebreak/train_run.json
xvfb-run -a -s '-screen 0 1024x768x24' python tools/rl/v410_student_eval.py --engine <rl_v3> --data-dir /root/v400-data/game --checkpoint .tmp_v410_wp05_tiebreak/b0_s0_dagger_step5000.pt --seeds 1000-1019 --stage 0 --difficulty normal --max-frames 19887 --stop-on-death --out .tmp_v410_wp05_tiebreak/eval_dev20.json
```

自检项（任一不过则不写证据文件）：见 `verification.checks`。

## 7. not_claimed

- NOT G410-2: no confirm seed was run, no gate is evaluated, no pass rate or development score is defined or implied
- the re-targeted labels are exploratory and engine-unverified: the teacher verified only the chosen candidate of each decision, so a tied direction is not a verified-safe label
- the rotation is a controlled artefact test of the tie-break rule, not a claim about the teacher's preference and not a proposal to relabel the corpus
- no new data, no new DAgger round, no shard regenerated, no state/journal/budget/asset touched
- one training seed (0), one checkpoint, one 5,000-step budget: no variance estimate
- the 20 dev episodes are descriptive: n=20, no interval, no significance test
