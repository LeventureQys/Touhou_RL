# NORM-R28 · 6B 波次在另一批训练根复现

2026-12-03，研究端对照 32 局 40200–40231 与另一批 64 局 36400–36463 的冻结 Phi 自然开局。两批根互异，均为既有训练分配。逐局核对 96 个轨迹 SHA、策略来源、原生终局和练习、续关标志。64 局中 37 局通关，6B 的 220 次死亡均可对齐进入 DYING 的受击决策。统计仅用于训练试验设计。 [32 局的原始观察](RESEARCH_R28_BOSS_POSTURE_40200.md) · [64 局历史采集](../../../../../Document/Update/Alpha/v9.0.0/NORMAL_STABILITY_2026_11_30.md#L285)

## 阶段 67 的重复波次

在 402 组提出相位假设，再用 364 组复算。对同一主子程序、初始生命 2,500、最大生命 30,000，设当前 Boss 计时除 140 的余数在 48–54 为波次时窗。

| 已存训练组 | 阶段 67 的致死受击落入时窗 | 该时窗占可移动、零 Bomb 决策 | 阶段 67、71 的败局末次死亡 |
|---|---:|---:|---:|
| 402 组 32 局 | 17/22 | 471/9,356（5.0%） | 9/11 |
| 364 组 64 局 | 37/44 | 868/16,609（5.2%） | 22/27 |

不同波次的死亡与局部存活都可观测。下表要求从波次前约 64 个 Boss 计时刻度到结局窗口保持同阶段且可移动、零 Bomb。“活”指在该波次后继续可移动至少约 16 个刻度。缺少起点、阶段切换、作用范围中断和缺少延续的样本未纳入。

| 阶段与 Boss 计时 | 402 组 死 / 活 | 364 组 死 / 活 |
|---|---:|---:|
| 67 · 328–334 | 2 / 12 | 12 / 16 |
| 67 · 608–614 | 4 / 13 | 3 / 29 |
| 67 · 748–754 | 2 / 11 | 8 / 21 |
| 67 · 1171–1172 | 5 / 7 | 0 / 14 |
| 71 · 458–462 | 5 / 0 | 8 / 0 |
| 55 · 319–320 | 7 / 5 | 10 / 18 |

67 的计时 608–614 对照中，较早起点到波次的最大移位中位数，两批死亡组约 24、26 像素，存活组约 47、48 像素。328–334 的死活两组在两批中的移动中位数都为 0，适合测提前站位和当时弹束。748–754 的位移差在两批大小不一致。计时可以定位试验窗口，固定移动幅度仍缺少跨波次支持。

## 阶段 71 与 55 的复现

- 71 的 364 组有 49 局看到该阶段，39 局缺少符合条件的零 Bomb 可移动起点，2 局在窗口内失去持续作用条件。8 条纳入轨迹全部在同一拍死亡，从约 x=187–200 的位置进入，随后向下走。402 组另外 5 条满足同样条件并死亡。两批合计 13 条的结果只适用于该筛选口径，可以作为提前侧移与退路保持的原生配对样本。
- 55 的 364 组也在同一拍出现死亡和存活。两组最大位移中位数都为 0，继续用来检验控制器能否利用当前弹束分辨同样原地等待的局面。

R28 的 67 样本从 1171–1172 扩到三处早波次，并保留该晚波次作为跨波次对照。先在已有授权的 402 组复现分支，同阶段逐波记录路线和资源，采样时用 Boss 计时定位。线路学习仍按种子分折，增加跨波次保留。阶段 71 继续验证同一起点改走侧向能否过波，再比较完整胜负。 [更新后的训练工单](WORK_ORDER_NORM_R28.md)

## 正式开发的干预覆盖

2026-12-04，研究端对已审计的固定 32 根作只读复盘。两行是同一批根上各自的自然开局。第 5 关接力版在 6B 延续同一 Phi 控制，但入场资源和此前轨迹可不同。末次受击须能在两帧轨迹中关联到最后一次死亡增量。以下为汇总诊断，样本和标签不进入训练。 [Phi 审计](../../../../../.tmp_v1011_masked_full_audit_20261130/verification.json) · [接力版审计](../../../../../.tmp_v1820_state3_followup_formal_development_20261202/verification.json)

| 冻结策略 | 完整通关 | 败局末次受击阶段 61 / 67 / 71 | 败局进入 67 的计划波前窗 | 败局进入 71 的发射前窗 |
|---|---:|---:|---:|---:|
| Phi | 26/32 | 3 / 3 / 0 | 3 | 0 |
| 第 5 关接力版 | 26/32 | 3 / 1 / 2 | 3 | 2 |

两版的 12 次败局末次受击都成功对齐，受击时全为零 Bomb。接力版两个到达 71 发射前窗的败局已经包含在 67 窗内的三个败局中，发射前窗口当时两局均还有 Bomb。若只允许在 67 或 71 的这些窗口改变输入，两版在该历史开发面板上至多触及各自 3 个败局。假定全部救回且原胜零回退，上限是 29/32。此上限按已发生的首个可干预状态计算。正式开发资格线仍为 30/32。阶段 61 或更早的资源保留需要同时覆盖。

## 阶段 61 的训练样本

在两批既有训练轨迹中，阶段 61 共对齐 42 次致死受击，其中有 4 次是败局的最后一次受击。两批都在 Boss 计时 606–610 和 912–925 一带有致死受击，来源仍需按原生弹束核对。之前两组原生动作表在三个 364 组败局各从受击前 64 帧和 8 帧遍历了 18 种无 Bomb 单段方向与聚焦组合，共 108 条分支，完整通关 0 条。下一次原生配对可增加多段撤离和更早发起的臂，同时比较同阶段后续受击和整局终局。 [两档单段原生分支](RESEARCH_R28_BOSS_NATIVE_BRANCHES.md)

训练专用 402 组中，40209 在阶段 61 的 Boss 计时 610 受击，且最终失败。原索引已登记提前 32 帧的起点。下表增加提前 64 帧的起点，并给出同一 Boss 计时 546、同为零 Bomb 的两条原胜轨迹。两条原胜局在该点还有两格生命库存，40209 为零。它们用于保护原胜路线和校验前缀，比较路线效果仍用同一起点的配对。表中哈希均按原索引约定编码。 [原 27 项起点索引](R28_NATIVE_ORIGINS_40200.json)

| 训练根 | 帧 / 决策索引 | 原局 | 前缀按键 u16le SHA-256 | 观测 f32le SHA-256 |
|---:|---|---|---|---|
| 40209 | 118804 / 59402 | 败 | `74212346612509e9ff0ea3da8163fca7019c3bf1b01ccc7c700e9b46776a01b1` | `35611a25201f82f545ef48d32bb69e7f24b739769791da6e0deca2aec318a2cb` |
| 40218 | 118492 / 59246 | 胜 | `9c98075661087edba770901957aa411f0fe9549de50c8d295e85f41a2a37d515` | `5ded6b2275c01271d2d10fc4e4e6d877b096f6aec3edee4436bd34430bab69df` |
| 40204 | 121916 / 60958 | 胜 | `5087783a0f3956d3fad16f331592a8099ae7c2aa08195af28eb0d824823b85c1` | `ec1585ba43bf535aa9a390756a2bbd8bc64db1cda5730360465fdbbd1575226f` |

40209 提前 64 帧有 8 个移动候选在 16、32 帧几何评分上同时为正，提前 32 帧只剩 2 个。该变化用于选择实测窗口，实际通道以模拟器执行为准。先比较原策略，以及等长控制下的单段改向和分段撤离，之后全体交还相同冻结策略。训练选样来自既有训练根，保持原开发和最终分配隔离。

## 进入 6B 前保资源的历史证据

2026-12-04，研究端复核 v1234 汇总的 42 个既有训练败局。按原 Phi 最后受击时的主 Boss 阶段统计，阶段 61 有 7 局，阶段 67 有 19 局，阶段 71 有 15 局，阶段 34 有 1 局。38 条成功教师路径只在 4B 和第 5 关纠错，另外 4 条在 6B 也使用了教师。逐项核对原始轨迹 SHA 和教师完整输入的三构建重放。 [42 条历史教师路径](../../../../../.tmp_v1234_teacher_failure_coverage_20261130/verification.json)

7 个原本在 61 失败的训练根全部有只改 4B、5 的原生成功轨迹。这 7 条教师轨迹进入 6B 后的 **112,912 次实际动作**均逐项重算为同一冻结 Phi 在各自当前观测上的选择。下表的生命为库存格数，左侧为原 Phi，右侧为前段教师路径。

| 训练根 | 进入 6B 的生命 / Bomb | 首次进阶段 61 的生命 / Bomb | 教师路径在 61 的死亡 |
|---:|---|---|---:|
| 36505 | 3/0 → 3/1 | 0/1 → 2/0 | 1 |
| 36512 | 2/1 → 5/0 | 0/0 → 3/0 | 1 |
| 36540 | 2/0 → 3/0 | 0/0 → 1/2 | 0 |
| 36564 | 2/2 → 3/3 | 0/1 → 2/0 | 1 |
| 36602 | 2/0 → 3/1 | 0/1 → 1/2 | 0 |
| 36612 | 2/3 → 4/0 | 0/0 → 2/1 | 0 |
| 36623 | 2/0 → 5/2 | 0/0 → 4/0 | 1 |

7 条成功路径到阶段 61 均多留了生命库存。其中 4 条在该阶段仍死亡一次。前段纠错还可能改变 P、分数及之后见到的状态，因此这些对照证明这条路线能实际救回训练败局，未分离资源的单项因果。38 条成功的前段教师路径中，31 条进 6B 多一到三命，7 条生命库存与基准相同。

R28 保留前段保资源和 6B 局部走位两条试验。前段臂只在 4B/5 有目标输入，在 6B 用同一冻结 Phi；局部臂对原 6B 路径施加对应 Boss 阶段纠错。两臂分别报告入场资源、被救回和被破坏的完整局。只用训练专用根确定模型，开发和最终种子继续隔离。

## 历史正式开发中的救回覆盖

2026-12-04，研究端补核六版学生在同一固定 32 根的原生结局。各版身份和逐局记录 SHA 均与存档一致，全部自然开局、零续关并走到 6B。4B 和第 5 关版本在 6B 沿用原 Phi。表中救回和回退均相对同一 Phi 基准 26/32。

| 历史候选 | 介入范围 | 完整通关 | 救回原败局 | 丢掉原胜局 |
|---|---|---:|---:|---:|
| v1517 | 4B | 26 | 4 | 4 |
| v1525 | 4B | 23 | 3 | 6 |
| v1729 | 第 5 关 | 24 | 2 | 4 |
| v1820 | 第 5 关 | 26 | 2 | 2 |
| v1849 | 第 5 关 | 20 | 2 | 8 |
| v1702 | 6B | 22 | 0 | 4 |

六个原败局中有五个曾被至少一版前段候选救回，其中包括三个原本在阶段 61 失败的种子。另一个原败局在这六次对照中均未救回，原轨迹最后在阶段 67 耗尽生命。以 4B 候选为例，最高实测救回 4 局的 v1517 同时回退 4 局。重复看到的救回覆盖不能相加为任一冻结策略的通关成绩。

前段路线已有正式开发的完整救回证据，问题还包括保住原胜局。训练侧对前段臂记录各自原胜、原败上的实际输入分歧及整局净胜，再与 R28 的 6B 局部臂做成对组合对照。已曝光开发结果只用于诊断覆盖，不能据此为具体种子选择策略或建立训练标签。 [v1517 审计](../../../../../.tmp_v1517_selected_west8_development_20261202/verification.json) · [v1525 审计](../../../../../.tmp_v1525_actual_trigger_development_20261202/verification.json) · [v1820 审计](../../../../../.tmp_v1820_state3_followup_formal_development_20261202/verification.json) · [v1702 审计](../../../../../.tmp_v1702_late_teacher_formal_development_20261202/verification.json)

## 复算命令

从研究端项目根目录运行。以下命令用 `364` 复算旧 64 局，将最后的参数换成 `402` 即可复算另一组。

```powershell
@'
from collections import Counter, defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
import numpy as np

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

cli = argparse.ArgumentParser()
cli.add_argument('cohort', choices=['364', '402'])
which = cli.parse_args().cohort
if which == '364':
    root = Path('.tmp_v1057_diverse_prefix_collection_20261130')
    plan, proof = (read(root / name) for name in ('plan.json', 'manifest.json'))
    assert set(plan['training_roots']) == set(range(36400, 36464)) == set(proof['training_roots'])
    assert proof['usable'] and not proof['unavailable']
    input_rows, input_model, subdir = proof['reference_episodes'], plan['reference_sha256'], 'reference'
    identity = root / 'manifest.json'
else:
    root = Path('.tmp_v1920_state3_replication_training_cohort_20261202')
    plan, proof = (read(root / name) for name in ('plan.json', 'verification.json'))
    seeds = set(range(40200, 40232))
    assert plan['training_only'] and set(plan['seeds']) == seeds
    assert seeds.isdisjoint(plan['known_seeds_excluded_from_allocation'])
    input_rows, input_model, subdir = proof['rows'], plan['checkpoint_sha256'], 'Phi'
    identity = root / 'verification.json'
assert len(input_rows) == (64 if which == '364' else 32) and len({r['seed'] for r in input_rows}) == len(input_rows)
print('manifest', sha256(identity.read_bytes()).hexdigest())
seen = defaultdict(set)
unaligned = []
period_scope = 0
period_rows = 0
fatal = defaultdict(list)
terminal = Counter()
patterns = [
    ((55, 27000, 2500), (319, 320)),
    *[((67, 30000, 2500), (n-3, n+3)) for n in (331, 611, 751)],
    ((67, 30000, 2500), (1171, 1172)), ((71, 2500, 2500), (458, 462))
]
pose = defaultdict(list)
filter_counts = defaultdict(Counter)
for row in input_rows:
    seed = row['seed']
    folder = root / subdir / f'campaign-{seed}'
    episode = read(folder / 'episode.json')
    path = folder / 'trajectory.npz'
    if which == '364':
        assert episode == row
    else:
        assert sha256((folder / 'episode.json').read_bytes()).hexdigest() == row['record_sha256']
    assert episode['mode'] == 'student' and episode['warm_prefix'] is None
    assert episode['visited_stages'] == [0, 1, 2, 4, 5, 7] and episode['start_stage'] == 0
    final = episode['final_native_status']
    assert final['practice'] == final['retries'] == 0
    assert bool(final['cleared'] == 1 and final['supervisor'] == 9) == row['normal_cleared']
    assert sha256(path.read_bytes()).hexdigest() == row['trajectory_sha256']
    assert episode['checkpoint_sha256'] == input_model
    with np.load(path, allow_pickle=False) as q:
        stage = q['stage'] == 7
        x, frame, death = (q[k][stage] for k in ('features', 'frame', 'native_deaths_delta'))
    assert np.all(np.diff(frame) == 2)
    z = x[:, 394:490].reshape(-1, 4, 24)
    boss = (z[:, :, 0] > .5) & (z[:, :, 1] > .5)
    phase = z[np.arange(len(x)), boss.argmax(axis=1)]
    maximum = np.rint(phase[:, 3].astype('float64') * 60000).astype(int)
    initial = np.rint(phase[:, 4].astype('float64') * maximum).astype(int)
    sub = np.rint(phase[:, 8].astype('float64') * 512).astype(int)
    timer = np.rint(phase[:, 5].astype('float64') * 3600).astype(int)
    visible = (boss.sum(axis=1) == 1) & (maximum > 0) & (phase[:, 3] < 8)
    keys = np.c_[sub, maximum, initial]
    for key in np.unique(keys[visible], axis=0):
        seen[tuple(map(int, key))].add(seed)
    mobile = (x[:, 8] > .5) | (x[:, 11] > .5)
    hits = np.flatnonzero(mobile & np.r_[x[1:, 10] > .5, False])
    deaths = np.flatnonzero(death > 0)
    periodic = visible & (sub == 67) & (maximum == 30000) & (initial == 2500)
    eligible = periodic & mobile & (x[:, 3] == 0)
    period_scope += int(eligible.sum())
    period_rows += int((eligible & (np.abs(timer % 140 - 51) <= 3)).sum())
    matched = 0
    for j, hit in enumerate(hits):
        next_hit = hits[j + 1] if j + 1 < len(hits) else len(x)
        k = np.searchsorted(deaths, hit)
        if k >= len(deaths) or deaths[k] >= min(next_hit, hit + 17):
            continue
        matched += 1
        key = tuple(map(int, keys[hit])) if visible[hit] else None
        dying_last = bool(not row['normal_cleared'] and k == len(deaths)-1)
        terminal[key] += dying_last
        h = hit - 32
        continuous = (h >= 0 and visible[h:hit+1].all()
            and (keys[h:hit+1] == keys[hit]).all() and (np.diff(timer[h:hit+1]) >= 0).all())
        position = tuple(np.round(x[hit, :2] * [384, 448], 1))
        early = tuple(np.round(x[h, :2] * [384, 448], 1)) if continuous else ()
        fatal[key].append((seed, int(frame[hit]), int(timer[hit]), position, early, dying_last))
    if matched != len(deaths):
        unaligned.append((seed, len(deaths), matched))
    no_bomb = x[:, 3] == 0
    for key, (left, right) in patterns:
        same_phase = visible & np.all(keys == key, axis=1)
        if not same_phase.any():
            continue
        label = (key[0], left, right)
        counts = filter_counts[label]
        counts['observed_phase'] += 1
        begin = np.flatnonzero(same_phase & mobile & no_bomb & (np.abs(timer - (left - 64)) <= 2))
        if not len(begin):
            counts['missing_mobile_zero_bomb_start'] += 1
            continue
        i = int(begin[0])
        edge = np.flatnonzero(same_phase & (timer >= left) & (timer <= right))
        edge = edge[edge >= i]
        if not len(edge):
            counts['target_timer_not_observed'] += 1
            continue
        fatal_in_band = [record for record in fatal[key] if record[0] == seed and left <= record[2] <= right]
        end = np.flatnonzero(same_phase & (timer >= right + 16) & (timer <= right + 18))
        end = end[end >= i]
        if fatal_in_band:
            j = int(np.flatnonzero(frame == fatal_in_band[0][1])[0])
            event = 'death'
        elif len(end):
            j = int(end[0])
            event = 'survive'
        else:
            counts['no_observable_followup'] += 1
            continue
        if not (same_phase[i:j+1] & no_bomb[i:j+1] & mobile[i:j+1]).all():
            counts['scope_interrupted'] += 1
            continue
        mid = int(edge[0])
        if mid > j:
            continue
        coordinates = x[[i, mid], :2] * [384, 448]
        path_xy = x[i:mid+1, :2] * [384, 448]
        spread = np.max(np.linalg.norm(path_xy - path_xy[0], axis=1))
        counts[event] += 1
        pose[label].append((seed, row['normal_cleared'], event, int(frame[i]-2),
                          np.round(coordinates, 1).tolist(), round(float(spread), 1)))
print('unaligned',unaligned)
print('natural clears',sum(r['normal_cleared'] for r in input_rows))
phase67 = fatal[(67, 30000, 2500)]
print('cyclic67',sum(abs(r[2] % 140 - 51) <= 3 for r in phase67),len(phase67),'control_candidate_period',period_rows,period_scope)
print('cyclic67 clock groups',Counter(r[2]//140 for r in phase67 if abs(r[2]%140-51)<=3))
print('deaths', sum(map(len, fatal.values())), 'last failure', sum(terminal.values()))
for key, rows in sorted(fatal.items(), key=lambda item: -len(item[1])):
    print('phase', key, 'exposed', len(seen[key]), 'deaths', len(rows), 'seeds', len({r[0] for r in rows}),
          'terminal', terminal[key], 'timer', np.round(np.percentile([r[2] for r in rows],[0,50,100]),1).tolist(),
          'same_phase_64f',sum(bool(r[4]) for r in rows))
for label, counts in sorted(filter_counts.items()):
    rows = pose[label]
    print('wave',label,dict(counts))
    for group in ('death','survive'):
        r = [v for v in rows if v[2] == group]
        if len(r):
            print(group,'max_move_median',np.median([v[5] for v in r]),'first_states',r[:3])

'@ | python - 364
```

### 正式开发覆盖复算

从研究端项目根目录运行。命令只输出已曝光开发面的聚合诊断。

```powershell
@'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

roots = set(read(Path('configs/normal/stability_expanded_protocol.json'))['development_roots'])
runs = {
    'Phi': Path('.tmp_v1011_masked_full_audit_20261130/verification.json'),
    'stage5_followup': Path('.tmp_v1820_state3_followup_formal_development_20261202/verification.json'),
}
eligibility_by_run = {}
for run, path in runs.items():
    audit = read(path)
    rows = audit['episodes'] if run == 'Phi' else audit['rows']
    assert len(rows) == len(roots) == 32 and {r['seed'] for r in rows} == roots
    if run != 'Phi':
        assert audit['actual_native_full_replays'] == 32
    windows = {outcome: Counter() for outcome in ('failed','cleared')}
    failure_phases, fallbacks = Counter(), Counter()
    eligibility = {}
    for row in rows:
        epfile = Path(row['source'])/'episode.json'
        npz = epfile.with_name('trajectory.npz')
        assert sha(epfile) == row.get('record_sha256',row.get('episode_sha256'))
        ep = read(epfile)
        assert ep['warm_prefix'] is None and ep['start_stage'] == 0
        assert ep['checkpoint_sha256'] == audit['checkpoint_sha256']
        assert ep['trajectory_sha256'] == sha(npz) and ep['trajectory_sha256'] == row.get('trajectory_sha256', ep['trajectory_sha256'])
        final = ep['final_native_status']
        assert final['practice'] == final['retries'] == 0
        assert ep['visited_stages'] == [0,1,2,4,5,7]
        cleared = final['cleared'] == 1 and final['supervisor'] == 9
        assert cleared == ep['normal_cleared'] == row['normal_cleared']
        with np.load(npz,allow_pickle=False) as data:
            use = data['stage'] == 7
            x, frames, deaths = (data[k][use] for k in ('features','frame','native_deaths_delta'))
        assert np.all(np.diff(frames)==2)
        p = x[:,394:490].reshape(-1,4,24)
        boss = (p[:,:,0]>.5)&(p[:,:,1]>.5)
        slot = p[np.arange(len(x)),boss.argmax(1)]
        main = np.rint(slot[:,8]*512).astype(int)
        main[boss.sum(1)!=1] = -1
        timer = np.rint(slot[:,5]*3600).astype(int)
        age = np.rint(p[:,:,6]*3600).astype(int)
        sub = np.rint(p[:,:,8]*512).astype(int)
        mobile = (x[:,8]>.5) | (x[:,11]>.5)
        zero_stock = x[:,3]==0
        seventyone = (main==71)
        enter67 = main==67
        approaching67 = enter67 & (np.min(np.abs(timer[:,None]-np.array([328,608,748])[None,:]+64),axis=1)<=2)
        approaching71 = seventyone & ((p[:,:,0]>.5)&(sub==72)&(age>=64)&(age<=72)).any(axis=1)
        top = windows['cleared' if cleared else 'failed']
        top['total'] += 1
        available = {}
        for name, condition in [('any_67',enter67),('any_71',seventyone),('pre_67_wave',approaching67),('pre_71_emit',approaching71),('either_prewindow',approaching67|approaching71)]:
            available[name] = bool((condition&mobile).any())
            available[name+'_no_Bomb'] = bool((condition&mobile&zero_stock).any())
        top.update(k for k,v in available.items() if v)
        eligibility[row['seed']] = (cleared,available)
        if not cleared:
            lost = np.flatnonzero(deaths>0)
            assert len(lost)
            last_death = lost[-1]
            hits = np.flatnonzero(mobile & np.r_[x[1:,10]>.5,False])
            proximate = hits[(last_death-hits>=0)&(last_death-hits<17)]
            if len(proximate):
                hit = proximate[-1]
                failure_phases[int(main[hit])] += 1
                fallbacks['terminal_hit_with_zero_bomb'] += int(zero_stock[hit])
                fallbacks['matched_terminal_hit'] += 1
            else:
                fallbacks['unmatched'] += 1
    eligibility_by_run[run] = eligibility
    print(run,'audit',sha(path),flush=True)
    print('windows', {k:dict(v) for k,v in windows.items()},flush=True)
    print('failure_phases',dict(sorted(failure_phases.items())), 'alignment',dict(fallbacks),flush=True)
    for scope in ('pre_71_emit','pre_71_emit_no_Bomb','pre_67_wave','pre_67_wave_no_Bomb','either_prewindow','either_prewindow_no_Bomb'):
        baseline = windows['cleared']['total']
        reachable = windows['failed'][scope]
        print(scope,'optimistic_ceiling',baseline+reachable,'reachable_losses',reachable,'exposed_wins',windows['cleared'][scope],flush=True)
print('cross-policy 6B approach changed on matched roots:', {
    scope:sum(a[1][scope]!=eligibility_by_run['stage5_followup'][seed][1][scope] for seed,a in eligibility_by_run['Phi'].items())
    for scope in ('pre_67_wave_no_Bomb','pre_71_emit_no_Bomb','either_prewindow_no_Bomb')
})
'@ | python -
```

### 前段保资源与阶段 61 复算

```powershell
@'
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return sha256(p.read_bytes()).hexdigest()

native_audit=Path('.tmp_v1234_teacher_failure_coverage_20261130/verification.json')
proof=read(native_audit)
ref=Path('.tmp_v1089_diverse_training_reference_20261130')
assert sha(ref/'manifest.json')==proof['source_reference_manifest_sha256']
m=read(ref/'manifest.json')
baseline={r['seed']:r for r in m['reference_episodes'] if not r['normal_cleared']}
assert len(baseline)==42 and set(baseline)=={r['seed'] for r in proof['sources']}
assert set(baseline)<=set(m['training_roots'])
p=Path('.tmp_v1008_phase_feature_training_20261130/masked/policy.ts')
checkpoint=sha(p)
assert checkpoint=='e11c5a460a4261e0997f602e51a7ec4491529dd74f8eca1761865ce91e9c3d67'
torch.set_num_threads(1)
actor=torch.jit.load(str(p),map_location='cpu').eval()

def trace(folder,ep):
    f=folder/'trajectory.npz'
    assert sha(f)==ep['trajectory_sha256']
    with np.load(f,allow_pickle=False) as q:
        result={k:q[k] for k in ['features','stage','frame','action','native_deaths_delta']}
        if 'teacher_corrected' in q:
            result['corrected']=q['teacher_corrected']
    assert np.all(np.diff(result['frame'])==2) and result['frame'][0]==2
    assert list(dict.fromkeys(result['stage']))==[0,1,2,4,5,7]
    return result

def stage61(a):
    i=np.flatnonzero(a['stage']==7)[0]
    x=a['features'][i:]
    z=x[:,394:490].reshape(-1,4,24)
    live=(z[:,:,0]>.5)&(z[:,:,1]>.5)
    boss=z[np.arange(len(x)),live.argmax(1)]
    sub=np.where(live.sum(1)==1,np.rint(boss[:,8]*512).astype(int),-1)
    return i,x,sub

def stock(r): return tuple(np.rint(r[2:5]*[4,8,128]).astype(int))
counts=Counter()
intakes={}
for row in proof['sources']:
    seed=row['seed']
    base=ref/'reference'/f'campaign-{seed}'
    original=baseline[seed]
    assert original==read(base/'episode.json') and original['warm_prefix'] is None and original['checkpoint_sha256']==checkpoint
    status=original['final_native_status']
    assert status['cleared']==status['practice']==status['retries']==0
    a=trace(base,original)
    ai,ax,ap=stage61(a)
    hits=np.flatnonzero(((ax[:,8]>.5)|(ax[:,11]>.5))&np.r_[ax[1:,10]>.5,False])
    last=int(np.flatnonzero(a['native_deaths_delta'][ai:]>0)[-1])
    final=hits[(last-hits>=0)&(last-hits<17)]
    assert len(final)==1
    sub=int(ap[final[0]])
    counts[f'original_terminal_{sub}']+=1
    counts[f'original_terminal_{sub}_{row["kind"]}']+=1
    folder=Path(row['source'])
    epfile=folder/'episode.json'
    ep=read(epfile)
    assert sha(epfile)==row['record_sha256'] and ep['trajectory_sha256']==row['trajectory_sha256']
    assert ep['checkpoint_sha256']==checkpoint and ep['warm_prefix']['frames']==0
    assert ep['final_native_status']['practice']==ep['final_native_status']['retries']==0 and ep['normal_cleared']
    replayfile=Path(row['verification'])
    replay=read(replayfile)
    assert sha(replayfile)==row['verification_sha256'] and replay['per_frame_mismatches']==0 and replay['all_per_frame_hashes_equal']
    assert replay['native_final_status']['cleared']==1 and replay['native_final_status']['supervisor']==9
    assert replay['frames']==ep['frames'] and replay['native_final_status']==ep['final_native_status']
    b=trace(folder,ep)
    bi,bx,bp=stage61(b)
    if row['kind']=='resource_only4B5':
        changed=b['stage'][b['corrected']>0]
        assert set(changed)<= {4,5} and len(changed)>0
        assert not np.any(b['corrected'][bi:])
        diff=np.subtract(stock(bx[0]),stock(ax[0]))
        counts['resource_only']+=1
        counts['entry_more_life']+=diff[0]>0
        counts['entry_equal_life']+=diff[0]==0
        counts['entry_lower_life']+=diff[0]<0
        counts['entry_no_resource_increased']+=not np.any(diff>0)
        counts['first_stages_no_correction']+=not np.any(b['corrected'][b['stage']<4])
        intakes[seed]=tuple(map(int,diff))
    if sub==61:
        k=int(final[0])
        pre=np.flatnonzero(bp==61)
        assert len(pre)>0
        counts['phase61_target']+=1
        if row['kind']=='resource_only4B5':
            assert intakes[seed][0]>=0
            checked=0
            with torch.inference_mode():
                for lo in range(0,len(bx),256):
                    t=torch.from_numpy(bx[lo:lo+256])
                    logits=actor(t)[0]
                    top=logits.topk(2,dim=-1).values
                    for k2 in torch.nonzero(top[:,0]-top[:,1]<1e-4).flatten().tolist():
                        logits[k2]=actor(t[k2])[0]
                    assert np.array_equal(logits.argmax(-1).numpy(),b['action'][bi+lo:bi+lo+len(t)])
                    checked+=len(t)
            counts['audited_6B_controls_phase61']+=checked
        print('phase61_loss',seed,row['kind'],'6B_entry_base_teacher',stock(ax[0]),stock(bx[0]),
              'at_phase61_entry',stock(ax[np.flatnonzero(ap==61)[0]]),stock(bx[pre[0]]),
              'base_stock_last_hit',stock(ax[k]),'teacher_61_deaths',int(b['native_deaths_delta'][bi:][bp==61].sum()),flush=True)

print('audit',sha(native_audit),'summary',dict(counts),'entry_life_delta',dict(Counter(v[0] for v in intakes.values())),flush=True)
'@ | python -
```

### 历史正式开发救回覆盖复算

```powershell
@'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return sha256(p.read_bytes()).hexdigest()
def verified_episode(file,digest,checkpoint):
    assert sha(file)==digest
    episode=read(file)
    assert episode['checkpoint_sha256']==checkpoint
    native=episode['final_native_status']
    assert episode['warm_prefix'] is None and episode.get('start_stage',episode.get('reset_state',{}).get('stage'))==0 and episode['visited_stages']==[0,1,2,4,5,7]
    assert not native['practice'] and not native['retries']
    assert episode['normal_cleared']==bool(native['cleared']==1 and native['supervisor']==9)
    return episode

def late(folder,ep):
    npz=folder/'trajectory.npz'
    assert sha(npz)==ep['trajectory_sha256']
    with np.load(npz,allow_pickle=False) as q:
        keep=q['stage']==7
        x,deaths=(q[k][keep] for k in ('features','native_deaths_delta'))
    p=x[:,394:490].reshape(-1,4,24)
    active=(p[:,:,0]>.5)&(p[:,:,1]>.5)
    slot=p[np.arange(len(p)),active.argmax(1)]
    sub=np.where(active.sum(1)==1,np.rint(slot[:,8]*512),-1).astype(int)
    hit=np.flatnonzero(((x[:,8]>.5)|(x[:,11]>.5))&np.r_[x[1:,10]>.5,False])
    death=np.flatnonzero(deaths>0)
    end=None
    if not ep['normal_cleared']:
        assert len(death)
        k=death[-1]
        points=hit[(k-hit>=0)&(k-hit<17)]
        assert len(points)==1
        end=int(sub[points[0]])
    stock=lambda a:tuple(map(int,np.rint(a[2:5]*[4,8,128])))
    in61=np.flatnonzero(sub==61)
    return end,stock(x[0]),stock(x[in61[0]]) if len(in61) else None

roots=set(read(Path('configs/normal/stability_expanded_protocol.json'))['development_roots'])
primary=Path('.tmp_v1011_masked_full_audit_20261130/verification.json')
p=read(primary)
base={}
for r in p['episodes']:
    folder=Path(r['source'])
    ep=verified_episode(folder/'episode.json',r['record_sha256'],p['checkpoint_sha256'])
    assert ep['seed']==r['seed'] and ep['normal_cleared']==r['normal_cleared']
    base[r['seed']]=ep['normal_cleared']
assert set(base)==roots and sum(base.values())==26
failed={k for k,v in base.items() if not v}
base_data={r['seed']:late(Path(r['source']),read(Path(r['source'])/'episode.json')) for r in p['episodes'] if r['seed'] in failed}
runs=[
    ('4B','v1517_selected_west8_development'),
    ('4B','v1525_actual_trigger_development'),
    ('5','v1729_stage5_handoff_formal'),
    ('5','v1820_state3_followup_formal_development'),
    ('5','v1849_state3_shared_formal_development'),
    ('6B','v1702_late_teacher_formal_development'),
]
recoveries={name:set() for name,_ in runs}
regressions={name:set() for name,_ in runs}
observed={}
for scope,run in runs:
    folder=Path(f'.tmp_{run}_20261202')
    f=folder/'verification.json'
    audit=read(f)
    rows=audit.get('rows',audit.get('audits'))
    assert rows and len(rows)==32 and {r['seed'] for r in rows}==roots
    rescue,regress=set(),set()
    late_lost=Counter()
    for row in rows:
        seed=row['seed']
        cpath=folder/'campaigns'/f'campaign-{seed}'
        ep=verified_episode(cpath/'episode.json',row.get('episode_sha256',row.get('source_record_sha256')),audit['checkpoint_sha256'])
        win=ep['normal_cleared']
        measured=row.get('candidate_clear',row.get('normal_cleared',row.get('native_clear')))
        assert ep['seed']==seed and row['Phi_clear']==base[seed] and win==measured
        if win and not base[seed]:
            rescue.add(seed)
            _,incoming,boss61=late(cpath,ep)
            observed.setdefault(seed,[]).append((run.split('_')[0],scope,incoming,boss61))
        if not win and base[seed]:
            regress.add(seed)
        if seed in failed and not win:
            end,_,_=late(cpath,ep)
            late_lost[end]+=1
    assert rescue==set(audit.get('rescues',audit.get('rescued_roots')))
    assert regress==set(audit.get('regressions',audit.get('regressed_roots')))
    assert sum(base.values())+len(rescue)-len(regress)==audit['candidate_clears']
    recoveries[scope].update(rescue)
    regressions[scope].update(regress)
    print(run.split('_')[0],scope,'wins',audit['candidate_clears'],'rescues',len(rescue),'regressions',len(regress),'terminal_phases_in_remaining_original_losses',dict(late_lost),'audit',sha(f),flush=True)
for seed,state in sorted(base_data.items()):
    print('original loss',seed,'baseline',state,'actual recovered variants',observed.get(seed,[]),flush=True)
print('covered rescues by scope', {k:len(v) for k,v in recoveries.items()},
      'union',len(set.union(*recoveries.values())),'common unresolved',len(failed-set.union(*recoveries.values())),
      'observed regressions by scope',{k:len(v) for k,v in regressions.items()},flush=True)
'@ | python -
```

