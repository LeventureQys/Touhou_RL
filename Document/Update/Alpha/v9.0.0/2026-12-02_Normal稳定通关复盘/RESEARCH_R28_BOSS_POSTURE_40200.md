# NORM-R28 · 6B 同拍受击与阶段走位

2026-12-03，研究端复算现有 32 条 Phi 训练轨迹。逐局核对 SHA，统计 103 次能对齐受击帧的死亡，其中 11 次为败局末次死亡。阶段用可见单 Boss 的主 ECL 子程序号、最大生命与阶段初始生命识别。该编号用于定位原生脚本上下文。未识别的 6 次死亡不归入任何阶段。 [原轨迹与种子边界](RESEARCH_R28_COHORT_40200.md)

## 重复受击

| 6B 子程序 | 可见该阶段的局数 | 该阶段死亡 | 败局末次死亡 | 重复窗口 |
|---|---:|---:|---:|---|
| 67 | 30 | 22 | 6 | 计时 1171–1172 有 5 次死亡 |
| 71 | 24 | 11 | 3 | 计时 458–462 有 5 次死亡 |
| 55 | 32 | 16 | 1 | 计时 319–320 有 7 次死亡 |
| 50 | 32 | 15 | 0 | 多个时点受击，保留作资源损失对照 |
| 61 | 31 | 14 | 1 | 607–610 有 4 次死亡 |

用对应 Boss 计时从波次前约 64 帧起对齐进场姿势。仅比较全窗可移动且库存为零的轨迹。留在同阶段、可移动、无 Bomb 地到达波次结束后 16–18 个时钟刻度的轨迹记为这一拍存活。“存活”仅指该波次。

- **67**：5 死、7 活。死亡点横坐标分布从约 87 到 344，两侧和中间都有。到波次起始时，相对进场点最大位移的中位数为死亡组约 **18 像素**、存活组约 **62 像素**。适合测试提前横移、改变幅度和最后回收方向，记录实际危险及完整终局。这个窗口的失败样例 40226 在原生帧 120858 进入对照。成功局 40206 在原生帧 118028 进入对照。
- **71**：24 局可见该阶段，其中 19 局在起点不符合可移动且零 Bomb 的条件。其余 5 局全部在计时 458–462 受击致死，进场横坐标约 189–198，随后向下移动。典型配对从 40203 的原生帧 125456、40210 的 121510、成功局 40231 的 124186 恢复，尝试提前离开这条入场路线。
- **55**：7 死、5 活。死亡组七条轨迹直到波次起始都保持原地，横坐标约 189.5–195.0。存活组也有 3 条原地等待的样本。静止或站中央单独都不足以判断失误，比较同相位不同弹束和小幅错位。

历史原生对照 v1942 验证了同一个物理动作的时机依赖。3 个训练根上比较 54 对相同动作，22 对完整结局不同：早胜晚败 7 对，早败晚胜 15 对。两起点的相位、局面与资源可以不同。该报告和绑定原生源报告的 SHA 已复核，v1942 报告 SHA 为 `9052a4b4a661c8f43d04993ffefeb158cf291e7b7b72d2b00124286dca033b8e`。另有 v1067 将 8 帧固定动作按 67/71 上下文蒸馏，在同一训练组从 37/64 降到 33/64；加支持范围的 v1068 为 41/64，四个增益都来自教师采样根。两条旧线支持按窗口和状态限制介入。 [训练历史](../../../../../Document/Update/Alpha/v9.0.0/NORMAL_STABILITY_2026_11_30.md#L305)

同一批轨迹还复算了对准输出。子程序 26 有 54,168 个近对准、聚焦且射击的有效观测，Boss 生命始终未下降。子程序 34 按同种子、相同阶段、P、Bomb 和 240 刻度计时段划分，17 个有近远对照的种子里，16 个近站位的净掉血率更高。两类观察用于区分躲避波次和输出配对样本，阶段是否可掉血仍查原生标志。 [伤害口径](RESEARCH_R28_BOSS_40226.md)

## 训练端的原生对照

在同一原生起点比较原策略、32 帧局部改向、波次前提前换位，持续到该波弹束通过后再恢复同一冻结策略。路线用阶段计时和当下几何驱动，允许根据当前通道中止或重选。保留进入通道前的相对站位、波次中走位和波次后是否可撤离。首轮优先 67 和 71，55 用来检查同姿势遇不同几何时是否仍有效。跨根复验后，再按真实原胜局保护和整局救回训练短路线选择。上线读当前及过去的原生逻辑状态，不读后续录像或原生未来模拟。局部过波和最终是否完整通关分开记。 [NORM-R28](WORK_ORDER_NORM_R28.md)

## 复算命令

```powershell
@'
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

root = Path('.tmp_v1920_state3_replication_training_cohort_20261202')
plan, proof = (read(root / name) for name in ('plan.json', 'verification.json'))
seeds = set(range(40200, 40232))
assert plan['training_only'] and set(plan['seeds']) == seeds
assert seeds.isdisjoint(plan['known_seeds_excluded_from_allocation'])
assert len(proof['rows']) == 32 and {r['seed'] for r in proof['rows']} == seeds
print('manifest', sha256((root / 'verification.json').read_bytes()).hexdigest())
seen = defaultdict(set)
fatal = defaultdict(list)
terminal = Counter()
patterns = {(55, 27000, 2500): (319, 320), (67, 30000, 2500): (1171, 1172),
            (71, 2500, 2500): (458, 462)}
pose = defaultdict(list)
filter_counts = defaultdict(Counter)
for row in proof['rows']:
    seed = row['seed']
    folder = root / 'Phi' / f'campaign-{seed}'
    episode = read(folder / 'episode.json')
    path = folder / 'trajectory.npz'
    assert sha256((folder / 'episode.json').read_bytes()).hexdigest() == row['record_sha256']
    assert sha256(path.read_bytes()).hexdigest() == row['trajectory_sha256'] == episode['trajectory_sha256']
    assert episode['checkpoint_sha256'] == plan['checkpoint_sha256'] and episode['binary_sha256'] == plan['simulator_sha256']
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
    assert matched == len(deaths)
    no_bomb = x[:, 3] == 0
    for key, (left, right) in patterns.items():
        same_phase = visible & np.all(keys == key, axis=1)
        if not same_phase.any():
            continue
        counts = filter_counts[key]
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
        pose[key].append((seed, row['normal_cleared'], event, int(frame[i]-2),
                          np.round(coordinates, 1).tolist(), round(float(spread), 1)))
print('deaths', sum(map(len, fatal.values())), 'last failure', sum(terminal.values()))
for key, rows in sorted(fatal.items(), key=lambda item: -len(item[1])):
    print('phase', key, 'exposed', len(seen[key]), 'deaths', len(rows), 'seeds', len({r[0] for r in rows}),
          'terminal', terminal[key], 'timer', np.round(np.percentile([r[2] for r in rows],[0,50,100]),1).tolist(),
          'same_phase_64f',sum(bool(r[4]) for r in rows))
for key, rows in pose.items():
    print('filtered',key,dict(filter_counts[key]))
    for group in ('death', 'survive'):
        r = [v for v in rows if v[2] == group]
        print('path',key,group,len(r),r)


'@ | python -
```

