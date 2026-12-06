# NORM-R28 · 按波次检索候选的整颗种子留出

2026-12-03，研究端使用 v1061 和 v1072 的既存原生动作表。范围为 6B 阶段 67、71 的 44 个零 Bomb 起点，标签是保持原射击位、固定一个移动与聚焦输入 32 帧、随后 Phi 走到完整原生结局。读取动作表和观测 SHA，原生记录已在上一轮逐条核验。未启动模拟器或改动训练权重。 [原生分支复核](RESEARCH_R28_BOSS_NATIVE_BRANCHES.md)

## 留出评估

每个目标起点排除整颗种子的早晚记录。从同阶段、同早晚组、同射击位的其它种子取至多三个最接近的状态，按动作在这些状态里赢的比例排列，平分按目标的 16 帧几何分数和动作编号。无近邻时使用几何排序。比较世界坐标与相对 Boss 坐标，并比较当前绝对计时和阶段 67 的 140 刻度周期内距离。阶段 67 另排除同一波次的样本。在历史 v1074 的阈值内，全部 44 个起点均没有符合条件的异种子状态。离线排名只检查候选能否召回已经试过的救回动作。

| 阶段与原生起点 | 可救回分母 | 几何排序 首选 / 前五 | 绝对坐标、绝对计时 首选 / 前五 | 相对坐标、波内计时 首选 / 前五 |
|---|---:|---:|---:|---:|
| 67 较早，排除同根及同一波 | 3 | 0 / 1 | 0 / 1 | 0 / 1 |
| 71 较早，排除同根 | 10 | 3 / 7 | 1 / 5 | 1 / 5 |
| 71 较晚，排除同根 | 10 | 4 / 8 | 5 / 8 | 5 / 8 |

67 较晚的 10 个起点在 18 个无 Bomb 动作中均没有完整救回，仍保留作为可选动作全部失败的对照。阶段 71 比较坐标定义，两种方法都使用绝对计时。统计最多三个近邻的所有胜出动作，早、晚各只有 6 个起点能找到至少一个本局也胜出的输入。

## 改进路线采样

67 的周期适合把同类高压窗采齐。复用旧动作表的跨根首选仍为零。训练端对选中的现行训练根应实际执行同窗的多段路线，记录动作有效条件及后续波次资源。在 71 保留早晚两组独立标签，保留晚期候选的原生正反样本。相对站位、计时和几何用于描述当前上下文，已有几何排名仍是对照。任何部署候选都需经过同起点配对、原胜局回退评估和冻结的整局开发门。 [跨训练组波次复现](RESEARCH_R28_BOSS_WAVE_REPLICATION.md) · [更新后的训练工单](WORK_ORDER_NORM_R28.md)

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

sources = {
    'early': ('.tmp_v1072_earlier_branch_teacher_20261130',
              '368973b86fe37111d54638b48cb1ed9647543f23f52401ebaf46b826fe7be9d9'),
    'late': ('.tmp_v1061_extended_branch_teacher_20261130',
             '3d2a6599f5adc1041e52dc94358b5f754eeac2b5a2c5cf431f3a97f80e25a16f')
}
rows = []
for timing, (name, label_sha) in sources.items():
    folder = Path(name)
    results = folder / 'results.json'
    assert sha256(results.read_bytes()).hexdigest() == label_sha
    plan = read(folder / 'plan.json')
    assert plan['choices'] == 36 and plan['forced_decisions'] == 16 and plan['decision_frames'] == 2
    states = read(folder / 'states.json')['states']
    labels = read(results)['labels']
    assert len(states) == len(labels) == 27
    for state, label in zip(states, labels):
        seed = state['seed']
        assert seed in range(36400, 36464) and seed == label['seed']
        vector = Path(state['folder']) / 'expected_observation.npy'
        assert sha256(vector.read_bytes()).hexdigest() == state['observation_sha256']
        x = np.load(vector, allow_pickle=False)
        z = x[394:490].reshape(4, 24)
        slots = (z[:, 0] > .5) & (z[:, 1] > .5)
        z = z[slots]
        if len(z) != 1 or state['state']['bombs_remaining'] != 0:
            continue
        phase = round(float(z[0, 8]) * 512)
        if phase not in (67, 71):
            continue
        assert state['recipe']['margin'] == 4 and state['recipe']['horizon'] == 16
        model = x[339:393].reshape(18, 3)
        win = np.asarray(label['scores'][::2], dtype=bool)
        slot = int(np.flatnonzero(slots)[0])
        rel = x[140:160].reshape(4, 5)[slot, :2] * [384, 448]
        rows.append(dict(root=seed, timing=timing, phase=phase, shot=state['shoot'],
                         clock=round(float(z[0, 5]) * 3600), xy=x[:2] * [384,448],
                         rel=rel, margin=model[:, 0], win=win))
def error(row, other, spatial, cyclic):
    a, b = row['clock'], other['clock']
    gap = abs(a - b)
    if cyclic and row['phase'] == 67:
        mod = gap % 140
        gap = min(mod, 140 - mod)
    xy = np.max(np.abs(row[spatial] - other[spatial])) / 8
    margin = np.max(np.abs(row['margin'] - other['margin'])) * 16 / 6
    return max(xy, margin, gap / 8)

schemes = {'absolute': ('xy', False), 'relative': ('rel', False),
           'absolute_wave': ('xy', True), 'relative_wave': ('rel', True)}
scores = defaultdict(Counter)
for row in rows:
    population = [r for r in rows if r['root'] != row['root'] and r['phase'] == row['phase']
                  and r['timing'] == row['timing'] and r['shot'] == row['shot']]
    for strict in (False, True):
        if strict and row['phase'] != 67:
            continue
        pool = [r for r in population if not strict or r['clock']//140 != row['clock']//140]
        key = (row['phase'], row['timing'], 'different_wave' if strict else 'other_seeds')
        if row['win'].any():
            scores[key]['known_rescuable'] += 1
        scores[key]['origins'] += 1
        scores[key]['origins_with_other_labeled_states'] += int(bool(pool))
        for name, (spatial, cyclic) in schemes.items():
            neighbors = sorted(pool, key=lambda r: (error(row, r, spatial, cyclic), r['root']))
            if neighbors and error(row, neighbors[0], spatial, cyclic) <= .25:
                scores[key][name + '_within_historical_radius'] += 1
            labels = (np.asarray([r['win'] for r in neighbors[:3]]).mean(axis=0)
                      if neighbors else np.zeros(18))
            order = np.lexsort((np.arange(18), -row['margin'], -labels))
            for n in (1,3,5):
                scores[key][f'{name}@{n}'] += int(row['win'][order[:n]].any())
            if row['win'].any() and (row['win'] & (labels > 0)).any():
                scores[key][name + '_known_by_neighbors'] += 1
        # Control that never uses a retrieved success label.
        order = np.lexsort((np.arange(18), -row['margin']))
        for n in (1,3,5):
            scores[key][f'geometry@{n}'] += int(row['win'][order[:n]].any())
for key, stat in sorted(scores.items()):
    print(key, dict(stat))

'@ | python -
```

