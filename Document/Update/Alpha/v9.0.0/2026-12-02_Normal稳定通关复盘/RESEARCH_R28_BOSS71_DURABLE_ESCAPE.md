# NORM-R28 · 阶段 71 的短期躲避与整局救回

2026-12-03，研究端从阶段 71 同一波次的四个既存败局（36404、36430、36432、36439）读取 v1061、v1072 的全部 144 条无 Bomb 输入分支。两组起点分别在原受击决策前 64 帧、8 帧。每个起点遍历 18 个移动及聚焦组合，保持射击，强制 32 帧后交还同一冻结策略。逐条核对原始前缀的起始特征、分支轨迹 SHA、实际强制动作及原生结局。数据来自既有训练根，未新跑游戏。 [历史分支与训练数据边界](RESEARCH_R28_BOSS_NATIVE_BRANCHES.md)

## 波次后继续存活

短期存活从分支起点一直计到原败局受击前观测帧之后 96 帧，期间死亡计数无增量。达到自然通关也记为完成该窗口。

| 起点 | 原生分支 | 短期存活 | 完整 Normal 通关 | 短期存活后再死亡 |
|---|---:|---:|---:|---:|
| 提前 64 帧 | 72 | 33 | 9 | 24 |
| 提前 8 帧 | 72 | 6 | 2 | 4 |
| 合计 | 144 | 39 | 11 | 28 |

28 个短期存活后仍失败的分支，在原受击点后 **284–3,316 帧**首次登记死亡，中位数为 **1,715 帧**。死亡前一条观察的可见主 Boss 上下文全部仍是 71。对训练路线做归因时要记录恢复原走位后的阶段状态和长程结果。

## 整局救回的输入路径

坐标来自分支实际轨迹。表里最后两列均取原败局受击前的同一个绝对逻辑帧在各自轨迹上的位置。早期或晚期分支按各自相同资源起点与基准比较。

| 种子 | 起点 | 首 32 帧移动 | 原轨迹受击前坐标 | 分支在同帧的坐标 |
|---:|---|---|---|---|
| 36404 | 提前 64 | 普通左移 | (174.1, 420.0) | (39.3, 432.0) |
| 36430 | 提前 8 | 聚焦左下 | (189.9, 417.2) | (177.2, 432.0) |
| 36432 | 提前 64 | 聚焦上移 | (215.2, 423.5) | (187.4, 357.1) |
| 36432 | 提前 64 | 聚焦右移 | (215.2, 423.5) | (264.2, 432.0) |
| 36432 | 提前 8 | 普通左上 | (215.2, 423.5) | (186.9, 412.2) |
| 36439 | 提前 64 | 聚焦上移 | (179.8, 419.8) | (195.3, 356.0) |

同一初始状态可以有多个不同的安全路线。36432 的提前 64 帧分支，聚焦上移、聚焦右移都能完整通关，落点相差很大。用当前通道选择第一段，仍需学过波后如何延续。训练端保留这些成功路线及同起点的短活后失败例，优先增加可保留下一次撤离机会的两至三段控制。按原始波次、同阶段后续生存和完整通关报告。新候选效果需在现有 R28 训练组及原胜对照验证。 [更新后的训练工单](WORK_ORDER_NORM_R28.md)

## 复算命令

```powershell
@'
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def xy(vector):
    return np.round(vector[:2] * [384, 448], 1).tolist()

roots = (36404, 36430, 36432, 36439)
sources = {
    'early': Path('.tmp_v1072_earlier_branch_teacher_20261130'),
    'late': Path('.tmp_v1061_extended_branch_teacher_20261130'),
}
stats = Counter()
late_failures = []
for timing, source in sources.items():
    plan = read(source / 'plan.json')
    cases = read(source / 'states.json')['states']
    labels = read(source / 'results.json')['labels']
    results = {row['seed']: row for row in labels}
    for i, origin in enumerate(plan['states']):
        seed = origin['seed']
        if seed not in roots:
            continue
        assert origin['shoot'] == 1
        state = cases[i]
        assert seed == state['seed'] and state['frames'] == 2 * origin['index']
        assert state['state']['bombs_remaining'] == 0 and state['state']['player_state'] == 0
        obs = Path(state['folder']) / 'expected_observation.npy'
        assert digest(obs) == state['observation_sha256']
        expected = np.load(obs, allow_pickle=False)
        root = Path(origin['source'])
        p = root / 'trajectory.npz'
        baseline = read(root / 'episode.json')
        assert digest(p) == baseline['trajectory_sha256'] == state['trajectory_sha256']
        assert not baseline['normal_cleared']
        hit_i = origin['hit_onset_index']
        with np.load(p, allow_pickle=False) as q:
            f_hit = int(q['frame'][hit_i] - 2)
            assert f_hit - state['frames'] == (64 if timing == 'early' else 8)
            origin_xy, baseline_hit_xy = xy(q['features'][origin['index']]), xy(q['features'][hit_i])
            assert np.array_equal(q['features'][origin['index']], expected)
        counts = Counter()
        for move in range(18):
            choice = 2 * move
            p = source / f'choice-{choice}-group-{i // 8}' / f'campaign-{seed}'
            episode = read(p / 'episode.json')
            assert episode['warm_prefix']['frames'] == state['frames'] and episode['forced_action_steps'] == 16
            assert episode['forced_first_action'] == move * 4 + 2
            win = bool(results[seed]['scores'][choice])
            final = episode['final_native_status']
            assert final['practice'] == final['retries'] == 0
            assert win == episode['normal_cleared'] == bool(final['cleared'] == 1 and final['supervisor'] == 9)
            f = p / 'trajectory.npz'
            assert digest(f) == episode['trajectory_sha256']
            with np.load(f, allow_pickle=False) as q:
                frames, death = q['frame'], q['native_deaths_delta'] > 0
                assert np.array_equal(q['features'][0], expected)
                assert np.all(q['action'][:min(16, len(frames))] == move * 4 + 2)
                has_window = frames[-1] >= f_hit + 96 or win
                short = bool(has_window and not np.any(death & (frames <= f_hit + 96)))
                counts['arms'] += 1
                counts['survive_96'] += short
                counts['clear'] += win
                counts['survive_96_but_failed'] += short and not win
                counts['clear_with_death_in_window'] += win and not short
                if short and not win:
                    later_death = np.flatnonzero(death & (frames > f_hit + 96))
                    if len(later_death):
                        j = max(int(later_death[0]) - 1, 0)
                        phase = q['features'][j, 394:490].reshape(4,24)
                        mask = (phase[:,0] > .5) & (phase[:,1] > .5)
                        sub = round(float(phase[mask][0,8])*512) if mask.sum()==1 else None
                        late_failures.append((timing, seed, move, int(frames[later_death[0]] - f_hit), sub))
                if win:
                    after = np.flatnonzero(frames == state['frames'] + 34)
                    at_hit = np.flatnonzero(frames == f_hit + 2)
                    assert len(after) == len(at_hit) == 1
                    deaths_after_hit = [int(t - f_hit) for t in frames[death]]
                    px, py = xy(q['features'][at_hit.item()])
                    print('winning_path',timing,seed,move,state['frames'],f_hit,origin_xy,
                          baseline_hit_xy,xy(q['features'][after.item()]),[px, py],short,deaths_after_hit)
        stats.update(counts)
        print('case',timing,seed,dict(counts))
print('all',dict(stats))
if late_failures:
    leads = [r[3] for r in late_failures]
    print('survived_then_died',len(late_failures),'min_median_max',min(leads),float(np.median(leads)),max(leads))
    print('late_failure_contexts',dict(Counter(r[4] for r in late_failures)))
'@ | python -
```

