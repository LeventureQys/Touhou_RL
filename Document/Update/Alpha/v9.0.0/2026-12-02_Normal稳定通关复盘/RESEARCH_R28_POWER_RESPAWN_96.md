# NORM-R28 · 6B 重生保护期的 P 恢复

2026-12-03，研究端核对 36400–36463 与 40200–40231 两批既有 Phi 自然开局，共 96 局。逐条核对轨迹 SHA、冻结策略与原生标志。统计 323 次 6B 死亡，剔除死亡时剩余生命为零的 38 次终局事件。其余 285 次都能观测到实际恢复移动，单独统计保护期内的 P 增量。未启动模拟器。 [训练根与资产身份](RESEARCH_R28_BOSS_WAVE_REPLICATION.md)

## 火力何时回得来

以第一次观察到重生后可移动的 INVULNERABLE 状态为起点。两帧决策边界上，首次退出该状态的时间是 238–240 帧。各固定时长只计在下一次死亡或终局前可完整观察的窗口；本样本的 285 条均覆盖到起点后 1,200 帧。

| 6B 样本 | 有保护期的死亡 | 首次退出保护期前增加 P | 增加至少 8 P | 起点后 600 帧内增加至少 8 P | 下一次死亡或终局前曾满 P |
|---|---:|---:|---:|---:|---:|
| 364 组 | 193 | 139 | 30 | 34 | 23 |
| 402 组 | 92 | 71 | 21 | 25 | 6 |
| 合计 | 285 | 210 | 51 | 59 | 29 |

可恢复的 285 次死亡均在死亡登记的两帧内扣 16 P。有 3 次在首次可移动观察前就出现了 P 增量，已经计入初始状态，未重复记作保护期收益。表只比较累计 P，逐个道具仍需在原生采样时核对。

## 原生掉落与训练指标

封存 `Player.cpp` 第 1336–1352 行。有剩余生命时，死亡扣 16 P，并产生一个大 P、四个小 P，合计 12 P。只拾取这批掉落时，原来满 P 的玩家最多回到 124。满 P 目标还需要拾取其它实际来源。

封存 `ItemManager.cpp` 第 105–110、211–224 行。死亡掉落在 60 帧内向随机横坐标 48–336、纵坐标 -64–128 的目标位置散开，移动过程进入拾取判定。约 60 帧到达目标后进入默认状态。保护期内有机会改变进场路线，先用同期道具实测确认何时能截取、是否具备聚焦越线回收条件、当前是否需要留出返回路线。 [封存引擎身份与道具机制](RESEARCH_R28_POWER_40226.md)

同起点比较 Phi、直接拾取与聚焦越线，记录出生后首次可移动帧的道具位置和状态。保护期结束时记录增量、拾取的原生槽位、可撤离方向和库存。自然结局处记录阶段资源、Bomb、死亡和是否完整通关。首轮可用 40211 帧 113286、40215 帧 105982 作 112 P 且保护期零增量的原败局起点，40202 帧 105750 作原胜对照。40200 帧 110180 和 40207 帧 106364 同样从 112 P 出发，基准在保护期内已增 10 P，可检验换路线会不会损失原有拾取。各起点重新核对真实道具和 Boss 阶段，不把不同种子的原路径差异解释为拾取路线的因果效应。 [更新后的训练工单](WORK_ORDER_NORM_R28.md)

## 复算命令

从研究端仓库根目录运行。命令末尾参数用 `364` 或 `402`。

```powershell
@'
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

cohort = sys.argv[1]
sources = {
    '364': ('.tmp_v1057_diverse_prefix_collection_20261130', 'manifest.json', 'reference_episodes', 'reference', range(36400,36464)),
    '402': ('.tmp_v1920_state3_replication_training_cohort_20261202', 'verification.json', 'rows', 'Phi', range(40200,40232))
}
name, manifest_name, key, subdir, roots = sources[cohort]
root = Path(name)
manifest = read(root / manifest_name)
plan = read(root / 'plan.json')
expected = plan['reference_sha256'] if cohort == '364' else plan['checkpoint_sha256']
registered = plan['training_roots'] if cohort == '364' else plan['seeds']
assert set(registered) == set(roots) == {r['seed'] for r in manifest[key]}
assert len(manifest[key]) == len(roots) and (manifest['usable'] if cohort == '364' else plan['training_only'])
print('source',cohort,sha256((root / manifest_name).read_bytes()).hexdigest())

rollup = Counter()
windows = []
for row in manifest[key]:
    seed = row['seed']
    folder = root / subdir / f'campaign-{seed}'
    episode_file = folder / 'episode.json'
    episode = read(episode_file)
    if cohort == '364':
        assert episode == row
    else:
        assert sha256(episode_file.read_bytes()).hexdigest() == row['record_sha256']
    p = folder / 'trajectory.npz'
    assert sha256(p.read_bytes()).hexdigest() == episode['trajectory_sha256'] == row['trajectory_sha256']
    assert episode['checkpoint_sha256'] == expected and episode['warm_prefix'] is None
    final = episode['final_native_status']
    assert final['retries'] == final['practice'] == 0
    with np.load(p, allow_pickle=False) as q:
        selected = q['stage'] == 7
        x, frames, deaths = (q[k][selected] for k in ('features','frame','native_deaths_delta'))
    assert len(frames) and np.all(np.diff(frames) == 2) and int(frames[-1]) == episode['frames']
    drops = np.flatnonzero(deaths > 0)
    power = np.rint(np.r_[x[:,4]*128,episode['final_state']['player_power']]).astype(int)
    lives = np.rint(x[:,2]*4).astype(int)
    state = x[:,8:12].argmax(axis=1)
    observed = np.r_[frames[0]-2, frames]
    assert len(power) == len(observed)
    rollup['all_terminal_deaths'] += int(np.count_nonzero(lives[drops] == 0))
    for event, cutoff in zip(drops, np.r_[drops[1:], len(frames)]):
        rollup['deaths'] += 1
        if lives[event] <= 0:
            continue
        resume = np.flatnonzero(state[event+1:cutoff] == 3)
        if not len(resume):
            rollup['nonterminal_missing_native_mobile'] += 1
            continue
        begin = int(event + 1 + resume[0])
        protected = state[begin:cutoff] == 3
        end = begin + (int(np.flatnonzero(~protected)[0]) if not protected.all() else len(protected))
        assert end > begin
        regained = power[begin:end+1] - power[begin]
        maximum = int(power[begin:cutoff+1].max() - power[begin])
        protected_duration = int(observed[end] - observed[begin])
        gained = np.flatnonzero(power[begin:cutoff+1] > power[begin])
        lag = int(observed[begin+gained[0]] - observed[begin]) if len(gained) else None
        rollup['with_recovery_opportunity'] += 1
        rollup['expected_death_minus16'] += power[event] - power[event+1] == 16
        rollup['already_gained_before_start'] += power[begin] > power[event+1]
        rollup['any_protected_recovery'] += bool(regained.max() > 0)
        rollup['protected_plus8'] += bool(regained.max() >= 8)
        rollup['full_before_next_death_or_end'] += bool(power[begin:cutoff+1].max() == 128)
        rollup['any_before_next_death_or_end'] += bool(len(gained))
        record = dict(seed=seed, victory=bool(episode['normal_cleared']), frame=int(observed[begin]),
                      base=int(power[begin]), life=int(lives[event]), window=protected_duration,
                      gain=int(regained.max()), lag=lag, eventual=maximum)
        windows.append(record)
        for horizon in (240,600,1200):
            if observed[cutoff] - observed[begin] < horizon:
                continue
            ix = int(np.searchsorted(observed, observed[begin]+horizon, side='right')) - 1
            assert ix <= cutoff
            gain = int(power[begin:ix+1].max() - power[begin])
            rollup[f'eligible_{horizon}'] += 1
            rollup[f'gain_{horizon}'] += gain > 0
            rollup[f'eight_{horizon}'] += gain >= 8
print('rollup',cohort,{k:int(v) for k,v in rollup.items()})
lags = [w['lag'] for w in windows if w['lag'] is not None]
print('first_gain_frames',int(min(lags)),float(np.median(lags)),int(max(lags)))
print('protected_duration',np.quantile([w['window'] for w in windows],[0,.5,1]).tolist())
dry = [w for w in windows if w['gain'] == 0 and w['base'] == 112]
recovered = [w for w in windows if w['gain'] >= 8 and w['base'] == 112]
print('examples dry start112',len(dry),dry[:10])
print('examples protected recovery start112',len(recovered),recovered[:10])

'@ | python - 402
```

