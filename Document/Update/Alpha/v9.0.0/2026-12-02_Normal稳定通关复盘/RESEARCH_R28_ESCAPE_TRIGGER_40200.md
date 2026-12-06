# NORM-R28 · 6B 撤离触发和原胜局误介入风险

2026-12-03，研究端只读复算 40200–40231 的 32 条冻结 Phi 轨迹，21 胜、11 败。逐条核对 episode 与轨迹 SHA。来源、作用范围和末次受击锚点见 [32 局复算](RESEARCH_R28_COHORT_40200.md)。

## 对照口径

- 仅统计 6B 可移动且 Bomb 为零的决策，候选方向要求 16 帧和 32 帧几何评分同时大于零。
- 每次触发后跳过接下来 15 次两帧决策，模拟 32 帧路线占用。轨迹输入原样保留，统计的是原策略路径上的触发次数。
- 触发后 24–40 帧出现受击且随后 32 帧内登记死亡，记为匹配。每次受击只关联下一次受击之前的首个死亡。未匹配包括其他提前量、无受击和后续仍存活。它只衡量告警定位，不能直接判定路线是否有用。
- “出口收缩”指当前双正候选在 1–4 个，过去 16 帧内减少至少 4 个且持续处于作用范围。对照组再分别检查原动作的 16、32 帧评分。

| 触发口径 | 全部触发 | 匹配触发 | 覆盖致死事件 | 覆盖败局末次致死事件 | 原胜局触发 | 原胜局未匹配 |
|---|---:|---:|---:|---:|---:|---:|
| 有双正候选 | 9,507 | 51 | 51/103 | 6/11 | 7,068 | 7,036 |
| 有双正候选，原动作短期正、长期负 | 3,000 | 28 | 28/103 | 2/11 | 2,168 | 2,150 |
| 有双正候选，原动作两档均负 | 162 | 2 | 2/103 | 0/11 | 131 | 130 |
| 出口收缩 | 1,295 | 23 | 23/103 | 4/11 | 919 | 903 |
| 出口收缩且原动作长期负 | 919 | 18 | 18/103 | 2/11 | 648 | 637 |

即使去掉 32 帧占用，“有双正候选、原动作两档均负”也只能覆盖 2/103 次致死事件。“出口收缩”可在无占用时覆盖 36/103，仍有大量原胜局触发。以上任何一条单独用来上线，都缺少选择有效撤离时机的证据。原始胜局中的非致死高压状态可作同阶段对照。

历史 v1948 首次受击预报在相同训练组的整种子折外选定阈值上，32 局中 3 局落在提前 24–40 帧窗口、1 局太早、28 局未触发。其数据只覆盖首次受击以前。复核来源为 `.tmp_v1948_6b_first_hit_forecast_20261202/verification.json`，SHA-256 `de7bb10ab96450a96bdc40d253c7bf5c6084f1ca6428cae233b88e54a806997e`。用于下轮比较时保留首次受击基线，末次致死和反复受击需独立建标签。 [旧预报采样口径](../../../../../tools/rl/v1948_6b_first_hit_forecast.py#L43)

下一步用现有几何筛选采样和分层取对照状态。每个真实分支给出原策略、固定方向、多段路线的完整终局。允许上线的门控需要从当前和历史观测预测相对收益，用同一 Boss 阶段的原胜局、未致死与只有晚避让的干扰窗约束误介入。以整颗种子分折，把同种子的所有时窗与分支留在一起。主报告同时给出新增完整通关、原胜局回退、每局实际介入次数和完整训练组对照结果。仅用受击预测或几何分数不能确认能救回终局。 [训练工单](WORK_ORDER_NORM_R28.md)

## 复算命令

在研究端仓库根目录运行。保留原始轨迹和原始输入。

```powershell
@'
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

root = Path('.tmp_v1920_state3_replication_training_cohort_20261202')
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

plan, proof = (read(root / name) for name in ('plan.json', 'verification.json'))
seeds = set(range(40200, 40232))
assert plan['training_only'] and set(plan['seeds']) == seeds
assert seeds.isdisjoint(plan['known_seeds_excluded_from_allocation'])
assert {row['seed'] for row in proof['rows']} == seeds
print('source', sha256((root / 'verification.json').read_bytes()).hexdigest())

rules = ('any_exit', 'chosen_long_gap', 'chosen_both_bad',
         'contracting', 'contracting_chosen_long_gap')
summary = {name: Counter() for name in rules}
opportunities = Counter()
for row in proof['rows']:
    seed = row['seed']
    folder = root / 'Phi' / f'campaign-{seed}'
    path = folder / 'trajectory.npz'
    episode = read(folder / 'episode.json')
    assert sha256((folder / 'episode.json').read_bytes()).hexdigest() == row['record_sha256']
    assert sha256(path.read_bytes()).hexdigest() == row['trajectory_sha256'] == episode['trajectory_sha256']
    assert episode['checkpoint_sha256'] == plan['checkpoint_sha256']
    win = row['normal_cleared']
    assert win == episode['normal_cleared']
    with np.load(path, allow_pickle=False) as q:
        stage = q['stage'] == 7
        x, chosen, death = q['features'][stage], q['action'][stage] // 4, q['native_deaths_delta'][stage] > 0
        assert np.all(np.diff(q['frame'][stage]) == 2)
    mobile = (x[:, 8] > .5) | (x[:, 11] > .5)
    scope = mobile & (x[:, 3] == 0)
    hits = np.flatnonzero(mobile & np.r_[x[1:, 10] > .5, False])
    deaths = np.flatnonzero(death)
    fatal = []
    for h, hit in enumerate(hits):
        next_hit = hits[h + 1] if h + 1 < len(hits) else len(x)
        death_at = deaths[np.searchsorted(deaths, hit):]
        if len(death_at) and death_at[0] < min(next_hit, hit + 17):
            fatal.append(hit)
    assert len(fatal) == len(deaths)
    fatal = np.array(fatal)
    short, long = x[:, 339:393:3], x[:, 522:576:3]
    safe_count = ((short > 0) & (long > 0)).sum(axis=1)
    options = scope & (safe_count > 0)
    idx = np.arange(len(x))
    chosen_short, chosen_long = short[idx, chosen], long[idx, chosen]
    scope_sum = np.cumsum(np.r_[0, ~scope])
    continuous = np.r_[np.zeros(8, dtype=bool), scope_sum[9:] == scope_sum[:-9]]
    lost = np.r_[np.zeros(8, dtype=int), safe_count[:-8] - safe_count[8:]]
    contracting = options & continuous & (safe_count <= 4) & (lost >= 4)
    masks = (options, options & (chosen_short > 0) & (chosen_long < 0),
             options & (chosen_short < 0) & (chosen_long < 0),
             contracting, contracting & (chosen_long < 0))
    skip = 16
    minimum, maximum = 12, 20
    terminal_hit = int(fatal[-1]) if not win else -100
    opportunities['fatal_events'] += len(fatal)
    opportunities['failure_terminal'] += not win
    for name, fire in zip(rules, masks):
        stats = summary[name]
        possible = np.flatnonzero(fire)
        eligible = (fatal[None, :] - possible[:, None] >= minimum) & (fatal[None, :] - possible[:, None] <= maximum)
        stats['eligible_matched_events'] += int(np.sum(eligible.any(axis=0)))
        active, until = [], 0
        for i in possible:
            if i >= until:
                active.append(i)
                until = i + skip
        active = np.array(active, dtype=int)
        lead = fatal[None, :] - active[:, None]
        pairs = (lead >= minimum) & (lead <= maximum)
        matched = pairs.any(axis=1)
        stats['armed'] += len(active)
        stats['matched_fires'] += int(matched.sum())
        stats['matched_events'] += int(pairs.any(axis=0).sum())
        stats['terminal_seen'] += int(np.any((terminal_hit - active >= minimum) & (terminal_hit - active <= maximum)))
        stats['win_armed'] += len(active) if win else 0
        stats['win_unmatched'] += int((~matched).sum()) if win else 0
        stats['eligible_frames'] += int(fire.sum())
print('opportunities', dict(opportunities))
for name, count in summary.items():
    print(name, dict(count))
'@ | python -
```

