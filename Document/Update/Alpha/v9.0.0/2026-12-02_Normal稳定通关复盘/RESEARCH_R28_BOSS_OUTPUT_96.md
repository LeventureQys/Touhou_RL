# NORM-R28 · 6B 输出阶段的跨训练组复算

2026-12-03，研究端对照 36400–36463 与 40200–40231 两批共 96 个既存训练开局。读取原生 Boss 生命和已执行控制，核对轨迹 SHA 与冻结策略。另核验 36410 的 36 条既存原生分支。此次未启动新模拟器。 [两批训练根身份](RESEARCH_R28_BOSS_WAVE_REPLICATION.md)

## 站位与净生命下降

用可见单 Boss 的 ECL 主子程序、最大生命和阶段初始生命识别阶段。仅比较两帧内保持相同阶段、Boss 计时连续、未发生 P 或 Bomb 库存变化、玩家处于正常状态且聚焦射击的记录。从全局排除过去 1,000 逻辑帧曾按 Bomb 或库存下降的区间。相邻两个生命读数与基础生命编码相容，把阶段切换和 HP 上升排除。

“近”是横向偏差小于 16 像素，“远”是至少 64 像素。在同种子、同阶段、同 P、同 Bomb 库存与同 240 刻度计时段内，近远各至少 8 条观测才成立。下表在计时段内求每 100 次两帧决策的 Boss 净掉血，再按种子等权平均。该关联可定位输出机会和配对样本。实际出手的因果效应由同起点原生分支测量。

| 6B 子程序 | 364 组 近 / 远 | 364 组 近更高 / 有对照 | 402 组 近 / 远 | 402 组 近更高 / 有对照 |
|---|---:|---:|---:|---:|
| 15 | 3,776 / 1,404 | 48 / 48 | 3,852 / 1,320 | 28 / 28 |
| 27 | 4,005 / 1,344 | 27 / 28 | 3,894 / 1,101 | 22 / 22 |
| 31 | 3,832 / 936 | 40 / 40 | 3,864 / 1,172 | 13 / 13 |
| 34 | 3,682 / 981 | 39 / 39 | 3,563 / 838 | 16 / 17 |
| 38 | 3,813 / 802 | 26 / 26 | 3,894 / 1,363 | 8 / 8 |

子程序 26 在两批 95 个有样本的种子中，共 161,016 次符合筛选的近对准观测，生命始终为 60,000。它适合做输出门控的对照。实际可伤原因仍待 `ENEMIES` 中接受伤害、可扣血和耐久标志核验。 [原生伤害标志来源](RESEARCH_R28_BOSS_40226.md)

## 真实动作分支里的时间差

36410 的阶段 34 起点位于原生帧 118300、118356。两个起点之前 1,000 帧均无 Bomb 按键或库存下降。两组各试 18 个移动与聚焦组合，强制 32 帧、射击保持、初始库存为零，全都最终失败。

- 118300 起点各路线前 32 帧净下降 465–617 HP。聚焦原地与聚焦右移的期末横向偏差分别为 11.8 和 73.8 像素，两条路线同期均净下降 617 HP。
- 118356 起点各路线前 32 帧都只净下降 47 HP，窗口内都登记死亡。该迟起点无法验证持续输出收益。

移动后第一段的 HP 变化可能受已发射子弹影响。首轮输出对照应覆盖探测到可伤、走到可命中位置并持续射击的过程，同起点比较原路线和安全跟随。记录 32 帧短读数和约 120–240 帧持续读数，阶段提前结束时另记击破时间。对照起点可先用 40200 帧 114026（118 P、3 Bomb）与 40213 帧 115464（128 P、0 Bomb）两条原路径，各自验证危险和可伤标志、运行各自的同起点配对。两种结果仍以自然完整通关复核。 [训练工单](WORK_ORDER_NORM_R28.md)

## 复算命令

以下是历史轨迹观察，参数 `364` 和 `402` 各运行一次。

```powershell
@'
from collections import defaultdict
from hashlib import sha256
import json
import sys
from pathlib import Path
import numpy as np

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

cohort = sys.argv[1]
if cohort == '364':
    root = Path('.tmp_v1057_diverse_prefix_collection_20261130')
    plan, manifest = (read(root / name) for name in ('plan.json', 'manifest.json'))
    assert set(plan['training_roots']) == set(range(36400, 36464)) == set(manifest['training_roots'])
    assert manifest['usable'] and not manifest['unavailable']
    records, model, subdir = manifest['reference_episodes'], plan['reference_sha256'], 'reference'
    identity = root / 'manifest.json'
else:
    assert cohort == '402'
    root = Path('.tmp_v1920_state3_replication_training_cohort_20261202')
    plan, manifest = (read(root / name) for name in ('plan.json', 'verification.json'))
    seeds = set(range(40200, 40232))
    assert plan['training_only'] and plan['disjoint_from_development_validation_and_final']
    assert set(plan['seeds']) == seeds and seeds.isdisjoint(plan['known_seeds_excluded_from_allocation'])
    assert len(manifest['rows']) == 32 and {row['seed'] for row in manifest['rows']} == seeds
    records, model, subdir = manifest['rows'], plan['checkpoint_sha256'], 'Phi'
    identity = root / 'verification.json'
print('manifest',cohort,sha256(identity.read_bytes()).hexdigest())

def integer(values):
    return np.rint(values).astype(int)

phase_rows = defaultdict(lambda: np.zeros((2, 3), dtype=np.int64))
per_seed = defaultdict(set)
matched = defaultdict(list)
far_anchors = defaultdict(list)
for row in records:
    seed = row['seed']
    folder = root / subdir / f'campaign-{seed}'
    episode = read(folder / 'episode.json')
    if cohort == '364':
        assert episode == row
    else:
        assert sha256((folder / 'episode.json').read_bytes()).hexdigest() == row['record_sha256']
    assert sha256((folder / 'trajectory.npz').read_bytes()).hexdigest() == episode['trajectory_sha256'] == row['trajectory_sha256']
    assert episode['checkpoint_sha256'] == model and episode['warm_prefix'] is None
    native = episode['final_native_status']
    assert native['retries'] == native['practice'] == 0
    with np.load(folder / 'trajectory.npz', allow_pickle=False) as q:
        stage = q['stage'] == 7
        mask_all, stockdown = q['mask'], q['native_bombs_spent']
        full_i = np.arange(len(stage))
        last_bomb = np.maximum.accumulate(np.where(((mask_all & 2) != 0) | (stockdown > 0), full_i, -100000))
        since = ((full_i - last_bomb) * 2)[stage]
        x, frame, mask = (q[key][stage] for key in ('features', 'frame', 'mask'))
    idx = np.arange(len(x))
    basic = x[:, 140:160].reshape(-1, 4, 5)
    phase = x[:, 394:490].reshape(-1, 4, 24)
    boss = (phase[:, :, 0] > .5) & (phase[:, :, 1] > .5)
    assert np.array_equal(boss, (basic[:, :, 4] > .5) & (basic[:, :, 3] > .5))
    ordinal = boss.argmax(axis=1)
    b, z = basic[idx, ordinal], phase[idx, ordinal]
    maximum = integer(z[:, 3].astype('float64') * 60000)
    hp = integer(z[:, 2].astype('float64') * maximum)
    initial = integer(z[:, 4].astype('float64') * maximum)
    timer = integer(z[:, 5].astype('float64') * 3600)
    sub = integer(z[:, 8].astype('float64') * 512)
    power, stock = integer(x[:, 4] * 128), integer(x[:, 3] * 8)
    dx = np.abs(b[:, 0] * 384)
    valid = ((boss.sum(1) == 1) & (maximum > 0) & (hp > 0)
             & (z[:, 2] < 8) & (z[:, 3] < 8)
             & (integer(b[:, 2].astype('float64') * 60000) == np.minimum(hp, 60000))
             & (x[:, 8] > .5))
    delta = hp[:-1] - hp[1:]
    same = (valid[:-1] & valid[1:] & (np.diff(maximum) == 0) & (np.diff(initial) == 0)
            & (np.diff(sub) == 0) & (np.diff(timer) >= 0) & (np.diff(timer) <= 2)
            & (np.diff(power) == 0) & (np.diff(stock) == 0) & (np.diff(frame) == 2))
    use = (same & ((mask[:-1] & 5) == 5) & (since[:-1] >= 1000)
           & (since[1:] >= 1000) & (delta >= 0))
    selected = np.flatnonzero(use & ((dx[:-1] < 16) | (dx[:-1] >= 64)))
    stats = defaultdict(lambda: np.zeros((2, 3), dtype=np.int64))
    for i in selected:
        key = (int(sub[i]), int(maximum[i]), int(initial[i]))
        interval = (key, int(power[i]), int(stock[i]), int(timer[i] // 240))
        column = int(dx[i] >= 64)
        measures = (1, int(delta[i]), int(delta[i] > 0))
        phase_rows[key][column] += measures
        per_seed[key].add(seed)
        stats[interval][column] += measures
    for (key, p, bomb, slab), values in stats.items():
        if values[:, 0].min() < 8:
            continue
        near, far = values[:, 1] / values[:, 0] * 100
        matched[key].append((seed, near, far))
        if near > far and values[:, 1].sum() > 0:
            rr = np.flatnonzero(use & (dx[:-1] >= 64) & (sub[:-1] == key[0])
                 & (maximum[:-1] == key[1]) & (initial[:-1] == key[2]) & (power[:-1] == p)
                 & (stock[:-1] == bomb) & (timer[:-1] // 240 == slab))
            j = rr[np.argmax(dx[rr])]
            far_anchors[key].append((seed, int(frame[j] - 2), p, bomb,
                 int(timer[j]), round(float(dx[j]), 1), int(hp[j]), row['normal_cleared']))

for key, vals in sorted(phase_rows.items()):
    if key[0] not in (15, 26, 27, 31, 34, 38, 67, 71):
        continue
    strata = matched[key]
    roots = sorted({r[0] for r in strata})
    seed_avgs = [np.mean([(a,b) for root,a,b in strata if root == s], axis=0) for s in roots]
    print('phase', key, 'seeds', len(per_seed[key]), 'near&far', vals.tolist(),
          'matched_strata', len(strata), 'matched_seeds', len(roots),
          'matched_near_higher', int(sum(a > b for a,b in seed_avgs)),
          'matched_rate', np.round(np.mean(seed_avgs, axis=0), 2).tolist() if seed_avgs else [])
    if key[0] in (26, 34):
        anchors = far_anchors[key]
        selected = [next((r for r in anchors if r[-1] == w), None) for w in [True, False]]
        print('anchors', selected)

'@ | python - 402
```

以下是两组 36410 原生分支的 32 帧对照。

```powershell
@'
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def observe(rows):
    boss = rows[:,394:490].reshape(-1,4,24)
    active = (boss[:,:,0]>.5)&(boss[:,:,1]>.5)
    m = boss[np.arange(len(rows)),active.argmax(1)]
    raw = rows[:,140:160].reshape(-1,4,5)[np.arange(len(rows)),active.argmax(1)]
    hp = np.rint(np.rint(m[:,3]*60000)*m[:,2]).astype(int)
    phase = np.rint(m[:,8]*512).astype(int)
    valid = (active.sum(1)==1)&(phase==34)&(np.rint(m[:,3]*60000)==18000) & (hp>0)
    assert np.array_equal(np.rint(raw[valid,2]*60000).astype(int),hp[valid])
    return valid,hp,np.abs(raw[:,0]*384)

for timing,name in [('early','.tmp_v1072_earlier_branch_teacher_20261130'),('late','.tmp_v1061_extended_branch_teacher_20261130')]:
    p=Path(name)
    sent=read(p/'plan.json')['states']
    i=next(i for i,x in enumerate(sent) if x['seed']==36410)
    state=read(p/'states.json')['states'][i]
    origin=sent[i]
    obs=Path(state['folder'])/'expected_observation.npy'
    assert sha256(obs.read_bytes()).hexdigest()==state['observation_sha256']
    native=np.load(obs,allow_pickle=False)
    assert state['state']['bombs_remaining']==0
    original=Path(origin['source'])/'trajectory.npz'
    assert sha256(original.read_bytes()).hexdigest()==state['trajectory_sha256']
    with np.load(original,allow_pickle=False) as q:
        index=origin['index']
        prev=np.arange(index-500,index)
        assert np.array_equal(native,q['features'][index])
        print(timing,'origin',state['frames'],'shoot',origin['shoot'],'previous_Bomb_pressed',int(np.count_nonzero(q['mask'][prev]&2)),'previous_B_consumed',float(q['native_bombs_spent'][prev].sum()))
    for move in range(18):
        run=p/f'choice-{2*move}-group-{i//8}'/'campaign-36410'
        r=read(run/'episode.json')
        archive=run/'trajectory.npz'
        assert sha256(archive.read_bytes()).hexdigest()==r['trajectory_sha256']
        with np.load(archive,allow_pickle=False) as q:
            x=q['features']
            assert np.array_equal(x[0],native)
            assert np.all(q['mask'][:min(len(x),16)]&2==0)
            assert r['forced_first_action']==4*move+2*origin['shoot']
            assert np.all(q['action'][:min(len(x),16)]==r['forced_first_action'])
            phase,hp,dx=observe(x[:61])
            if len(phase)<=16 or not phase[:17].all():
                print('no_comparable_32',timing,move,len(x))
                continue
            print('forced',timing,move,int(hp[0]-hp[16]),[round(float(z),1) for z in dx[[0,16]]],
                  int(q['native_deaths_delta'][:16].sum()),r['normal_cleared'])
'@ | python -
```

