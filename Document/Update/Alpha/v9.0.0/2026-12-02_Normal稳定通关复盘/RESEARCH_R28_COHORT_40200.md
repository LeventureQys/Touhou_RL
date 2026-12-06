# NORM-R28 · 32 条训练组轨迹的 6B 失败定位

2026-12-03，研究端离线读取既存 Phi 训练组。固定范围为 40200–40231，全部是预登记训练根，累计 2,049,031 次两帧决策。逐局复核 episode、轨迹与既有校验表中的 SHA，冻结策略、模拟器、自然开局、终局原生标志和关卡路径均与登记一致。校验表 SHA-256 为 `75f90bd0702b8ac9acd32438d18a85c493e75ad9690de9120073ee99c54bd295`。以下为研究端离线复算及既存原生分支报告，未启动新模拟器。 [训练组登记](../../../../../ASSET_SYNC.md#199-配对效果模型复核及新独立筛选设置)

## 关卡资源和退路

- Phi 全部进入 6B，完整通关 21 局。11 个败局均有终局死亡可定位。入 6B 时，成功组生命库存中位数 4，失败组 2；Bomb 中位数均为 1，P 中位数分别为 119 和 117。这些是未经干预的分组观察。测试 6B 撤离的同时，保留第 5 关带更多生命入场的独立试验。
- 27/32 局入 6B 时 P 未满，但 32/32 都曾达到 128 P。每局至少死一次，末次死亡之后均未恢复到 128 P。优先配对受击后到后续 Boss 输出阶段的主动拾取，并保留未满 P 入场补足对照。
- 103 次 6B 死亡都能在前 32 帧内对齐一处进入 DYING 的决策。该处观测 Bomb 全为 0，且之前 32 帧均处于连续的可移动零 Bomb 范围。100/103 到受击时没有在 16、32 帧评分上同时为正的固定移动，81/103 从受击前 32 帧有至少一个同时为正的候选降为 0。
- 11 个败局在末次受击时的候选都为零；9 局在早 32 帧仍有正分方向。另两局在窗口起点已归零，可用于检验更早预警的取样范围。所有 280,871 次可移动有 Bomb 决策的长期编码均填零。若要判定新路线是否减少释放，须同时采有库存时的同帧观测和原生 Bomb 开始事件。

| 败局种子 | 末次受击前 32 帧的原生起点 | 受击决策行帧 | 早 32 帧双正候选数 |
|---:|---:|---:|---:|
| 40203 | 125490 | 125524 | 8 |
| 40207 | 124818 | 124852 | 0 |
| 40209 | 118836 | 118870 | 2 |
| 40210 | 121548 | 121582 | 5 |
| 40211 | 122848 | 122882 | 11 |
| 40213 | 120526 | 120560 | 18 |
| 40215 | 115254 | 115288 | 18 |
| 40217 | 117664 | 117698 | 0 |
| 40223 | 124000 | 124034 | 14 |
| 40226 | 120892 | 120926 | 16 |
| 40229 | 119320 | 119354 | 8 |

记录帧为动作执行后帧号。配对从早 32 帧那条决策实施前恢复，因此原生起点等于受击记录帧减 34。这些锚点只适用于本表冻结 Phi 的轨迹，40226 演示使用另一策略和另一套帧号。正分候选来自现有几何评分，须实际执行才能确认减伤或救回。

## 既有试验对下一步的约束

研究端检查工作区的已完成报告。它们描述历史原生运行，训练端当前状态仍需本次回执。

| 试验 | 既存原生结果 | 影响 |
|---|---|---|
| v1951，第 5 关晚提交 | 32 条原生复放，19/32，Phi 为 21/32。救回 40210、40226、40229，回退 40202、40216、40219、40220、40231 | 保留三条救回作训练对照，当前策略不进开发门 |
| v1944，第 5 关二次动作 | 29 个起点，149 条原生复放，4 个起点上的 8 个动作救回，另有 15 个动作使原胜局回退 | 二次动作与风险门须配套检验 |
| v1956，第 5 关直接首动作 | 5 个起点，95 条原生复放。35 个动作救回，26 个回退 | 起点内动作选择可显著改变终局 |
| v1954，6B 预测触发后固定动作 | 3 个起点，57 条原生复放。5 个救回动作全部来自 40226；40215 没有救回，40227 原胜局无回退 | 继续测多段撤离，固定动作结果只对原起点成立 |
| v1958，6B 动作选择拟合 | 7 个起点、133 条原生标签，3,250 次更新。整种子留出的所有阈值均无救回，所选阈值未介入。冻结 SHA `a94827ed96854841caa7968ebef6542aabecdf0c1c1c12142a16542e0d9de98f` 与现有模型文件一致 | 优先增加互异起点、同窗负例和真实多段路线标签。现有选择器不进开发门 |

各报告的 SHA-256 如下。

| v1944 | v1951 | v1954 | v1956 | v1958 |
|---|---|---|---|---|
| `3a1c2e74442ecd45efd12ab2e732892a5aacedcf9eab71e8ce04dbda1624dd54` | `8045044d382a00bfd3f4812a8c5083973f9d42fc39ed49fb54abbfd8f3fb0658` | `45dd9ee3c5d93c87fa762ef98b8fdd8ef4439d7f03bb5a5d74662f4adbf932e9` | `9b78289e4bc20075e8b6abf5764ebb84cb7e0137c6458dd9df951fe614a3356a` | `ff28691b0ab415374619b38f4f681f363f491857123b98e10b3d4ce5556f9e83` |

## 晚第二动作的拟合与复现差异

2026-12-04，研究端逐项核对 v1933、v1951 的冻结权重、原生引擎、动作选择开关和逐局轨迹。两组用同一较晚第二动作模型 `ec790bae…`。原运行源码只在命令行可选模型列表多一个未调用的选项。各组的「只执行首次动作」也使用同一冻结权重。用拟合计划的整根种子名单核对两组是否进入过拟合。

| 数据范围 | Phi | 只执行首次动作 | 加较晚第二动作 | 相比首次动作救回 / 回退 |
|---|---:|---:|---:|---:|
| 原组已进拟合 30 根 | 21/30 | 18/30 | 25/30 | 7 / 0 |
| 原组未进拟合 2 根 | 2/2 | 2/2 | 2/2 | 0 / 0 |
| 402 组未进拟合 32 根 | 21/32 | 20/32 | 19/32 | 0 / 1 |

原组有 8 局因第二动作出现实际按键分歧，7 个救回全部在已进拟合的种子上。402 组有 7 局改变按键，5 局改变了进入 6B 的生命或 Bomb，其余整局终局相同，唯一输赢变化为回退。该局第二动作生效前的观察和实际按键逐项相同，进入 6B 的生命／Bomb 从只执行首动作的 2/3 变为加第二动作后 3/2。加第二动作的整局仍失败。

这版在 402 组相对 Phi 仍有三个胜局改善，但相对同一首次动作策略，没有新增救回。R28 的前段对照应把「采用第一次动作」和「后续是否介入」分开，组合观察实际按键、原生资源及整局净胜。历史同根收益和未拟合复现分开汇报；现有晚第二动作版不作为默认接力策略。 [拟合种子与冻结权重](../../../../../.tmp_v1925_state3_wide_late_opportunity_fit_20261202/plan.json) · [原组整局](../../../../../.tmp_v1933_state3_late_opportunity_wide_runtime_20261202/verification.json) · [402 组整局](../../../../../.tmp_v1951_state3_late_opportunity_replication_runtime_20261202/verification.json) · [402 组首次动作完整对照](../../../../../.tmp_v1929_state3_first_only_replication_training_20261202/verification.json)

## 复算命令

从研究端仓库根目录运行。每个受击只在同段内关联下一次受击之前、至多 32 帧内的一次死亡。

```powershell
@'
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

root = Path('.tmp_v1920_state3_replication_training_cohort_20261202')
plan, report = (read(root / name) for name in ('plan.json', 'verification.json'))
assert plan['training_only'] and plan['disjoint_from_development_validation_and_final']
seeds = set(range(40200, 40232))
assert set(plan['seeds']) == seeds and seeds.isdisjoint(plan['known_seeds_excluded_from_allocation'])
assert {r['seed'] for r in report['rows']} == seeds and len(report['rows']) == len(seeds)
print('manifest',sha256((root/'verification.json').read_bytes()).hexdigest())
total = Counter()
entry = {True: [], False: []}
for proof in sorted(report['rows'], key=lambda r: r['seed']):
    seed = proof['seed']
    folder = root / 'Phi' / f'campaign-{seed}'
    source = folder / 'episode.json'
    episode = read(source)
    assert sha256(source.read_bytes()).hexdigest() == proof['record_sha256']
    data = folder / 'trajectory.npz'
    assert sha256(data.read_bytes()).hexdigest() == proof['trajectory_sha256'] == episode['trajectory_sha256']
    assert episode['seed'] == seed and episode['natural_start'] and episode['warm_prefix'] is None
    assert episode['checkpoint_sha256'] == plan['checkpoint_sha256'] and episode['binary_sha256'] == plan['simulator_sha256']
    assert proof['all_physical_actions_equal_reference']
    assert episode['visited_stages'] == [0, 1, 2, 4, 5, 7] and not episode['continues']
    final = episode['final_native_status']
    assert final['practice'] == final['retries'] == 0
    win = bool(final['cleared'] == 1 and final['supervisor'] == 9)
    assert win == episode['normal_cleared'] == proof['normal_cleared']
    with np.load(data, allow_pickle=False) as q:
        x, stage, frame = (q[key] for key in ('features', 'stage', 'frame'))
        death = q['native_deaths_delta'] > 0
    indices = np.flatnonzero(stage == 7)
    assert len(x) == proof['decisions'] == episode['decisions'] and len(indices)
    x, frame, death = x[indices], frame[indices], death[indices]
    assert np.all(np.diff(frame) == 2)
    power = np.rint(x[:, 4] * 128).astype(int)
    stock = np.rint(x[:, 3] * 8).astype(int)
    lives = np.rint(x[:, 2] * 4).astype(int)
    assert [int(lives[0]), int(stock[0])] == proof['entry_lives_Bomb']
    entry[win].append((lives[0], stock[0], power[0]))
    total['controls'] += proof['decisions']
    total['no_fullP'] += not np.any(power == 128)
    total['entry_underfull'] += power[0] < 128
    total['last_death_to_fullP'] += bool(death.any() and np.any(power[np.flatnonzero(death)[-1] + 1:] == 128))
    total['with_6b_death'] += death.any()
    mobile = (x[:, 8] > .5) | (x[:, 11] > .5)
    stocked = mobile & (stock > 0)
    scope = mobile & (stock == 0)
    total['stocked_mobile'] += stocked.sum()
    total['stocked_with_long_obs'] += np.count_nonzero(np.any(x[stocked, 522:] != 0, axis=1))
    counts = ((x[:, 339:393:3] > 0) & (x[:, 522:576:3] > 0)).sum(axis=1)
    hit = np.flatnonzero(mobile & np.r_[x[1:, 10] > .5, False])
    dead_rows = np.flatnonzero(death)
    total['6b_deaths'] += len(dead_rows)
    total['6b_death_while_stocked'] += np.count_nonzero(stock[dead_rows] > 0)
    terminal = dead_rows[-1] if not win and len(dead_rows) else -1
    terminals = []
    for p, j in enumerate(hit):
        next_hit = hit[p + 1] if p + 1 < len(hit) else len(death)
        later_death = dead_rows[dead_rows >= j]
        if not len(later_death) or later_death[0] >= min(next_hit, j + 17):
            continue
        actual_death = later_death[0]
        total['death_linked_hits'] += 1
        total['linked_hit_stocked'] += stock[j] > 0
        total['linked_hit_zero'] += stock[j] == 0
        if j < 16 or not scope[j-16:j+1].all():
            if actual_death == terminal:
                terminals.append((int(frame[j]), int(stock[j]), None, None))
            continue
        total['contiguous_zero'] += 1
        total['long_at_tminus32_positive'] += counts[j-16] > 0
        total['now_zero'] += counts[j] == 0
        total['opportunity_32to0'] += counts[j-16] > 0 and counts[j] == 0
        if actual_death == terminal:
            terminals.append((int(frame[j]), int(stock[j]), int(counts[j-16]), int(counts[j])))
    if not win:
        print('failure',seed,tuple(int(k) for k in entry[False][-1]),'final',episode['end'],int(power[-1]),'deaths',len(dead_rows),'last_hit',terminals)
for win, values in entry.items():
    v = np.array(values)
    print('group',win,len(v),'entry_lives_bomb_power_min_median_max', np.vstack([v.min(axis=0),np.median(v, axis=0),v.max(axis=0)]).tolist(),
          'entry_stocked',int(np.count_nonzero(v[:,1]>0)),'entry_low_life',int(np.count_nonzero(v[:,0]<=1)))
print('total',dict(total))
'@ | python -
```

### 同一冻结晚第二动作的分组复算

```powershell
@'
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return sha256(p.read_bytes()).hexdigest()
def u(name): return Path(f'.tmp_{name}_20261202')

fit=u('v1925_state3_wide_late_opportunity_fit')
fitplan=read(fit/'plan.json')
fitproof=read(fit/'verification.json')
models=fitproof['models']
checkpoint=sha(fit/'followup.ts')
assert checkpoint==models['followup']['checkpoint_sha256']
pairs=[
    (u('v1862_state3_wide_training_cohort'),u('v1863_state3_wide_first_only'),u('v1933_state3_late_opportunity_wide_runtime')),
    (u('v1920_state3_replication_training_cohort'),u('v1929_state3_first_only_replication_training'),u('v1951_state3_late_opportunity_replication_runtime')),
]
runner='v1744_stage5_state3_runtime_audit.py'
# The snapshots use the same rollout and replay orchestration.
def runtime(root):
    path=root/runner
    assert sha(path)==read(root/'plan.json')['source_sha256']
    return path.read_text(encoding='utf-8').replace("'guarded_first','first_effect'", "'guarded_first'")
assert runtime(pairs[0][2])==runtime(pairs[1][2])

def episode(r,expected):
    home=Path(r['source'])
    path=home/'episode.json'
    assert sha(path)==r.get('episode_sha256',r.get('record_sha256'))
    e=read(path)
    assert e['warm_prefix'] is None and e['natural_start'] and e['start_stage']==0
    assert e['checkpoint_sha256']==expected and e['trajectory_sha256']==r['trajectory_sha256']
    assert e['visited_stages']==[0,1,2,4,5,7]
    assert (r['policy']=='Phi' or r['native_replayed']) and r['normal_cleared']==e['normal_cleared']
    n=e['final_native_status']
    assert not n['practice'] and not n['retries'] and bool(n['cleared']==1 and n['supervisor']==9)==e['normal_cleared']
    assert e['audio'] and all(all(not a[k] for k in ('musicMode','playSounds','musicVolume','sfxVolume')) for a in e['audio'])
    return home/'trajectory.npz',e

def compare_applied(first,later):
    def trace(path,ep):
        assert sha(path)==ep['trajectory_sha256']
        with np.load(path,allow_pickle=False) as q:
            fields=('features','mask','stage','frame','action','reference_action','option_decision','option')
            data={k:q[k] for k in fields}
        assert np.all(np.diff(data['frame'])==2) and data['frame'][0]==2
        return data
    fa=trace(*first)
    la=trace(*later)
    n=min(len(fa['frame']),len(la['frame']))
    differences=np.flatnonzero(fa['mask'][:n]!=la['mask'][:n])
    starts=np.flatnonzero((la['option_decision']!=0)&(la['option']>0))
    if not len(differences):
        assert len(fa['frame'])==len(la['frame']) and first[1]['final_native_status']==later[1]['final_native_status']
        return None
    i=int(differences[0])
    assert np.array_equal(fa['features'][:i+1],la['features'][:i+1])
    assert len(starts)==2 and starts[1]<=i<starts[1]+4
    assert fa['stage'][i]==la['stage'][i]==5
    for arm in (fa,la):
        assert np.array_equal(arm['action'][arm['stage']==7],arm['reference_action'][arm['stage']==7])
    return 2*i

for base,first,later in pairs:
    reports=[read(root/'verification.json') for root in (base,first,later)]
    plans=[read(root/'plan.json') for root in (base,first,later)]
    assert all(j['training_only'] for j in reports+plans)
    assert all(r['all_actions_are_frozen_reference'] for r in reports[:1])
    assert reports[0]['actual_audited_games']==reports[1]['actual_native_full_replays']==reports[2]['actual_native_full_replays']==32
    assert reports[0]['full576_native_replays']>=2
    assert plans[1]['checkpoint_sha256']=='57f2e563b725840fdb59833c2a5bcd4f99d042ac264f04a9c9091580ff713bdb'
    assert plans[2]['checkpoint_sha256']==checkpoint and plans[2]['fit_proof_sha256']==sha(fit/'verification.json')
    assert plans[2]['cohort_proof_sha256']==sha(base/'verification.json') and plans[1]['cohort_proof_sha256']==sha(base/'verification.json')
    assert len({pl['reference_sha256'] for pl in plans})==1
    rows=[{r['seed']:r for r in j['rows']} for j in reports]
    assert set(rows[0])==set(rows[1])==set(rows[2]) and len(rows[0])==32
    overlap=set(rows[0])&set(fitplan['fitted_roots'])
    for seed in sorted(rows[0]):
        b,f,l=(r[seed] for r in rows)
        b_ep=episode(b,plans[0]['checkpoint_sha256'])
        f_ep=episode(f,plans[1]['checkpoint_sha256'])
        l_ep=episode(l,checkpoint)
        diff=compare_applied(f_ep,l_ep)
        assert b_ep[1]['reset_hash']==f_ep[1]['reset_hash']==l_ep[1]['reset_hash']
        wins=b['normal_cleared'],f['normal_cleared'],l['normal_cleared']
        count='seen' if seed in overlap else 'unseen'
        if seed==min(rows[0]):
            totals=Counter()
        totals[('root',count)]+=1
        for tag,win in zip(('Phi','first','late'),wins):
            totals[(tag,count)]+=win
        a=np.array(f['6B_entry_lives_Bomb'])
        z=np.array(l['6B_entry_lives_Bomb'])
        if diff is not None:
            totals[('second_real_change',count)]+=1
        if wins[1]!=wins[2]:
            totals[('second_rescue' if wins[2] else 'second_regression',count)]+=1
            assert diff is not None and l['state3_commit_ages'][-1]==115
            print('second_flip',later.name,seed,count,wins, 'first_actual_diff',diff,'life_bomb_before6B',a.tolist(),z.tolist(),flush=True)
        if diff is not None:
            totals[('6B entry livesBomb changed',count)]+=int(np.any(a!=z))
    print(later.name,'overlap',len(overlap),'summary',sorted((list(k),int(v)) for k,v in totals.items()),flush=True)
'@ | python -
```

