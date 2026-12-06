# NORM-R28 · 几何分数筛选原生救回动作

2026-12-03，研究端读取 v1061 与 v1072 已核对的历史标签与原始 522 维观测。限定 6B 阶段 67 或 71、原生起点零 Bomb、强制动作无 Bomb 键。每个起点有 18 个移动及聚焦组合，保持该起点的原射击位。标签来自 32 帧控制后的完整原生终局。研究端未运行新游戏。 [原生分支复核与来源](RESEARCH_R28_BOSS_NATIVE_BRANCHES.md)

## 现有分数能保留多少实际救回

| 阶段与起点 | 有救回动作的起点 | 只留余量分为正的动作 | 余量排序第一 | 余量排序前五 |
|---|---:|---:|---:|---:|
| 67 较早 | 3/10 | 2 | 0 | 1 |
| 67 较晚 | 0/10 | 0 | 0 | 0 |
| 71 较早 | 10/12 | 9 | 3 | 7 |
| 71 较晚 | 10/12 | 2 | 4 | 8 |
| 合计 | 23/44 | 13 | 7 | 16 |

每列计选中的至少一个候选能实际救回的起点。排序并列时按原固定动作编号。44 个起点中，有 19 个至少八个动作并列最高，8 个全部并列。把所有最高并列都算在内，也只有 11 个起点包含救回动作。最高分的并列用预测终点与瞄准目标距离打破后，首选命中 6/23，前五命中 17/23。仅凭其它种子在相同阶段和时机的成功频次，整颗种子留出的首选命中 4/23。

其余候选的收益要在原生分支中确认。这批起点均来自原败局，排序结果只衡量已有分支表中的候选召回。原胜局的介入成本由 R28 的同阶段对照补齐。

## 将分数用于排序和取样

封存源码 `native_features.cpp` 第 225 行保存的是 `Clip(margins[c]-safetyMargin,-12,16)/16`，本试验的安全额外余量为 4 像素，预测窗口为 16 帧。分数略负意味着预测余量小于这 4 像素，预测余量为零对应归一化值 -0.25。使用后者作比较时，23 个已知可救回起点均保留至少一个胜出动作。16 帧输出仍经过采样和裁切，不能证明真实 32 帧路径不受击，也不能据此修改上线的安全规则。

首轮原生分支保留高余量、余量接近阈值及相同阶段的原策略。记录第一步后是否有合适的第二段、波次前后资源及实际结束。输出单列正余量阈值漏掉的胜出动作和原胜局回退。实际分支校验证实有用的候选才能作相对终局标签。当前复算只使用旧 16 帧编码，新的多段候选须以同起点原生结果核验。 [训练工单](WORK_ORDER_NORM_R28.md)

## 新一轮 576 维几何筛选覆盖

2026-12-04，研究端复算 v1706 的阶段 61、67、71 样本，共 92 个零 Bomb、可移动的训练起点。各起点的动态 Phi 短分支都在前 32 帧内出现致死受击。保持射击位，比较 18 种固定方向和聚焦组合的 16、32 帧几何评分与已存原生 96 帧标签。候选固定输入 32 帧后交还 Phi。以下「可避开」表示该原生分支 96 帧内没有致死受击；完整通关需另验。

| Boss 阶段 | 起点数 | 至少有一条可避开的起点数 | 要求两档几何均为正后仍有可避开动作 | 按两档最低分排序、只试首位成功 |
|---|---:|---:|---:|---:|
| 61 | 48 | 42 | 31 | 27 |
| 67 | 19 | 19 | 17 | 1 |
| 71 | 25 | 24 | 10 | 16 |

阶段 67 有 18/19 个起点的最高分并列，12 个起点的并列首位集合至少含一个安全动作，没有起点的首位集合全部安全。只试首位时以原动作表顺序处理并列。阶段 61 的一格或零格生命库存子集有 7 个起点，6 个存在可避开动作，要求两档为正后只剩 4 个。38911 在 118238 帧的教师实际动作 54（聚焦右下）通过原生 96 帧，32 帧几何分为负。 [短分支来源](../../../../../.tmp_v1706_expanded_6b_repair_examples_20261202/verification.json) · [教师真实执行和整局记录](RESEARCH_R28_BOSS_NATIVE_BRANCHES.md#已有低资源教师路线与标签缺口)

R28 的训练起点 40209 从 118804 帧的 8 个双正动作，收缩到 118836 帧的 2 个。后者的动作 18、54 都是双正，原策略当时恰好发送 54，原局在该阶段耗尽生命。另有动作 58、62 在两档几何中一正一负。只测试两档均正会遗漏这些候选。首轮可直接遍历两处起点的 18 种无 Bomb 方向与聚焦输入；短窗口用于选取有不同撤离方向的分段候选，同起点保留原样续跑和完整终局。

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
        z = z[(z[:, 0] > .5) & (z[:, 1] > .5)]
        if len(z) != 1 or state['state']['bombs_remaining'] != 0:
            continue
        phase = round(float(z[0, 8]) * 512)
        if phase not in (67, 71):
            continue
        assert state['recipe']['margin'] == 4 and state['recipe']['horizon'] == 16
        model = x[339:393].reshape(18, 3)
        win = np.asarray(label['scores'][::2], dtype=bool)
        rows.append(dict(root=seed, timing=timing, phase=phase, margin=model[:, 0], distance=model[:, 1], win=win))
print('origins',Counter((r['timing'],r['phase']) for r in rows))

summaries = defaultdict(Counter)
ids = np.arange(18)
for row in rows:
    margin, distance, win = (row[k] for k in ('margin','distance','win'))
    others = [r['win'] for r in rows if r['root'] != row['root']
              and r['phase'] == row['phase'] and r['timing'] == row['timing']]
    frequency = np.asarray(others).sum(axis=0)
    orders = {
        'margin': np.lexsort((ids, -margin)),
        'margin_aim_tie': np.lexsort((ids, distance, -margin)),
        'aim_among_positive': np.lexsort((ids, -margin, distance, margin <= 0)),
        'phase_frequency_fold': np.lexsort((ids, -frequency)),
    }
    for key in [(row['timing'], row['phase']), ('all', 0)]:
        s = summaries[key]
        s['origins'] += 1
        s['with_win'] += int(win.any())
        s['win_actions'] += int(win.sum())
        s['positive_win_actions'] += int(np.count_nonzero(win & (margin > 0)))
        s['with_positive_win'] += int((win & (margin > 0)).any())
        s['with_win_above_nominal_overlap'] += int((win & (margin > -.25)).any())
        s['at_least_one_max_margin_winner'] += int((win & (margin == margin.max())).any())
        s['all_18_tied'] += int(np.all(margin == margin[0]))
        s['max_tie_at_least_8'] += int(np.count_nonzero(margin == margin.max()) >= 8)
        for name, order in orders.items():
            for k in (1,3,5):
                s[f'{name}@{k}'] += int(win[order[:k]].any())
    if win.any() and not (win & (margin>0)).any():
        print('hard_filter_misses',row['root'],row['timing'],row['phase'],[int(k) for k in np.flatnonzero(win)],np.round(margin[win],3).tolist())
for key, counts in summaries.items():
    print(key,dict(counts))
'@ | python -
```

### v1706 筛选覆盖复算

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

source=Path('.tmp_v1706_expanded_6b_repair_examples_20261202')
proof=read(source/'verification.json')
plan=read(source/'plan.json')
data=source/'local_actions.npz'
assert proof['training_only'] and plan['training_only'] and plan['native_horizon_frames']==96
assert sha(data)==proof['data_sha256']=='4b9f69fabe13d489cc80558db727a06617a0615bce0ced07c205c21f809b6fee'
with np.load(data,allow_pickle=False) as items:
    x,seed,index,physical,fatal,teacher,stage=(items[k] for k in
        ('features','seed','source_index','physical_action','native_first_fatal_step','teacher_selected_action','stage'))
assert len(x)==proof['actual_origins']==308 and x.shape[1]==576 and np.all(stage==7)
assert set(seed)==set(plan['seeds'])==set(proof['seeds'])
assert np.all(x[:,3]==0) and np.all((x[:,8]>.5)|(x[:,11]>.5))
assert (physical[:,0]==-1).all() and (fatal[:,0]<16).all()
assert (physical[:,1::2]%2==0).all()
assert np.array_equal(physical[:,1::2]//4,np.broadcast_to(np.arange(18),(len(x),18)))
assert (fatal.max()<=49)
sub=np.rint(x[:,402]*512).astype(int)
short=x[:,339:393:3]
medium=x[:,522:576:3]
survives=fatal[:,1::2]==49

for wanted in (61,67,71):
    live=(sub==wanted)&(x[:,394]>.5)&(x[:,395]>.5)
    s,m,ok=short[live],medium[live],survives[live]
    print('phase',wanted,'origins',int(live.sum()),'roots',len(set(seed[live])),
          'origins_with_any_96f_safe',int(ok.any(1).sum()),'safe_arms',int(ok.sum()),'all_arms',len(s)*18)
    for key,allow in [('16 positive',s>0),('32 positive',m>0),('both positive',(s>0)&(m>0))]:
        rankok=ok&allow
        stats=(int(allow.sum()),int(rankok.sum()),int(rankok.any(1).sum()),int((ok.any(1)&~rankok.any(1)).sum()))
        print('  rule',key,'admitted/safe/safe_origin/no_safe_after_filter',stats)
    for key,g in [('16 top1',s),('32 top1',m),('both-min top1',np.minimum(s,m))]:
        # Ties keep the original action-table order for reproducibility.
        chosen=np.argmax(g,axis=1)
        print('  top',key, int(ok[np.arange(len(ok)),chosen].sum()))
    min_both=np.minimum(s,m)
    top_set=min_both==min_both.max(axis=1,keepdims=True)
    print('  top tier ties',int((top_set.sum(1)>1).sum()), 'has_a_safe_tied_first',int((ok&top_set).any(1).sum()),
          'all_top_tier_safe',int((ok|~top_set).all(1).sum()))
    ids=np.flatnonzero(live)
    known=(teacher[ids]>=0)&(teacher[ids]%2==0)
    ids=ids[known]
    moves=teacher[ids]//4
    observed_native=fatal[ids,((teacher[ids]//4)*2+1)]==49
    assert np.array_equal(physical[ids,((teacher[ids]//4)*2+1)],teacher[ids])
    positive=(short[ids,moves]>0)&(medium[ids,moves]>0)
    print('  actual_teacher_safe',int(observed_native.sum()), 'pass_both',int((observed_native&positive).sum()))
    early=live&(x[:,2]<=.25)
    print('  one_stock_or_less',int(early.sum()),'safe_origin',int((early&survives.any(1)).sum()),
          'safe_origin_after_dual',int((early&(survives&(short>0)&(medium>0)).any(1)).sum()))
for value in [(38911,118238),(38605,119216),(38911,121192),(38605,121470)]:
    sid,frame=value
    found=np.flatnonzero((seed==sid)&(index==frame//2))
    assert len(found)==1
    i=found[0]
    mid=teacher[i]//4
    print('teacher anchor',sid,frame,int(sub[i]),int(teacher[i]),'geometry', np.round([short[i,mid],medium[i,mid]],5).tolist(),
          'safe labels',physical[i,1::2][survives[i]].tolist(),
          'safe with dual',physical[i,1::2][survives[i]&(short[i]>0)&(medium[i]>0)].tolist())

root=Path('.tmp_v1920_state3_replication_training_cohort_20261202')
record=root/'Phi'/'campaign-40209'
ep=read(record/'episode.json')
archive=record/'trajectory.npz'
assert sha(archive)==ep['trajectory_sha256'] and read(root/'plan.json')['training_only']
with np.load(archive,allow_pickle=False) as q:
    for frame in (118804,118836):
        i=frame//2
        v=q['features'][i]
        assert q['frame'][i]==frame+2 and np.rint(v[402]*512)==61
        assert v[3]==v[2]==0.
        g=np.stack((v[339:393:3],v[522:576:3]),axis=1)
        table=np.arange(18)*4+int(q['action'][i])//2%2*2
        print('R28 geometry-only origin',frame,'actual action',int(q['action'][i]),
              'two positives',table[(g>0).all(1)].tolist(), 'mixed',table[((g>0).any(1))&~((g>0).all(1))].tolist(),
              'top min',table[np.argsort(-g.min(1),kind='stable')[:4]].tolist(),flush=True)
'@ | python -
```

