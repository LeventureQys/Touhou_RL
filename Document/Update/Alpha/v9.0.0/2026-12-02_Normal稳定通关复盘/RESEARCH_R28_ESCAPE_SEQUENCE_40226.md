# NORM-R28 · 40226 受击前真实输入与多段撤离复验

2026-12-02，研究端离线复算 40226 演示的实际动作。轨迹和模型身份见 [NORM-R28](WORK_ORDER_NORM_R28.md)。状态、资源和受击对齐见 [零 Bomb 撤离窗口](RESEARCH_R28_ESCAPE_40226.md)。

## 已记录路径

每个起点取受击决策前的 16 次两帧决策。首行记录的观测来自其动作执行前，故原生分支起点为该行帧号减 2。方向和聚焦由 `action // 4` 解码，射击与 Bomb 在动作编号的余数中。下表的“方向变化”含静止、起步等方向编号变化，“输入差异”按原始物理掩码计数。 [动作映射](../../../../../tools/rl/v904_logic_learning.py#L44) · [方向和聚焦编码](../../../../../touhou_rl/v400/teacher/motion.py#L33)

| 原生起点帧 | 受击决策行帧 | 实际移动编号和连续决策数 | 方向变化 | 聚焦变化 | 前 8 帧与首输入不同的决策 | 全 32 帧与首输入不同的决策 |
|---:|---:|---|---:|---:|---:|---:|
| 105304 | 105338 | 3×11, 2×1, 8×1, 2×1, 16×1, 7×1 | 4 | 2 | 2/4 | 7/16 |
| 113934 | 113968 | 13×6, 11×1, 15×9 | 2 | 0 | 0/4 | 10/16 |
| 120330 | 120364 | 13×1, 4×8, 9×1, 13×1, 12×5 | 3 | 2 | 3/4 | 14/16 |

其中第一和第三次已在最初 8 帧改变物理输入。原策略能换向，待检验的是更早保留后续出口能否减少受击。三段预录输入均来自零 Bomb；这次复算只读取已发生的动作。

## 可复用的原生复验入口

- `v1508.restore` 通过自然开局、实际掩码和目标关入口校验恢复已有起点，限定原生 stage ID 4、5、7。它核对入口和分支的 576 维观测、原生状态及冷却。`v1509.audit` 可在新实例完整重放，但重建规则只覆盖首 4 次决策强制一个动作，窗口内的记忆固定为 `[4, 3, 2, 1]`。多段臂应在新入口重建实际段表。 [起点恢复](../../../../../tools/rl/v1508_early_stage_paired_endings.py#L39) · [独立后缀校验](../../../../../tools/rl/v1509_early_stage_paired_audit.py#L76)
- `v1110` 已支持从第一次干预后仍失败的真实轨迹继续追加干预。它按第二次受击与前一次干预间隔选样，适于复用源轨迹和私有分支核验方法。R28 的主要对照在同一原生起点展开，各臂使用同一干预窗口。 [两次干预教师](../../../../../tools/rl/v1110_two_step_fork_teacher.py#L20)
- `LogicEnv.sequence` 接受逐帧物理掩码，返回引擎实际推进的帧数、逐帧哈希和终止标志。可独立核验窗口内掩码对应的原生演化。同步从自然开局恢复后，另用 `fast_step` 校验逐决策观测、策略动作和完整结束状态。 [逐帧重放](../../../../../touhou_rl/training_arena/logic.py#L249) · [哈希对照范例](../../../../../tools/rl/v984_fast_replay.py#L50)

先登记 32 帧控制窗口、候选段表生成规则和共同的射击、Bomb 控制。对照保留冻结 Phi 自由动作、固定一个移动候选 32 帧、两至三段等总长移动候选 32 帧。按每段的移动编号与决策数重建动作和原生掩码，在下一决策恢复同一冻结策略。基准臂匹配已记录后缀。各干预臂与基准的起点帧、原生哈希及资源逐项相等。每臂单独记录逐帧输入、实际帧号、原生哈希及终局。独立实例以相同自然前缀重放候选窗口并核对哈希，同时从窗口前恢复有记忆的控制规则后重新走到终局。将提前脱离、死亡、实际 Bomb 使用和完整通关分别列出。

## 相同方向的原生执行时长对照

2026-12-04，研究端复核 v1709 的 81 个真实 6B 起点。各起点的三臂首个物理动作完全相同。三臂分别每两帧重算 Phi、固定该动作 8 帧后交给 Phi、固定 32 帧后交给 Phi。匹配 v1706 的原生短期标签、动作序列 SHA、起始观测和阶段。起点来自已有训练根的实际教师轨迹。以下统计 96 帧内未出现致死受击的分支。 [短期原生分支清单](../../../../../.tmp_v1709_native_hold_duration_audit_20261202/verification.json)

| 阶段 | 起点数 | 固定 8 帧 | 固定 32 帧 | 仅固定 32 帧避开 |
|---|---:|---:|---:|---:|
| 61 | 16 | 3 | 14 | 11 |
| 67 | 4 | 1 | 4 | 3 |
| 71 | 3 | 0 | 3 | 3 |
| 全部 6B 采样 | 81 | 14 | 57 | 45 |

81 个起点里还有 2 处仅固定 8 帧能避开。阶段 61 下有 14 处两臂实际路径不同，首个分歧在起点后 8–24 帧。只试第 8 帧立即换向，可能省略原本需要继续保持一段时间的动作。38911 在 118534 帧处于 61，只有一格生命库存、零 Bomb，固定 8 帧和 32 帧从相同向下聚焦动作开始，8 帧后实际分歧，只有 32 帧臂避开 96 帧内致死受击。

另复核了同一冻结策略改变动作时长的完整 8 局配对，8 帧版 3/8、32 帧版 2/8，没有新增胜局。唯一回退 38902 的首个分歧出现在阶段 27、114596 帧，恰好在起始固定动作 8 帧后。其后 96 帧，8 帧版死亡 0，32 帧版死亡 1。该对照使用不同的全局固定时长规则，多次改变实际输入，单次改动对最终胜负的作用仍需同起点原生配对。 [同权重整局时长配对](../../../../../.tmp_v1712_paired_fixed32_training_paths_20261202/verification.json)

R28 同一方向的基线保留固定 8 帧和 32 帧，从同一起点推进到完整终局。分段臂仍统一总长 32 帧，重点比较第一次切换在 8、16、24 帧的候选，使换向时间与方向可独立比较。保留原始自由动作对照和原胜局保护。

## 复算命令

在研究端仓库根目录运行。以原生掩码的方向位计数，聚焦位独立计数。

```powershell
@'
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import numpy as np

path = Path('.tmp_normal_model_demo_20261202/run/campaign-40226/trajectory.npz')
assert sha256(path.read_bytes()).hexdigest() == 'fc54c261d63ffef52fdbdd3004a828e8674d52fde5523529537c3202a7b35ead'
with np.load(path, allow_pickle=False) as d:
    for start, hit in [(105306, 105338), (113936, 113968), (120332, 120364)]:
        i = np.flatnonzero(d['frame'] == start).item()
        window = slice(i, i + 16)
        a, masks, frames = d['action'][window], d['mask'][window], d['frame'][window]
        assert np.array_equal(frames, np.arange(start, hit, 2))
        assert (d['stage'][window] == 7).all() and (d['features'][window, 3] == 0).all()
        moves = a // 4
        turns = int(np.count_nonzero(np.diff(masks & 0xf0)))
        focus_changes = int(np.count_nonzero(np.diff(masks & 4)))
        first_four = int(np.count_nonzero(masks[:4] != masks[0]))
        all_sixteen = int(np.count_nonzero(masks != masks[0]))
        segments = [(int(move), len(list(group))) for move, group in groupby(moves)]
        print(start - 2, start, hit, segments, turns, focus_changes, first_four, all_sixteen)
'@ | python -
```

### 原生执行时长复算

```powershell
@'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def digest(p): return sha256(p.read_bytes()).hexdigest()

root=Path('.tmp_v1709_native_hold_duration_audit_20261202')
audit=read(root/'verification.json')
plan=read(root/'plan.json')
source=Path('.tmp_v1706_expanded_6b_repair_examples_20261202')/'local_actions.npz'
assert audit['training_only'] and plan['training_only'] and plan['real_horizon_frames']==96
assert plan['hold_frames']==[8,32] and digest(source)==plan['source_label_sha256']
with np.load(source,allow_pickle=False) as q:
    targets={(int(s),int(i)):(x,act,a,scores) for s,i,x,act,a,scores in zip(q['seed'],q['source_index'],
        q['features'],q['teacher_selected_action'],q['physical_action'],q['native_first_fatal_step'])}
counts={}
distinct={}
for row in audit['rows']:
    seed,i=row['seed'],row['source_index']
    path=root/f'seed-{seed}'/f'index-{i}'
    assert read(path/'verification.json')==row and digest(path/'native_paths.npz')==row['path_sha256']
    with np.load(path/'native_paths.npz',allow_pickle=False) as q:
        x,d,a,b=(q[k] for k in ('features','defer','hold8','hold32'))
    native,move,actions,scores=targets[seed,i]
    assert x.shape==(522,) and np.array_equal(x,native[:522]) and x[3]==0 and move%2==0
    assert d[0]==a[0]==b[0]==move and len(d)==len(a)==len(b)==48
    assert np.all(a[:4]==move) and np.all(b[:16]==move)
    assert row['hold8_differs_from_dynamic']==bool(np.any(a!=d))
    horizons=[int(row[k]) for k in ('defer_first_fatal_decision','hold8_first_fatal_decision','hold32_first_fatal_decision')]
    assert horizons[0]==scores[0] and horizons[2]==scores[np.where(actions==move)[0][0]] and horizons[0]<16
    phase=x[394:490].reshape(4,24)
    boss=(phase[:,0]>.5)&(phase[:,1]>.5)
    n=int(np.rint(phase[boss][0,8]*512)) if boss.sum()==1 else -1
    i8=np.flatnonzero(a!=b)
    assert not len(i8) or i8[0]>=4
    for key in (n,'overall'):
        c=counts.setdefault(key,Counter())
        c['origins']+=1
        c['low_stock']+=x[2]<=.25
        for label,t in [('hold8',horizons[1]),('hold32',horizons[2])]:
            c[label+'_avoid32']+=t>=16
            c[label+'_avoid96']+=t==49
        c['only8_avoid96']+=horizons[1]==49 and horizons[2]!=49
        c['only32_avoid96']+=horizons[2]==49 and horizons[1]!=49
        c['same_actions']+=not len(i8)
        if len(i8):
            distinct.setdefault(key,[]).append(2*int(i8[0]))
    if n in (61,67,71) and (horizons[1]==49)!=(horizons[2]==49):
        print('opposite_96',n,seed,2*i,int(np.rint(phase[boss][0,5]*3600)),int(move),horizons,'life_bomb',x[2:4].tolist(),
              'action_diff_at',int(i8[0])*2 if len(i8) else None,flush=True)
total=counts['overall']
assert total['origins']==audit['actual_origins']==81 and total['hold8_avoid32']==audit['hold8_short_rescues']==15
assert total['hold32_avoid32']==audit['hold32_short_rescues']==74
for n in (61,67,71,'overall'):
    print('phase',n,dict(counts.get(n,{})),'diff_time',dict(sorted(Counter(distinct.get(n,[])).items())),flush=True)
'@ | python -
```

### 同权重整局配对的首个输入分歧

```powershell
@'
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return sha256(p.read_bytes()).hexdigest()

old=Path('.tmp_v1710_fixed_action_training_paths_20261202')
new=Path('.tmp_v1712_paired_fixed32_training_paths_20261202')
reports=[read(r/'verification.json') for r in (old,new)]
plans=[read(r/'plan.json') for r in (old,new)]
assert plans[0]['checkpoint_sha256']==plans[1]['checkpoint_sha256']
assert plans[1]['paired_8_frame_proof_sha256']==sha(old/'verification.json')
assert all(r['training_only'] and r['actual_full_native_replays']==8 for r in reports)
assert [r['student_clears'] for r in reports]==[3,2]
assert not reports[1]['rescues_vs_8_frames'] and reports[1]['regressions_vs_8_frames']==[38902]
for root,report in zip((old,new),reports):
    row=next(r for r in report['rows'] if r['seed']==38902)
    path=Path(row['source'])
    ep=read(path/'episode.json')
    assert sha(path/'episode.json')==row['source_record_sha256']
    assert sha(path/'trajectory.npz')==row['trajectory_sha256']==ep['trajectory_sha256']
    assert ep['natural_start'] and ep['warm_prefix'] is None and ep['visited_stages']==[0,1,2,4,5,7]
    assert ep['checkpoint_sha256']==plans[0]['checkpoint_sha256']
    final=ep['final_native_status']
    assert final['practice']==final['retries']==0
    assert ep['normal_cleared']==row['native_clear']==bool(final['cleared']==1 and final['supervisor']==9)
    with np.load(path/'trajectory.npz',allow_pickle=False) as t:
        p={k:t[k] for k in ('frame','mask','action','features','option','option_decision','remaining_before',
                            'native_deaths_delta','native_bombs_spent','stage')}
    if root==old:
        base=p
    else:
        longer=p
i=int(np.flatnonzero(base['mask'][:min(len(base['mask']),len(longer['mask']))]!=longer['mask'][:min(len(base['mask']),len(longer['mask']))])[0])
assert np.array_equal(base['features'][:i+1],longer['features'][:i+1])
assert base['stage'][i]==longer['stage'][i]==7
x=base['features'][i]
phase=x[394:490].reshape(4,24)
stable=(phase[:,0]>.5)&(phase[:,1]>.5)
previous=np.flatnonzero((longer['option'][:i+1]>0)&(longer['option_decision'][:i+1]>0))[-1]
print('38902', 'first_divergence',2*i,'phase',int(np.rint(phase[stable][0,8]*512)) if stable.sum()==1 else None,
      'boss_clock',int(np.rint(phase[stable][0,5]*3600)) if stable.sum()==1 else None,
      'commitment_origin',2*int(previous),
      'initial_action',int(base['action'][previous]), 'at_divergence',int(base['action'][i]),int(longer['action'][i]),
      'same_next96_sums',[(int(a['native_deaths_delta'][i:i+48].sum()),int(a['native_bombs_spent'][i:i+48].sum())) for a in (base,longer)],
      flush=True)
'@ | python -
```
