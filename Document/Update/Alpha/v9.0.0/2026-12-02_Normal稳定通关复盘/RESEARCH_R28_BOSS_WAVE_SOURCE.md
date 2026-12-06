# NORM-R28 · 6B 反复波次和发射前对照

2026-12-03，研究端在核验过的本地 Windows 原版 `th08.dat` 与封存引擎中，选择 Normal 6B 脚本 `ecldata7.ecl` 读取相关指令。再核对 402 组 6 条历史轨迹。以下是已复核的脚本机制和采样起点，效果仍需要训练端做同前缀原生实测。 [游戏数据及脚本身份](RESEARCH_R28_BOSS_DAMAGE_FLAGS.md)

## 阶段 67 的主波次周期

主子程序在第一轮相关指令处发射普通扇形，设置 140 刻度的辅助等待，并跳回同一轮指令。等待期间原生 ECL 上下文的该段计时暂停。主扇形的弹道计算使用自身发射方向。Boss 发射源随后调用场内随机移动，另有子发射器，因此试验仍需保留实际出发位置、已有弹束和退路。

在 40200、40213、40217 的同阶段轨迹中，分别验出 8、8、4 次辅助等待回置。首个可见回置时 Boss 计时为 183，之后逐次相隔 140 刻度。实际轨迹在此时记录主 ECL 计时 150、辅助计时 139。之前归纳的致死波次窗集中在 Boss 计时除 140 的余数 48–54，和重复计时关联。不同轮次的实际弹束仍由原生查询核对。 [致死时窗复核](RESEARCH_R28_BOSS_WAVE_REPLICATION.md)

## 阶段 71 的发射前换位

主子程序创建的子发射器使用上下文 72。该子程序在自身 ECL 计时 120 使用瞄准型环射。封存 `BulletManager.cpp` 第 137–141、690–706 行显示，这类发射在生成弹束时把当时玩家方位加到角度。已经发出的这批弹和随后生成的其它弹束按原生状态追踪。早期掉血风险关联还需逐帧事件和弹体证据确认。

以下三个起点仍未到子发射器计时 120。初始原生玩家均可移动、Bomb 为零。较早起点和子发射器首次达到 120 相隔 52 逻辑帧。记录中的 Boss 计时和子发射器计时分别独立。

| 种子 | 原局通关 | 发射前原生起点 | 决策行 | 首次观察到子发射器 120 的原生帧 | 同次 Boss 计时 |
|---:|---|---:|---:|---:|---:|
| 40203 | 否 | 125272 | 62636 | 125324 | 261 |
| 40210 | 否 | 121328 | 60664 | 121380 | 262 |
| 40231 | 是 | 124002 | 62001 | 124054 | 261 |

此前约在 Boss 计时 394–395 的撤离起点适合检验躲开已在场的弹束。新起点适合检验发射前预先换位。每个起点和原 Phi 匹配前缀及资源，记录第一次实际发射位置、角度变化、随后实际撤离、同阶段晚期死亡及完整终局。发射端用 `EVENTS` 标记新弹，再用 `HAZARDS` 的出生槽位、位置、速度和发射器附近匹配核验。当前只是脚本驱动的对照，不从某个受击直接反推是哪一发弹。 [首波后续失败记录](RESEARCH_R28_BOSS71_DURABLE_ESCAPE.md) · [更新后的工单](WORK_ORDER_NORM_R28.md)

## 现有观测跨训练组覆盖

扩大到两批 96 局。先用当前 522 维共有字段识别阶段 71 与可见子发射器 72。在子发射器首次进入 ECL 计时 64–72 时取观测，对齐首次看到它达到 120 的原生帧。此处取较早的观测范围，与上表预选的 52 帧对照点相差约 4 帧。

| 已存训练组 | 到达阶段 71 | 可提前看到且可移动 | 当时 Bomb 为零 | 该零 Bomb 子集的原胜局 |
|---|---:|---:|---:|---:|
| 364 组 | 49 | 49 | 10 | 6 |
| 402 组 | 24 | 24 | 5 | 3 |

73 条鉴别到的轨迹都提前 56 逻辑帧看见子发射器。每条当时可见 3 个发射器，见到的是排序后的固定观测槽。73 条在这 56 帧期间都保持原地。402 组的 5 条零 Bomb 轨迹在较早点均有左、右两侧的 16 帧与 32 帧几何余量为正的移动。该分数用于选取两侧候选，实际移动安全、发射角和后续终局用原生配对验证。

两批进入阶段 67 的 89 局都能从主 ECL 辅助计时看到回置。共 764 组相邻回置间隔，763 组的 Boss 时钟间隔为 140，1 组为 141。实测采样用主、辅助计时识别轮次，报告实际相位偏差。 [两批训练根的身份](RESEARCH_R28_BOSS_WAVE_REPLICATION.md)

## 冻结策略对阶段时钟的使用

2026-12-04，研究端重新核验两批轨迹和冻结 Phi 权重 `e11c5a46…`。以首次观察到子发射器到达 120 为对齐点，73/73 条轨迹从提前 56 帧到随后 64 帧均未发送方向键，其中 71 条在随后 128 帧内开始发送方向键。15 条在发射前采样时没有 Bomb，其中 9 条原局完整通关，因此维持原地仍应作为合法对照。402 组进入 71 的 24 局在发射前窗口执行的都是参考 Phi 动作，外层选项均为 0。

以阶段观测原值和将附加 128 维置零的副本分别调用冻结 Phi，2,117 条观测的动作分数和价值完全一致，重算的最大分动作逐条等于轨迹动作。当前编码能记录发射器计时，冻结 Phi 的输出对该块输入恒等。这里的时间基准是两帧步进观测，实际发射帧和出射角按原生事件核对。历史整局 PPO 已有相同配置下开放整个阶段块的对照，完整开发为 14/32，屏蔽组 26/32。下一轮把阶段信息用于局部路线选择，先用真实分支建立标签。 [冻结模型与历史对照](../NORMAL_STABILITY_2026_11_30.md#新结构开发2632与持续训练本机续行目标仍active)

## 原生脚本复核

从研究端仓库根目录运行。只读已登记资产。

```powershell
@'
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
import json

source = Path('.tmp_v1004_phase_release_20261130/source.tar.gz')
assert sha256(source.read_bytes()).hexdigest() == '86dd92c6739669621646931be0d9dff0eba7145778a1566353b885d088756f27'
path = Path('third_party/th08/build/play/th08.dat')
registered = json.loads(Path('Document/Update/Alpha/v4.1.0/evidence/WP00/assets.json').read_text(encoding='utf-8'))
asset = next(a for a in registered['assets'] if a['id'] == 'game_data_th08')
blob = path.read_bytes()
assert len(blob) == asset['size_bytes'] and sha256(blob).hexdigest() == asset['sha256']
assert blob[:4] == b'PBGZ'

def decode_block(data, key, increment, chunk, budget):
    remainder = len(data) % chunk
    tail = (remainder if remainder < chunk // 4 else 0) + (len(data) & 1)
    limit = len(data) - tail
    decoded = bytearray(data)
    start = 0
    while start < limit and budget > 0:
        span = min(chunk, limit - start)
        target = [*range(span-1,-1,-2), *range(span-2,-1,-2)]
        for j, i in enumerate(target):
            decoded[start+i] = data[start+j] ^ key
            key = (key + increment) & 255
        start += span
        budget -= span
    return bytes(decoded)

def unpack_lzss(data, expected):
    bit = 0
    def pull(bits):
        nonlocal bit
        assert bit + bits <= len(data) * 8
        value = 0
        for _ in range(bits):
            value = (value << 1) | ((data[bit//8] >> (7-bit%8)) & 1)
            bit += 1
        return value
    head = 1
    window = bytearray(8192)
    out = bytearray()
    while len(out) < expected:
        if pull(1):
            values = [pull(8)]
        else:
            match = pull(13)
            if match == 0:
                break
            count = pull(4) + 3
            values = (window[(match + i) & 8191] for i in range(count))
        for value in values:
            out.append(value)
            window[head] = value
            head = (head + 1) & 8191
    assert len(out) == expected
    return bytes(out)

a, b, c = unpack_from('<III', decode_block(blob[4:16],0x1b,0x37,12,0x400))
count, offset, size = a-123456,b-345678,c-567891
assert 1 <= count <= 2000 and 16 <= offset < len(blob) and 12*count <= size <= 128*count
table = unpack_lzss(decode_block(blob[offset:],0x3e,0x9b,0x80,0x400),size)
entries = []
index = 0
for _ in range(count):
    end = table.index(0,index)
    name = table[index:end]
    start,n,_ = unpack_from('<III',table,end+1)
    entries.append((name,start,n))
    index = end+13
assert index <= len(table) and not any(table[index:])
assert all(16 <= entry[1] < offset for entry in entries)
assert all(left[1] < right[1] for left, right in zip(entries, entries[1:]))
entries.append((b'',offset,0))
params = [
 (0x5d,0x1b,0x37,0x0040,0x2800),(0x74,0x51,0xe9,0x0040,0x3000),
 (0x71,0xc1,0x51,0x1400,0x2000),(0x8a,0x03,0x19,0x1400,0x7800),
 (0x95,0xab,0xcd,0x0200,0x1000),(0xb7,0x12,0x34,0x0400,0x2800),
 (0x9d,0x35,0x97,0x0080,0x2800),(0xaa,0x99,0x37,0x0400,0x1000)
]

def find(name):
    i = next(i for i, (n,_,_) in enumerate(entries) if n == name)
    _, start, expected = entries[i]
    raw = unpack_lzss(blob[start:entries[i+1][1]],expected)
    if raw[:3] == b'edz':
        options = [(k,b,c,d) for i,(sig,k,b,c,d) in enumerate(params) if raw[3] == ((sig-i*16-16)&255)]
        assert len(options) == 1
        raw = decode_block(raw[4:],*options[0])
    return raw


raw = find(b'ecldata7.ecl')
assert sha256(raw).hexdigest() == '20b35dca3820438f0b90ae44e3362a7af27d2fc1ac7ae5888c477dc1c89a3734'
version, n, timeline = unpack_from('<Ihh', raw, 0)
subs = unpack_from(f'<{n}I',raw,0x48)
timeline_offsets=unpack_from('<16I',raw,8)
def instructions(sub):
    start = subs[sub]
    stop = min(i for i in (*subs,*timeline_offsets,len(raw)) if i > start)
    at = start
    while at+12 <= stop:
        time,op,size,_,difficulty,flags = unpack_from('<ihhBBH',raw,at)
        if size <= 0:
            break
        assert 12 <= size <= stop-at
        args = unpack_from(f'<{(size-12)//4}i',raw,at+12)
        yield time,op,difficulty,flags,args,at-start
        at += size

boss67 = list(instructions(67))
assert any(t==150 and op==97 and f==0 for t,op,dif,f,args,offset in boss67)
assert any(t==150 and op==2 and dif&2 and f==0 and args==(140,) for t,op,dif,f,args,offset in boss67)
jump = next((off+args[1] for t,op,dif,f,args,off in boss67 if t==150 and op==4 and args[0]==150))
assert any(t==150 and op==91 and off==jump for t,op,dif,f,args,off in boss67)
assert any(t==110 and op==91 and args[0]==72 for t,op,dif,f,args,off in instructions(71))
assert any(t==120 and op==98 for t,op,dif,f,args,off in instructions(72))
print('phase 67: 140-tick repeat confirmed; phase 71: helper 72 has aimed emission at local tick 120')
'@ | python -
```

## 两批覆盖复核

从研究端仓库根目录运行。最后参数用 `364` 或 `402`。

```powershell
@'
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import torch

from touhou_rl.v400.gym.actions import DIRECTION_MASK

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
checkpoint = Path('.tmp_v1008_phase_feature_training_20261130/masked/policy.ts')
assert sha256(checkpoint.read_bytes()).hexdigest() == plan['reference_sha256']
torch.set_num_threads(1)
actor = torch.jit.load(str(checkpoint), map_location='cpu').eval()
assert not actor.use_phase_features
registered = plan['training_roots'] if cohort == '364' else plan['seeds']
assert set(registered) == set(roots) == {r['seed'] for r in manifest[key]}
assert len(manifest[key]) == len(roots) and (manifest['usable'] if cohort == '364' else plan['training_only'])
print('source',cohort,sha256((root / manifest_name).read_bytes()).hexdigest())


totals = Counter()
lead_values, clocks, active_width, phase67_gaps = [], [], [], []
for row in manifest[key]:
    seed = row['seed']
    folder = root / subdir / f'campaign-{seed}'
    record_file = folder / 'episode.json'
    episode = read(record_file)
    if cohort == '364':
        assert episode == row
    else:
        assert sha256(record_file.read_bytes()).hexdigest() == row['record_sha256']
    q_file = folder / 'trajectory.npz'
    assert sha256(q_file.read_bytes()).hexdigest() == row['trajectory_sha256'] == episode['trajectory_sha256']
    assert episode['checkpoint_sha256'] == expected and episode['warm_prefix'] is None
    native = episode['final_native_status']
    assert native['practice'] == native['retries'] == 0
    with np.load(q_file, allow_pickle=False) as q:
        keep = q['stage'] == 7
        x, frame, death = (q[k][keep] for k in ('features', 'frame', 'native_deaths_delta'))
        action, mask = (q[k][keep] for k in ('action', 'mask'))
        if cohort == '402':
            reference_action, option = (q[k][keep] for k in ('reference_action', 'option'))
    assert len(frame) > 0 and np.all(np.diff(frame)==2)
    p = x[:,394:490].reshape(-1,4,24)
    active = p[:,:,0]>.5
    sub = np.rint(p[:,:,8]*512).astype(int)
    time = np.rint(p[:,:,6]*3600).astype(int)
    clock = np.rint(p[:,0,5]*3600).astype(int)
    sec = np.rint(p[:,0,7]*3600).astype(int)
    primary = (p[:,0,0]>.5) & (p[:,0,1]>.5)
    phase67 = primary & (sub[:,0]==67)
    if phase67.any():
        totals['reached_67'] += 1
        pulse = np.flatnonzero(phase67[:-1] & phase67[1:] & (np.diff(sec)>100))+1
        totals['with_67_pulse'] += len(pulse)>0
        phase67_gaps.extend(np.diff(clock[pulse]).tolist())
    phase71 = primary & (sub[:,0]==71)
    if not phase71.any():
        continue
    totals['reached_71'] += 1
    has_helper = active & (sub==72)
    visible_last = phase71 & (clock>=266)
    pre = np.flatnonzero(phase71 & ((time>=64)&(time<=72)&has_helper).any(axis=1))
    emit = np.flatnonzero(phase71 & ((time>=120)&has_helper).any(axis=1))
    totals['still_phase71_at_266'] += bool(visible_last.any())
    totals['saw_pre_emit'] += bool(len(pre))
    totals['saw_helper_age120'] += bool(len(emit))
    if not len(pre):
        totals['no_pre_emit_but_past_266'] += bool(visible_last.any())
        continue
    i = pre[0]
    hit_zero = x[i,3]==0
    mobile = x[i,8]>.5 or x[i,11]>.5
    totals['pre_mobile'] += mobile
    totals['pre_mobile_zero_bomb'] += mobile and hit_zero
    if mobile and hit_zero:
        totals['pre_mobile_zero_bomb_original_clear'] += episode['normal_cleared']
        if x.shape[1] == 576:
            m = (x[i,339:393:3]>0)&(x[i,522:576:3]>0)
            left = m[[6,7,8,15,16,17]].any()
            right = m[[2,3,4,11,12,13]].any()
            totals['mid_horizon_both_sides_positive'] += left and right
            totals['mid_horizon_either_side_positive'] += left or right
    if not len(emit):
        continue
    j = emit[0]
    assert j>i
    lead_values.append(int(frame[j]-frame[i]))
    clocks.append(int(clock[j]))
    active_width.append(int(has_helper[i].sum()))
    displacement = np.max(np.linalg.norm((x[i:j+1,:2]-x[i,:2])*[384,448],axis=1))
    totals['pre_to_emit_comparables'] += 1
    totals['no_player_displacement'] += displacement == 0
    totals['death_before_emit'] += bool(death[i:j].any())
    assert frame[j] - frame[i] == 56
    directions = (mask & DIRECTION_MASK) != 0
    for span in (64, 128):
        end = j + span // 2
        assert end < len(x) and phase71[i:end+1].all()
        totals[f'direction_pre56_through_post{span}'] += directions[i:end].any()
    if cohort == '402':
        assert np.array_equal(reference_action[i:j+1], action[i:j+1])
        assert (option[i:j+1] == 0).all()
        totals['reference_and_defer_window'] += 1
    native = torch.from_numpy(x[i:j+1, :522].copy())
    erased = native.clone()
    erased[:, 394:] = 0
    with torch.inference_mode():
        action_scores, value = actor(native)
        erased_scores, erased_value = actor(erased)
    assert torch.equal(action_scores, erased_scores) and torch.equal(value, erased_value)
    assert np.array_equal(action_scores.argmax(-1).numpy(), action[i:j+1])
    totals['actor_rows_equal'] += len(native)
print('summary',cohort,{k:int(v) for k,v in totals.items()})
print('pulse67_gaps',dict(sorted(Counter(phase67_gaps).items())))
print('phase71_leads',dict(sorted(Counter(lead_values).items())))
print('phase71_emit_clock',dict(sorted(Counter(clocks).items())))
print('phase71_visible_emitters',dict(sorted(Counter(active_width).items())))

'@ | python - 402
```


## 既有轨迹复核

```powershell
@'
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

root = Path('.tmp_v1920_state3_replication_training_cohort_20261202')
manifest = json.loads((root/'verification.json').read_text(encoding='utf-8'))
rows = {r['seed']:r for r in manifest['rows']}
for seed in (40200,40203,40210,40213,40217,40231):
    path = root / 'Phi' / f'campaign-{seed}'
    ep_file = path / 'episode.json'
    episode = json.loads(ep_file.read_text(encoding='utf-8'))
    q_file = path / 'trajectory.npz'
    assert sha256(ep_file.read_bytes()).hexdigest() == rows[seed]['record_sha256']
    assert sha256(q_file.read_bytes()).hexdigest() == episode['trajectory_sha256'] == rows[seed]['trajectory_sha256']
    with np.load(q_file, allow_pickle=False) as q:
        choose = q['stage']==7
        index = np.flatnonzero(choose)
        x, frame = q['features'][choose], q['frame'][choose]-2
    phases = x[:,394:490].reshape(-1,4,24)
    sub = np.rint(phases[:,:,8]*512).astype(int)
    clock = np.rint(phases[:,:,5]*3600).astype(int)
    ecl = np.rint(phases[:,:,6]*3600).astype(int)
    secondary = np.rint(phases[:,:,7]*3600).astype(int)
    is_boss = (phases[:,:,0]>.5) & (phases[:,:,1]>.5)
    assert np.all(is_boss.argmax(1)==0)
    if seed in (40200,40213,40217):
        starts = np.flatnonzero((sub[1:,0]==67)&(sub[:-1,0]==67)&(np.diff(secondary[:,0])>100))+1
        assert len(starts)>=4 and np.all(np.diff(clock[starts,0])==140)
        assert (ecl[starts,0]==150).all() and (secondary[starts,0]==139).all()
        print('67',seed,clock[starts,0].tolist(),len(starts))
    else:
        phase71 = is_boss[:,0] & (sub[:,0]==71)
        emitters = (phases[:,:,0]>.5) & (sub==72)
        reached = phase71 & ((ecl>=120) & emitters).any(axis=1)
        i = np.flatnonzero(phase71 & (clock[:,0]>=209))[0]
        first = np.flatnonzero(reached)[0]
        assert first>i and 259<=clock[first,0]<=264
        assert x[i,8]==1 and x[i,3]==0 and episode['normal_cleared']==rows[seed]['normal_cleared']
        assert (emitters[i]&(ecl[i]<120)).any()
        print('71',seed,'pre_emit',int(frame[i]),int(index[i]),int(clock[i,0]),
              'age120',int(frame[first]),int(clock[first,0]),'lead',int(frame[first]-frame[i]),'original_clear',episode['normal_cleared'])
'@ | python -
```

