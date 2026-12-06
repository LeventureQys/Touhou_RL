# NORM-R28 · 捡 P 对火力档位的作用

2026-12-03，研究端只读核对本地 Windows 游戏数据及历史 96 局的 P 轨迹。游戏数据 `th08.dat` SHA-256 为 `9d7edf43b8ddd347cbb641836f6b5050745dd936f688daebbf9382ca557043bb`，等于项目的 Windows 原版数据登记。仅在内存解析 team 0 的两个原生弹种头和档位表。 [原版游戏数据登记](../../../../../Document/Update/Alpha/v4.1.0/evidence/WP00/assets.json#L193)

## 原生弹种档位

封存 `Player.cpp` 中，team 0 对应普通 `ply00a.sht` 和聚焦 `ply00as.sht`。两份弹种文件的选择边界相同。运行时从首个射击表项向后寻找，当前 P 达到此项边界即使用下一项。

| 普通和聚焦的有效 P 区间 |
|---|
| 0–7、8–23、24–47、48–79、80–127、128 |

两表的 `pointItemValueLine` 均为原生纵坐标 128。进入自动回收的判断来自 `ItemManager.cpp`，使用严格小于该坐标并结合实际聚焦、P 等状态。该数值对应本次核验的本地游戏数据，训练端先核对运行资产 SHA 或记录实际弹种读数。 [物品回收条件](RESEARCH_R28_POWER_40226.md)

从 112 P 捡到 120 P，或只捡完本次死亡掉落的 12 P 达到 124，都会沿用 80–127 档。收回的 P 可以保留资源、接近 128 及其回收条件，也可能缓冲一次后续掉 P。普通与聚焦的弹道、站位和原生可伤性仍各自影响 Boss 输出。

## 重生保护期实际跨档

按已复核的 285 次可恢复死亡窗口，比较首次可移动保护状态的 P 与保护期最高 P。另比较将各自的 P 减 16 后所处档位，作为后续非终局死亡的火力缓冲指标。后者是按原生扣 P 规则复算的参照。

| 训练组 | 可恢复窗口 | 起点 P 为 80–127 | 保护期内跨档 | 增加至少 8 P 且仍在原档 | 按再掉 16 P 复算时保持更高档 |
|---|---:|---:|---:|---:|---:|
| 364 | 193 | 190 | 0 | 30 | 4 |
| 402 | 92 | 91 | 1 | 20 | 4 |
| 合计 | 285 | 281 | 1 | 50 | 8 |

40216 在原生帧 125698 以 79 P 进入重生保护期，期内达到 97 P，并自然通关。18 P 增量超过本次死亡掉落的 12 P 总值，原记录可用于验证原生道具标识和来源归因。从保护期开始到下一次死亡或终局，32 个窗口曾达到更高档，含保护期内的 1 个跨档窗口。 [保护期与死亡掉落口径](RESEARCH_R28_POWER_RESPAWN_96.md)

R28 继续保留 112 P 起点测主动拾取，回执同时记录拾取量、实际射击档位、P 储备与完整通关。输出收益配对中，优先报告跨过 80 或 128 的样本和同档补 P 的原生对照。40216 是已有训练根的同类对照，可在训练端核验该帧及实际道具。 [更新后的训练工单](WORK_ORDER_NORM_R28.md)

## 复算弹种表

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
print('archive',asset['sha256'],len(blob))
for wanted in (b'ply00a.sht', b'ply00as.sht'):
    i = next(i for i,(name,start,n) in enumerate(entries) if name == wanted)
    _, start, n = entries[i]
    data = unpack_lzss(blob[start:entries[i+1][1]],n)
    if data[:3] == bytes((0x65,0x64,0x7a)):
        options = [(k,b,c,d) for i,(sig,k,b,c,d) in enumerate(params) if data[3] == (sig-i*16-16)&255]
        assert len(options) == 1
        data = decode_block(data[4:],*options[0])
    n = unpack_from('<H',data,2)[0]
    assert 2 <= n <= 32
    rows = [unpack_from('<Ii',data,0x38 + 8*i) for i in range(n)]
    assert all(0x38+8*n <= off < len(data) for off, _ in rows)
    print(wanted.decode(),sha256(data).hexdigest(),'line',unpack_from('<f',data,0x1c)[0],
          'rules', [r[1] for r in rows])
'@ | python -
```

## 复算火力档位统计

在研究端仓库根目录运行。最后参数用 `364` 或 `402`。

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

thresholds = np.array([8,24,48,80,128])
def tier(power):
    return int(np.searchsorted(thresholds, power, side='right'))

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
        before = int(power[begin])
        after = int(power[begin:end+1].max())
        peak = int(power[begin:cutoff+1].max())
        if before < 80:
            print('below80',seed,int(observed[begin]),before,after,peak,row['normal_cleared'])
        rollup['start80to127'] += 80 <= before < 128
        rollup['start_below80'] += before < 80
        rollup['cross_tier_protected'] += tier(after) > tier(before)
        rollup['cross_tier_protected_from_below80'] += before < 80 and tier(after) > tier(before)
        rollup['cross_tier_before_next_death'] += tier(peak) > tier(before)
        rollup['protect_plus8_same_tier'] += (after-before >= 8) and tier(after) == tier(before)
        rollup['preserve_tier_after_hypothetical_next_loss'] += tier(max(0,after-16)) > tier(max(0,before-16))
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

'@ | python - 402
```

