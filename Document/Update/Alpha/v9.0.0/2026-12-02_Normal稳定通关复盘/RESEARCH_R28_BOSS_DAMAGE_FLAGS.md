# NORM-R28 · 6B 脚本可伤标志与减伤窗口

2026-12-03，研究端只读登记的本地 Windows `th08.dat` 和训练线同版本的封存引擎源码。在内存核对 Normal 6B 使用的 `ecldata7.ecl`，仅读取相关可伤和减伤指令。两种输入资产的 SHA 在下方命令核对。6B 主线由 `EnemyManager.cpp` 非练习入口按照 `Background.cpp` 的关卡表选取；原生 stage ID 7 对应 `ecldata7.ecl`。 [游戏数据身份](RESEARCH_R28_POWER_SHOT_TIERS.md)

## 原生伤害状态

| ECL 主子程序 | 相关脚本行为 |
|---|---|
| 26 | 起始关闭接受伤害和可扣血位，另设置 60 刻度减伤 |
| 27 | 起始恢复接受伤害和可扣血位，另设置 120 刻度减伤 |
| 34 | 起始开启接受伤害和可扣血位，另设置 420 刻度减伤 |
| 67 | 起始关闭可扣血位，ECL 计时 90 重新开启，并设置 240 刻度减伤 |
| 71 | 起始关闭可扣血位，ECL 计时 90 重新开启，并设置 2,400 刻度减伤 |

封存 `EclRunLow.inl` 第 692–729 行定义相关位的启停，`EclManager.hpp` 第 508–518 行定义脚本选择位。`EnemyManagerUpdate.cpp` 第 392–401、665–668 行中，Boss 的减伤计时大于零时，扣血前的伤害按整数除以 9。计时在更新中单独递减。脚本计时、Boss 显示计时和这项实际剩余减伤计时须分别解释。

## 与轨迹及实验衔接

在经过 SHA 核对的基准 40226 中，26 首次和最后一次带可见单 Boss 的状态记录，原生帧为 106536 和 110144，两处及中间记录的生命均为 60,000。27 从原生帧 110146 开始，Boss 生命为 18,000，原生帧 110156 对应的两帧决策出现第一处 7 HP 净下降。脚本旗标机制与 96 局历史输出观测相符。 [历史输出统计](RESEARCH_R28_BOSS_OUTPUT_96.md)

训练端先核对运行的 `th08.dat` 身份。输出配对使用 `ENEMIES` 中的原生接受伤害和可扣血位，并把刚开启可伤后的减伤与后续稳定输出分别计量。用阶段 26 检验输出门控，在阶段 34 的已选较晚起点评估持续输出。阶段 71 的早波次另留作保留退路的样本，报告同期实际掉血。当前允许的观测接口须实际读到减伤剩余值才把它用于标签；只有脚本阶段时按已核验的计时段配对，并保留来源注明。 [更新后的训练工单](WORK_ORDER_NORM_R28.md)

## 只读复核命令

从研究端仓库根目录运行。仅打印选定指令及资产身份。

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

flag_ops = {79, 80, 81, 160}
observed = {}
for name in (b'ecldata7.ecl',):
    raw=find(name)
    version,n,timeline=unpack_from('<Ihh',raw,0)
    assert (version,n > 27) == (0x800, True)
    subs=unpack_from(f'<{n}I',raw,0x48)
    timeline_offsets=unpack_from('<16I',raw,8)
    assert all(0x48 + n*4 <= p < len(raw) for p in subs)
    print(name.decode(),sha256(raw).hexdigest(),n,timeline)
    for sub in (26, 27, 34, 67, 71):
        at=subs[sub]
        end=min(i for i in (*subs,*timeline_offsets,len(raw)) if i>at)
        observed[sub] = []
        while at+12<=end:
            time,op,size,_,difficulty,variables = unpack_from('<ihhBBH', raw,at)
            if size<=0:
                break
            assert at+size<=end,(name,sub,at,size,end)
            if op in flag_ops:
                ints = unpack_from(f'<{(size-12)//4}i',raw,at+12)
                assert size == 16 and variables == 0 and difficulty == 0xff
                observed[sub].append((time,op,ints[0]))
            at+=size

assert observed == {
    26: [(0, 80, 3), (0, 80, 20), (0, 160, 60)],
    27: [(0, 81, 4), (0, 81, 3), (0, 160, 120)],
    34: [(0, 81, 4), (0, 81, 3), (0, 160, 420)],
    67: [(0, 160, 120), (0, 81, 3), (0, 80, 4), (90, 81, 4), (90, 160, 240)],
    71: [(0, 80, 4), (90, 81, 4), (90, 160, 2400)]
}
for sub, operations in sorted(observed.items()):
    print(sub, operations)

'@ | python -
```

