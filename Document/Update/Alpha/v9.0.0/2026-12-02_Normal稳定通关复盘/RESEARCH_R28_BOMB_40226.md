# NORM-R28 · Bomb 按键、释放与库存核对

2026-12-03，研究端读取已封存的 40226 通关轨迹与绑定引擎源码。轨迹和源码 SHA-256 由下方命令核验。 [运行身份](WORK_ORDER_NORM_R28.md) · [封存资产](../../../../../ASSET_SYNC.md#200-静音-normal-通关演示与本地回放)

## 已记录库存

每条两帧决策用当前策略观测的 Bomb 库存减去下一观测的库存，末尾使用原生终局状态。旧字段 `native_bombs_spent` 与这项差的正部逐项相等。轨迹没有逐帧释放事件。

| 范围 | 带 Bomb 按键的两帧决策 | 按键由松到按 | 库存下降的决策 | 下降枚数 | 库存上升的决策 | 上升枚数 |
|---|---:|---:|---:|---:|---:|---:|
| 全局 | 94 | 31 | 21 | 23 | 10 | 20 |
| 6B | 62 | 14 | 9 | 10 | 3 | 9 |

6B 的 9 次下降都出现在带 Bomb 按键的决策。帧 111272 记录 2→0，玩家处于 DYING。这与受击后触发 Deathbomb 的消耗机制相符，释放和成本仍须取逐帧事件确认。6B 三次死亡记账时的库存均是 0→0，之后在帧 105368、113998、120396 各恢复到 3。当时都仍带 Bomb 按键。三个上升窗口分别在相应死亡登记后 28、28、30 帧出现。

## 可直接复用的原生事件

- 封存 `Player.cpp` 第 1136–1274 行在成功进入 Bomb 分支时设置 `REPLAY_FRAME_EVENT_BOMB_STARTED`。常规 Bomb 扣 1 枚，Deathbomb 可以扣 1 或 2 枚，强制 Deathbomb 路径扣剩余库存。`AddToBombsUsed(1)` 计释放次数，死亡重生、Bomb 道具和满命时的额外奖励可以另行改变库存。该原生累计计数未出现在目前的演示终局字段中。
- `rlharness.cpp` 第 774–797 行的 `EVENTS` 已直接导出这一位。`ReplayManager.cpp` 的每帧起始清零，故两帧 `step` 后读一次可能漏掉第一帧。使用现有 `HarnessClient.events()` 读取逐帧原生事件与帧号。查询在关外可能返回 `events-unavailable`。 [事件常量](../../../../../touhou_rl/v400/gym/protocol.py#L86) · [读取接口](../../../../../touhou_rl/v400/gym/protocol.py#L772)
- 对已捕获的掩码以 `step(mask, 1)` 独立重放，按原策略的两帧决策边界核对原生哈希及资源，并比对相同掩码在无查询重放中的轨迹。如果发现子帧推进改变原基准，记录差异和退出码。记录事件覆盖区间和缺口。在事件可用并连续的区间，按位统计开始次数，并记录同帧的玩家状态、死亡标志和资源前后值。需要确认枚数时排除同帧拾取或其他补给。证据足够时才归因净变化。Boss 输出配对可剔除窗口内的 Bomb 开始事件，并单独检查窗口之前释放的 Bomb 是否仍在影响伤害。

## 复算命令

在研究端仓库根目录运行，只读轨迹与引擎源码。库存增减列均为两帧决策边界净变化。

```powershell
@'
from hashlib import sha256
import json
from pathlib import Path
import tarfile
import numpy as np

root = Path('.tmp_normal_model_demo_20261202/run/campaign-40226')
record = json.loads((root / 'episode.json').read_text(encoding='utf-8'))
trace = root / 'trajectory.npz'
assert sha256(trace.read_bytes()).hexdigest() == record['trajectory_sha256']
archive = Path('.tmp_v1004_phase_release_20261130/source.tar.gz')
assert sha256(archive.read_bytes()).hexdigest() == '86dd92c6739669621646931be0d9dff0eba7145778a1566353b885d088756f27'
with tarfile.open(archive) as source:
    player = source.extractfile('source/src/Player.cpp').read().decode()
    harness = source.extractfile('source/src/rlharness/rlharness.cpp').read().decode()
    replay = source.extractfile('source/src/ReplayManager.cpp').read().decode()
    assert 'frameEventFlags |= REPLAY_FRAME_EVENT_BOMB_STARTED' in player
    assert 'frameEventFlags = REPLAY_FRAME_EVENT_NONE' in replay
    assert 'void HandleEvents()' in harness and 'g_ReplayManager->frameEventFlags' in harness
with np.load(trace, allow_pickle=False) as d:
    x, mask, frame, stage = (d[key] for key in ('features', 'mask', 'frame', 'stage'))
    stock = np.rint(np.r_[x[:, 3] * 8, record['final_state']['bombs_remaining']]).astype(int)
    change = np.diff(stock)
    assert np.array_equal(np.maximum(-change, 0), d['native_bombs_spent'])
    pressed = (mask & 2) != 0
    rising = pressed & ~np.r_[False, pressed[:-1]]
    for scope, selection in [('all', np.ones(len(stage), dtype=bool)), ('6B', stage == 7)]:
        drops = selection & (change < 0)
        adds = selection & (change > 0)
        print(scope, pressed[selection].sum(), rising[selection].sum(), drops.sum(), -change[drops].sum(), adds.sum(), change[adds].sum())
    in_6b = stage == 7
    assert pressed[in_6b & (change < 0)].all()
    for label, event in [('double drop', change == -2), ('death', d['native_deaths_delta'] > 0), ('restock', change > 0)]:
        indices = np.flatnonzero(in_6b & event)
        print(label, [(int(frame[i]), int(stock[i]), int(stock[i + 1]), int(x[i, 8:12].argmax()), int(pressed[i])) for i in indices])
'@ | python -
```
