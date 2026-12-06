# NORM-R28 · 40226 的 P 恢复复算

研究端离线复算，2026-12-02。轨迹 SHA-256 为 `fc54c261d63ffef52fdbdd3004a828e8674d52fde5523529537c3202a7b35ead`，与演示记录一致。每个动作记录取执行前的 P，与下一条观测的 P 配对。最后一条使用原生终局 P。下列结果属于同一场完整 Normal 演示。 [演示身份](../../../../../ASSET_SYNC.md#200-静音-normal-通关演示与本地回放)

## 6B 的火力恢复

入场 P 为 117，到帧 101348 首次恢复 128，距 6B 入场 1,752 逻辑帧。第一次 6B 死亡后直到终局，再也没有回到满 P。

| 6B 死亡帧 | 当次 P 变化 | 距下一次 P 上升 | 下次死亡前或终局的最高 P |
|---|---:|---:|---:|
| 105340 | 128 → 112 | 224 帧 | 124 |
| 113970 | 124 → 108 | 814 帧 | 110 |
| 120366 | 110 → 94 | 1,072 帧 | 104 |

第三次死亡后的终局 P 为 104。这一局五次 P 下降都与原生死亡计数增长发生在同一次两帧决策，每次降 16。P 上升是累计状态证据，这份回放没有记录每个 P 道具，不能由涨幅直接推定拾取个数。

## 原生拾取机制

研究端读取了已封存原生构建源码包 `source.tar.gz`，SHA-256 `86dd92c6739669621646931be0d9dff0eba7145778a1566353b885d088756f27`。其中 `ItemManager.cpp` 的路径表明：

- 在同一个原生帧，玩家纵坐标越过当前弹种的回收线，且满足满 P、聚焦模式或特定弹种条件之一，物品就可切到自动回收状态。死亡中和出生中的玩家另有处理。未满 P 时有聚焦自动回收这一条可测路线。实际阈值从当前弹种读取，不能由演示中到过的最低纵坐标推定。
- 小 P 加 1，大 P 加 8，达到 128 时截断。满 P 道具直接设到 128。小、大 P 使 P 达到 128 时，非符卡阶段还有清弹分支。拾取满 P 道具前仍未满时，该分支也会清弹。应把满 P 触发的清弹和走位本身带来的安全收益分别记录。
- 已满时，新生成的小、大 P 会变为小点道具。首次达到满 P 时，在场的其他小、大 P 可能就地转换到同一个槽位。某一 P 类型从分页列表消失，可能是拾取、转换或离开作用域。训练标签应同时核对原生 P 变化和道具类型、槽位轨迹及状态，含混场景只记录净 P。

因此训练端对照优先覆盖第一次死亡后可收回火力的低风险区间，分别测试直接截取和聚焦越线回收。同一路径比较时记录原生初始状态、实际聚焦状态以及物品是否已在自动回收中。满 P 转换和清弹由原引擎自然发生。 [已更新的训练工单](WORK_ORDER_NORM_R28.md)

## 复算命令

```powershell
@'
import hashlib
import json
from pathlib import Path
import numpy as np

p = Path(".tmp_normal_model_demo_20261202/run/campaign-40226")
record = json.loads((p / "episode.json").read_text(encoding="utf-8"))
trace = p / "trajectory.npz"
assert hashlib.sha256(trace.read_bytes()).hexdigest() == record["trajectory_sha256"]
with np.load(trace, allow_pickle=False) as q:
    frames, stage = q["frame"], q["stage"]
    power = np.rint(q["features"][:, 4] * 128).astype(int)
    next_power = np.r_[power[1:], int(record["final_state"]["player_power"])]
    delta = next_power - power
    drops = np.flatnonzero(delta < 0)
    assert np.array_equal(drops, np.flatnonzero(q["native_deaths_delta"] > 0))
    print("all drops", [(int(frames[i]), int(delta[i])) for i in drops])
    entry = next(e for e in record["events"] if e["event"] == "stage_enter" and e["state"]["stage"] == 7)
    first_full = np.flatnonzero((stage == 7) & (next_power == 128))[0]
    print("6B entry", int(entry["state"]["player_power"]), "first full after", int(frames[first_full] - entry["frame"]))
    for i, stop in zip(drops, np.r_[drops[1:], len(power)]):
        if stage[i] != 7:
            continue
        future = np.arange(i + 1, stop)
        first_gain = future[np.flatnonzero(delta[future] > 0)[0]]
        peak = max(int(next_power[i]), int(next_power[future].max()))
        print(int(frames[i]), int(power[i]), int(next_power[i]), int(frames[first_gain] - frames[i]), peak)
    print("terminal power", int(record["final_state"]["player_power"]))
'@ | python -
```
