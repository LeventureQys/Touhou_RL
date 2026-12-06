# NORM-R28 · 40226 的 6B 退路复算

研究端离线复算，2026-12-02。来源为已封存的 40226 演示轨迹，读取现有观测、实际动作、受击状态和死亡计数。轨迹 SHA-256 与原记录一致。样本为一个完整通关的训练侧种子。 [历史演示](../../../../../ASSET_SYNC.md#200-静音-normal-通关演示与本地回放)

## 可用方向在何时消失

每个决策有 18 个固定移动。短期和长期分别为现有 16 帧、32 帧几何评分。下表只计两项都严格高于配置安全阈值的移动。记录帧是两帧动作落实后的帧号，表中的时间差对应决策索引的间隔。

| 受击状态切换的记录帧 | 前 32 帧 | 前 16 帧 | 前 8 帧 | 前 2 帧 | 当次决策 | 接着登记死亡 |
|---|---:|---:|---:|---:|---:|---|
| 105338 | 9 | 0 | 0 | 0 | 0 | 105340 |
| 113968 | 9 | 11 | 13 | 12 | 0 | 113970 |
| 120364 | 7 | 4 | 8 | 10 | 0 | 120366 |
| 125794 | 0 | 0 | 0 | 0 | 0 | 无 |
| 126724 | 8 | 0 | 0 | 0 | 0 | 无 |

三次死亡对应的受击决策上，两个时域都判为正的替代方向均已归零。后两次死亡前一拍还分别有 12 和 10 个候选，适合做相同原生前缀的提前转向对照。前一拍的正分只是对固定移动的预测，不能据此判定路线可达或最终存活。

## 两个简单门控的覆盖验证

- 在 6B 的 7,011 次活跃且零 Bomb 决策中，若条件为「换向、所选方向在两个时域均为负、同时存在两个时域均正的替代方向」，实际触发 **0 次**。只用 16 帧条件会在换向时触发 1 次，只用 32 帧条件会触发 187 次。这些是回放动作与几何评分的匹配计数。
- 若条件为「同一活跃零 Bomb 区间，16 帧前至少一个 32 帧方向为正，当前全部归零」，在回放中出现 150 个决策、48 个连续区段。区段起点至后续一次受击切换不超过 32 帧的有 6 个。该计数以区段为单位，同一次受击可对应多个起点。
- 另有 **6,856 次** 6B 活跃且有 Bomb 的决策，附加 54 维全部为零。现行观测按作用域对这些决策填零。若要评估能否提前走位节省 Bomb，先在同样的原生状态上另采不填零的 32 帧几何，再核验追加观测不推进时钟且不改变状态哈希。 [实战观测作用域](../../../../../touhou_rl/training_arena/campaign_logic.py) · [双时域只读观测](../../../../../touhou_rl/training_arena/dual_horizon.py)

训练端优先对照两类锚点。105306 用于检验在长期方向耗尽之前开始撤出。113936、120332 用于检验在下一次换向之前保留能继续走的路线。上述帧号只适用于已核验 SHA 的演示动作序列；从 Phi 或其他已登记训练策略采样时，按其原始日志重定位同类事件。每处在相同原生前缀下比较基准动作、单段移动和两至三段转向，另配没有很快进入受击状态的同阶段窗口。保留全部终局、实际死亡与 Bomb。已知帧号仅供原生分支定位。 [训练工单](WORK_ORDER_NORM_R28.md)

## 复算命令

从项目根目录运行，读取演示轨迹，输出上面的摘要。

```powershell
@'
import hashlib
import json
from pathlib import Path
import numpy as np

root = Path(".tmp_normal_model_demo_20261202/run/campaign-40226")
episode = json.loads((root / "episode.json").read_text(encoding="utf-8"))
trajectory = root / "trajectory.npz"
assert hashlib.sha256(trajectory.read_bytes()).hexdigest() == episode["trajectory_sha256"]
with np.load(trajectory, allow_pickle=False) as q:
    features, stage, frames = (q[name] for name in ("features", "stage", "frame"))
    moves, deaths = q["action"] // 4, q["native_deaths_delta"]
    before_hit = ((features[:, 8] > .5) | (features[:, 11] > .5)) & (stage == 7)
    scope = before_hit & (features[:, 3] == 0)
    stocked = before_hit & (features[:, 3] > 0)
    short, long = features[:, 339:393:3], features[:, 522:576:3]
    both = (short > 0) & (long > 0)
    hits = np.flatnonzero(scope & np.r_[features[1:, 10] > .5, False])
    print("scope", int(scope.sum()), "stocked", int(stocked.sum()),
          "populated_stocked", int((stocked & np.any(features[:, 522:] != 0, axis=1)).sum()))
    for hit in hits:
        rows = [int(n) for n in both[hit - np.array([16, 8, 4, 1, 0])].sum(axis=1)]
        followup = [int(frames[j]) for j in range(hit, min(hit + 5, len(frames))) if deaths[j] > 0]
        print("hit", int(frames[hit]), rows, "deaths within 8 frames", followup)

    switched = np.r_[False, moves[1:] != moves[:-1]]
    idx = np.arange(len(moves))
    short_bad, long_bad = short[idx, moves] < 0, long[idx, moves] < 0
    for label, bad, choices in (("short", short_bad, short > 0), ("long", long_bad, long > 0),
                                ("both", short_bad & long_bad, both)):
        print(label, int((scope & switched & bad & choices.any(axis=1)).sum()))

    prefix = np.cumsum(np.r_[0, ~scope])
    continuous = np.r_[np.zeros(8, dtype=bool), prefix[9:] == prefix[:-9]]
    long_count = (long > 0).sum(axis=1)
    had_route = np.r_[np.zeros(8, dtype=bool), long_count[:-8] > 0]
    collapsed = scope & continuous & had_route & (long_count == 0)
    starts = np.flatnonzero(collapsed & ~np.r_[False, collapsed[:-1]])
    followed = np.count_nonzero(((hits[None, :] >= starts[:, None]) &
                                 (hits[None, :] <= starts[:, None] + 16)).any(axis=1))
    print("collapse decisions", int(collapsed.sum()), "intervals", len(starts),
          "intervals with hit within 32 frames", int(followed))
'@ | python -
```
