# NORM-R28 · 40226 的 Boss 生命推进

研究端离线复算，2026-12-02。使用 40226 封存演示，轨迹 SHA-256 为 `fc54c261d63ffef52fdbdd3004a828e8674d52fde5523529537c3202a7b35ead`，与原生终局记录一致。这一局供试验取样设计。 [演示身份](../../../../../ASSET_SYNC.md#200-静音-normal-通关演示与本地回放)

## 如何核对 Boss 生命

前 394 维的生命字段保留无符号兼容语义并截断到 60,000。研究端读取封存的 `native_phase.cpp`，确认额外阶段向量含带符号的生命比例、最大生命、阶段初始生命、Boss 原生计时和 ECL 主子程序号。只分析相邻两端都只有一个 Boss、生命比例与最大值均未截断、反推整数生命与基础编码一致、阶段初始生命和子程序一致、计时连续的 6B 观测。两条观测都处于玩家正常状态，起点的射击及聚焦按键均打开。

主表排除过去 600 逻辑帧出现 Bomb 按键或库存下降的观测，并用 1,000 帧复算。库存下降也会在死亡时出现，所以它在这里只用于额外剔除附近窗口。此筛法只能减轻 Bomb 混入，原始轨迹未导出每一发伤害来源。不同时间的站位和先前已发射子弹仍可能影响数字。

## 两类对照窗口

| 同一局的 6B 条件 | 两帧决策 | Boss 生命净下降 | 每 100 次决策净下降 |
|---|---:|---:|---:|
| 子程序 26，122 P、3 Bomb、水平偏差小于 16 像素 | 1,716 | 0 | 0 |
| 子程序 34，109 P、2 Bomb、水平偏差小于 16 像素 | 118 | 4,516 | 3,827.12 |
| 子程序 34，109 P、2 Bomb、水平偏差至少 64 像素 | 207 | 1,520 | 734.30 |

子程序 26 的这些观测一直为 60,000 HP。它说明紧贴并射击的条件下仍可能没有生命推进。本轨迹缺少逐帧敌机受伤标志，所以暂不判定具体原因。子程序 34 的统计窗口覆盖一段连续 Boss 计时，最大生命与阶段初始生命均为 18,000。同样以 1,000 帧排除后，靠近组 75 次决策下降 2,863 HP，远离组 163 次下降 777 HP。这个差异用来定位原生配对起点。

## 与原生实验衔接

- 封存引擎的 `ENEMIES` 分页已经导出槽位、`flags1`、原始生命和碰撞范围。原生伤害流程先检查 `ENEMY_FLAG_ACCEPTS_DAMAGE`（第 6 位），实际扣血还检查 `ENEMY_FLAG_DAMAGEABLE`（第 3 位），另有 `ENEMY_FLAG_TIMEOUT_SPELL`（第 27 位）。Boss 计时触发也可能切换阶段并重设生命。射击更新还受对话、Bomb 活跃和禁射击状态影响。用同帧只读页校验身份、这些标志和原生 HP，并将切阶段和主动净输出分开记录。
- 主采样目标是已经观察到原生掉血、仍有安全路线的攻击窗口。可在匹配同一演示输入时从记录帧 115428 定位样例，观测中水平偏差约 105 像素、生命 11,681、109 P、2 Bomb。若以 Phi 或其他训练路径为前缀，重新定位同类状态。子程序 26 用于验证输出门控会如何处理射击已开但生命不动的窗口。
- 在同一前缀上比较保持原站位和安全回到可命中位置。两臂保持射击和 Bomb 规则一致，记录同一可受伤阶段的原生净生命、实际击破时间、受击、Bomb 和最终输赢。若原生事件不足以区分普通射击与其他伤害，回执使用「同阶段净生命下降」。 [已更新训练工单](WORK_ORDER_NORM_R28.md)

## 复算命令

```powershell
@'
import hashlib
import json
from pathlib import Path
import numpy as np

root = Path(".tmp_normal_model_demo_20261202/run/campaign-40226")
record = json.loads((root / "episode.json").read_text(encoding="utf-8"))
trace = root / "trajectory.npz"
assert hashlib.sha256(trace.read_bytes()).hexdigest() == record["trajectory_sha256"]
def rounded(values):
    return np.rint(values).astype(int)

with np.load(trace, allow_pickle=False) as q:
    x, action, stage, frame = (q[n] for n in ("features", "action", "stage", "frame"))
    idx = np.arange(len(x))
    basic = x[:, 140:160].reshape(-1, 4, 5)
    phase = x[:, 394:490].reshape(-1, 4, 24)
    boss = (phase[:, :, 0] > .5) & (phase[:, :, 1] > .5)
    assert np.array_equal(boss, (basic[:, :, 4] > .5) & (basic[:, :, 3] > .5))
    ordinal = boss.argmax(axis=1)
    b, z = basic[idx, ordinal], phase[idx, ordinal]
    maximum = rounded(z[:, 3].astype("float64") * 60000)
    hp = rounded(z[:, 2].astype("float64") * maximum)
    start = rounded(z[:, 4].astype("float64") * maximum)
    timer = rounded(z[:, 5].astype("float64") * 3600)
    sub = rounded(z[:, 8].astype("float64") * 512)
    power, stock = rounded(x[:, 4] * 128), rounded(x[:, 3] * 8)
    dx = np.abs(b[:, 0] * 384)
    damage = hp[:-1] - hp[1:]
    valid = ((stage == 7) & (boss.sum(1) == 1) & (maximum > 0) & (hp > 0)
             & (z[:, 2] < 8) & (z[:, 3] < 8)
             & (rounded(b[:, 2].astype("float64") * 60000) == np.minimum(hp, 60000)))
    same = (valid[:-1] & valid[1:] & (np.diff(maximum) == 0) & (np.diff(start) == 0)
            & (np.diff(sub) == 0) & (np.diff(timer) >= 0) & (np.diff(timer) <= 2))
    shot_focus = (action[:-1] // 2 % 2 == 1) & (action[:-1] // 4 // 9 == 1)
    source_event = (action % 2 != 0) | (q["native_bombs_spent"] > 0)
    last = np.maximum.accumulate(np.where(source_event, idx, -100000))
    quiet = (idx - last) * 2
    pre = same & shot_focus & (x[:-1, 8] > .5) & (x[1:, 8] > .5) & (damage >= 0)
    for lag in (600, 1000):
        use = pre & (quiet[:-1] >= lag) & (quiet[1:] >= lag)
        for label, number, p, bcount, distance in (
            ("sub26", 26, 122, 3, dx[:-1] < 16),
            ("sub34-near", 34, 109, 2, dx[:-1] < 16),
            ("sub34-far", 34, 109, 2, dx[:-1] >= 64),
        ):
            selected = use & (sub[:-1] == number) & (power[:-1] == p) & (stock[:-1] == bcount) & distance
            indices = np.flatnonzero(selected)
            print(lag, label, len(indices), int(damage[selected].sum()), "first frame", int(frame[indices[0]]))
'@ | python -
```
