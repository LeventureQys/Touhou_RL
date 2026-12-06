# NORM-R28 · 阶段模型训练救回与正式开发的动作差异

2026-12-03，研究端对照 v1074 已冻结阶段模型与 Phi，逐局核对原生终局、轨迹 SHA 和策略身份。训练侧读取 v1057 的 64 根自然历史轨迹和 v1074 用原生前缀恢复的 64 条后缀。正式开发读取同一固定 32 根的已存完整自然开局。开发轨迹只用于这次事后审计。 [既有训练与开发结论](../../../../../ASSET_SYNC.md#L7240)

模型 SHA-256 为 `952d6312d54aac4615907e0e4fcfa54a9ed7e880aa779835e84775473097bd89`。历史报告的 SHA-256 为 `c7047cc1f95fdacc41bbb881f580c267fa5c49161c00a25aa69471df774f0652`。此次只读模型和既有回放，未跑新的游戏或梯度。

## 模型能否改变实际输入

| 原生记录 | Phi 完整通关 | v1074 完整通关 | 同原始路径的阶段适用决策 | 匹配支持范围的决策 / 种子 | 实际控制首次改变的种子 | 救回 / 回退 |
|---|---:|---:|---:|---:|---:|---:|
| 源训练组 | 37/64 | 52/64 | 97,161 | 34 / 21 | 15 | 15 / 0 |
| 固定正式开发 | 26/32 | 26/32 | 55,195 | 7 / 1 | 0 | 0 / 0 |

适用决策由原模型定义，要求 6B、玩家正常状态、阶段 67 或 71。支持范围在同一阶段要求同时接近某个已存中心，横纵位置各为 2 像素、18 个 16 帧风险分分别为 1.5 像素、Boss 时钟为 2 个刻度。复算从同一份冻结权重读取中心及范围，抽样与模型导出的布尔判断核对，含所有匹配的原始状态。 [阶段门与支持范围源码](../../../../../tools/rl/v1074_long_teacher_training.py#L32) · [位置、时钟与风险编码](../../../../../tools/rl/v1068_supported_teacher.py#L25)

正式开发的 32 条记录，**2,069,192 次实际按键、动作、阶段和观测全部与 Phi 逐项相同**。同一根的 7 次支持匹配均改变了模型动作分数，最大分动作均保持原选择。训练组 15 个实际更改的种子中，每局首个物理输入分歧前的观测都与原始轨迹相同，且该处通过支持范围。

这组训练救回来自已见训练局面。历史对照把范围扩大后只有 43/64，去掉范围是 33/64。下轮用当前波次、进场方向、可用退路和自然资源做匹配。整个种子的路线样本一起留出，在训练组内部比较该策略遇到相同类型、不同进场的局面是否确实改变了输入，是否救回，以及会不会破坏基准胜局。正式开发只评价冻结后的候选。 [更新后的 R28](WORK_ORDER_NORM_R28.md)

## 复算命令

在研究端仓库根目录运行。最后参数 `dev` 核对正式开发，换成 `train` 核对历史训练后缀。使用 CPU 读取已冻结 TorchScript。

```powershell
@'
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
import torch

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

run = Path('.tmp_v1074_long_teacher_training_20261130')
result, plan = (read(run / name) for name in ('results.json', 'plan.json'))
checkpoint = Path(result['selected'])
assert digest(checkpoint) == result['selected_sha256']
torch.set_num_threads(2)
model = torch.jit.load(str(checkpoint), map_location='cpu').eval()
assert model.use_support is True
radii = model.radii.numpy()
centers = model.centers.numpy()
allowed = model.allowed_phases.numpy()
phase_ids = model.center_phases.numpy()
assert len(centers) == 593 and np.array_equal(np.sort(allowed), [67,71])
trees = {int(n): cKDTree(centers[phase_ids == n] / radii) for n in allowed}
def support(features):
    ctx = features[:, 394:490].reshape(-1, 4, 24)
    bosses = (ctx[:, :, 0] > .5) & (ctx[:, :, 1] > .5)
    first = bosses.argmax(1)
    picked = ctx[np.arange(len(features)), first]
    phase = np.rint(picked[:, 8] * 512).astype(int)
    active = (features[:, 167] > .5) & (features[:, 8] > .5) & bosses.any(1) & np.isin(phase, allowed)
    status = np.zeros(len(features), dtype=bool)
    for n, tree in trees.items():
        rows = np.flatnonzero(active & (phase == n))
        if not len(rows):
            continue
        x = features[rows]
        desc = np.column_stack((x[:, :2] * np.array([384,448], dtype='float32'), x[:, 339:393:3] * 16,
                                np.rint(picked[rows, 5] * 3600)))
        approx, _ = tree.query(desc / radii, p=np.inf)
        check = np.abs(approx - 1) < 1e-4
        if check.any():
            delta = np.abs((desc[check, None, :] - centers[phase_ids == n]) / radii)
            approx[check] = np.min(np.max(delta, axis=-1), axis=1)
        status[rows] = approx <= 1
    sampled = status.copy()
    sampled[np.flatnonzero(active)[::64]] = True
    if sampled.any():
        with torch.inference_mode():
            check = torch.from_numpy(features[sampled].copy())
            assert np.array_equal(model.supported(check).numpy(), status[sampled])
    return active, status

def load(folder, expected_id, baseline=False):
    row = read(folder / 'episode.json')
    archive = folder / 'trajectory.npz'
    assert digest(archive) == row['trajectory_sha256'] and row['checkpoint_sha256'] == expected_id
    with np.load(archive, allow_pickle=False) as q:
        data = {k: q[k] for k in ('frame', 'stage', 'action', 'mask', 'features')}
    native = row['final_native_status']
    assert row['visited_stages'] == [0, 1, 2, 4, 5, 7] and native['practice'] == native['retries'] == 0
    assert row['normal_cleared'] == bool(native['cleared'] == 1 and native['supervisor'] == 9)
    assert not baseline or row['warm_prefix'] is None
    return row, data

split = sys.argv[1]
assert split in ('dev','train')
if split == 'dev':
    seeds = read(Path('configs/normal/stability_expanded_protocol.json'))['development_roots']
    base = Path('.tmp_v1008_phase_feature_training_20261130/masked/development')
    candidate = run / 'development'
else:
    base = Path('.tmp_v1057_diverse_prefix_collection_20261130/reference')
    seeds = read(base.parent / 'plan.json')['training_roots']
    candidate = checkpoint.parent / 'training'
stats = Counter()
print('identity',split,digest(run / 'results.json'),result['selected_sha256'],radii.tolist())
for seed in seeds:
    name = f'campaign-{seed}'
    ref, native = load(base / name, plan['reference_sha256'], baseline=True)
    trained, actual = load(candidate / name, result['selected_sha256'])
    start = 0 if split == 'dev' else trained['warm_prefix']['source_decisions']
    if split == 'dev': assert trained['warm_prefix'] is None
    active, supported = support(native['features'][start:])
    stats['decisions'] += len(native['action'][start:])
    stats['active'] += int(active.sum())
    stats['supported'] += int(supported.sum())
    stats['roots_supported'] += int(supported.any())
    if supported.any():
        with torch.inference_mode():
            frames_supported = torch.from_numpy(native['features'][start:][supported].copy())
            logits = model(frames_supported)[0]
            base_logits = model.base(frames_supported)[0]
            stats['supported_logits_changed'] += int((logits != base_logits).any(dim=1).sum())
            stats['supported_argmax_changed_on_reference_observations'] += int((logits.argmax(-1) != base_logits.argmax(-1)).sum())
    n = min(len(actual['action']), len(active))
    assert np.array_equal(native['frame'][start:start+n], actual['frame'][:n])
    differences = np.flatnonzero(native['mask'][start:start+n] != actual['mask'][:n])
    first = int(differences[0]) if len(differences) else n
    assert np.array_equal(native['stage'][start:start+first], actual['stage'][:first])
    if first < n:
        assert np.array_equal(native['features'][start+first], actual['features'][first])
        assert active[first] and supported[first]
    same = not len(differences) and len(actual['action']) == len(active)
    same_features = bool(same and np.array_equal(native['features'][start:], actual['features']))
    if split == 'dev' and same:
        assert np.array_equal(native['action'][start:], actual['action'])
    stats['same_physical_inputs'] += same
    stats['same_observations'] += same_features
    stats['first_control_changed'] += first < n
    stats['baseline_clear'] += ref['normal_cleared']
    stats['candidate_clear'] += trained['normal_cleared']
    stats['rescued'] += trained['normal_cleared'] and not ref['normal_cleared']
    stats['regressed'] += ref['normal_cleared'] and not trained['normal_cleared']
    if same:
        assert ref['final_native_status'] == trained['final_native_status']
print('summary',split,len(seeds),dict(stats))
'@ | python - dev
```

