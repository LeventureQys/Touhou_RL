# NORM-R28 · 6B 走位的原生早晚对照

2026-12-03，研究端复核 v1061 和 v1072 在 27 个已登记训练败局上的既存原生分支。每个起点遍历 36 个输入组合，强制最多 32 帧，然后同一冻结续跑策略走到自然终局。v1061 起点早于原受击记录 8 帧，v1072 早 34–64 帧，多数为 64 帧。原引擎、角色和资源规则相同。开发与最终种子不在这批数据中。 [历史采集范围](../../../../../ASSET_SYNC.md#L7196)

在研究端核对 1,944 条分支的汇总和逐局记录、原生终局、静音记录及初始观测 SHA。逐个核对较早输入序列是较晚序列的前缀。对零库存、按键没有 Bomb 的成功臂另验轨迹 SHA 和初始强制动作。每组 27 个未干预后缀在原报告均和历史基线精确相等。此次只复核既有实验，未启动模拟器。

## 相同物理动作的结果

统计时要求两边的物理动作编号相同。该动作包含方向、聚焦、射击与 Bomb 位。表中还要求初始 Bomb 库存均为零、强制动作无 Bomb 位。表里的次数是候选动作对，以整局 Normal 原生通关为结果。

| 6B 阶段 | 同阶段前缀数 | 可匹配动作对 | 仅较早救回 | 仅较晚救回 | 两边均救回 |
|---|---:|---:|---:|---:|---:|
| 67 | 10 | 144 | 3 | 0 | 0 |
| 71 | 12 | 180 | 25 | 15 | 10 |

- **67**：逐前缀放宽到各自的实际射击位，较早起点在 36401、36418、36436 各有一个无 Bomb 胜出的移动输入；较晚 10 个起点均无。三个输入分别为聚焦停留、普通右移、聚焦右上，三个集合的交集为空。阶段 67 的通用规则需要保留换位决策时机，并结合当前通道选择方向。
- **71**：各有 10/12 个前缀在较早或较晚找到至少一个无 Bomb 的胜出输入，覆盖的根和动作不同。较早和较晚两组各自均无跨其可救回前缀的通用移动输入。接近 [新样本的计时 458–462 波次](RESEARCH_R28_BOSS_POSTURE_40200.md) 的四个原始败局，较早起点计时 395–400。36404、36432、36439 在较早找到救回动作；36430、36432 在较晚找到救回动作。36432 在两个起点胜出的移动输入也不同。

较早整体 78/972、较晚 60/972 为探索中的候选记录，不能视作在线通过率。已有数据表明值得复用 **真实救回的状态和输入**。新试验以 40200–40231 中预登记的胜败局为源，对于 67 测更早进入通道后如何撤出，对于 71 保留早、晚两种发起时机和不介入的选择。学习的是从当下状态选择路线和时机。跨根验证整局净救回后再进入正式开发门。 [训练工单](WORK_ORDER_NORM_R28.md)

## 阶段 61 通过后继续到 67

2026-12-04，研究端逐条复核阶段 61 三个训练败局的 108 条无 Bomb 后缀。两批起点均无 Bomb、零生命库存，每臂复核原生前缀、起始观测 SHA、实际输入、静音和终局。累计生存按首次受击的观测帧计算。

| 起点 | 原生分支 | 比原受击晚超过 96 帧 | 进入 67 后才受击 | 完整通关 |
|---|---:|---:|---:|---:|
| 提前 64 帧 | 54 | 11 | 2 | 0 |
| 提前 8 帧 | 54 | 7 | 1 | 0 |

三条从 61 推进到 67 的分支都来自训练根 36440。它们比原败局晚 **2,526–2,604 帧**受击，仍以完整失败结束。其余 15 条推迟超过 96 帧的分支都在阶段 61 死亡。两个阶段因此需要独立记录阶段结局，并对真实走出来的后续状态继续采样。三个 67 起点仍是零 Bomb。表中控件编号为原 `action`，同一引擎动作编号下会保留聚焦和射击位。

| 第一次改向 | 到 67 后的候选起点帧 | 当前计时 / 原后缀受击计时 | 16 帧几何正分方向 | 逐帧前缀 u16le SHA-256 | 观测 f32le SHA-256 |
|---|---:|---:|---:|---|---|
| 提前 64 帧，动作 42 | 119968 | 267 / 331 | 18 | `bcc59d51b02d50f626e1bcfa4c52a1edfaa72e36768ce3e65954c9294d9bae07` | `97599ee95b860a116cc5b1433d9e538fd869409f90f8dce88a8ced20748eabd1` |
| 提前 64 帧，动作 2 | 119926 | 463 / 527 | 14 | `ae000180c60f53050d3ffdef3fc326cc4ef96fc8fb91ed6de1b205e8b896713a` | `50fff704492e5755381aae991544a120fd8bb2f4532c9e105aa75ee88c8a2ce2` |
| 提前 8 帧，动作 42 | 119922 | 580 / 612 | 13 | `f8f55cce5d0e45cffb422b0ea113201b2f85f06ce1a2fc4e8175082428a59ea9` | `ae26216c499f8de302286cdd0144bf906090a8eb0685da9f99f3c63da934f4cd` |

前两条分支分别位于 v1072 的 `choice-20-group-2/campaign-36440`、`choice-0-group-2/campaign-36440`，第三条位于 v1061 的 `choice-20-group-2/campaign-36440`。每条的完整逐帧前缀由该分支的 `warm_prefix.folder/prefix.npy`、以及分支实际轨迹中直到候选起点前的按键组成。候选起点必须逐项匹配原生状态和观测后，才比较继续冻结后缀与追加 67 撤离。该根可用于检验接力因果，线上候选须再过跨种子整局验证。 [R28 接力对照](WORK_ORDER_NORM_R28.md)

## 已有低资源教师路线与标签缺口

2026-12-04，研究端复核 v1617、v1641、v1650、v1668、v1693、v1703 的 16 条既有完整教师路径，对应 14 个训练根。16 条都在 61、67 提交过纠错动作并完整通关，15 条还在 71 提交过纠错。这里统计的是已保存的成功路径。教师查询原生未来，学生上线只用当前和过去观测。 [配对教师审计](../../../../../.tmp_v1668_matched_6b_teacher_20261202/verification.json) · [低资源教师审计](../../../../../.tmp_v1693_low_stock_teacher_takeover_20261202/verification.json) · [资源覆盖教师审计](../../../../../.tmp_v1703_diverse_6b_resource_teacher_20261202/verification.json)

两条已审计轨迹 38605（仅在 6B 接管）和 38911 在下表的四个起点都是 **一格生命库存、零 Bomb**。两条教师路径与各自败局的自然前缀在进入 6B 前相同，整局输入分歧均早于阶段 61。四个起点的同状态分支只提供 96 帧对照，基准续跑在该窗口死亡一次，选中的无 Bomb 动作无死亡。教师实际提交每个选中动作的前 8 帧，并继续查询后续波次。

| 训练根 | 阶段 | 原生帧 / Boss 计时 | 实际动作 | 96 帧无致死受击、无死亡的无 Bomb 动作数 |
|---:|---:|---|---|---:|
| 38911 | 61 | 118238 / 578 | 聚焦右下（54） | 6 |
| 38911 | 67 | 121192 / 581 | 聚焦下移（58） | 9 |
| 38605 | 61 | 119216 / 956 | 普通下移（22） | 10 |
| 38605 | 67 | 121470 / 301 | 聚焦下移（58） | 7 |

这四个起点已在 v1706 数据中，阶段 61、67 分别已有 48、19 个短分支起点。v1715 已审计的 8 个起点、69 条完整后缀都没有从 61 或 67 起跑。R28 可优先补四个起点在固定在线续跑策略下的完整终局标签，保留教师实际动作、基准续跑和短期安全的其它动作各一条。分支都执行等长 8 帧再交还同一冻结演员。原教师整局胜局可作为重放核验和采样依据，每个单独动作的整局效果仍由新分支实测。训练侧继续按整颗种子留出，并保留原胜局回退检查。 [v1706 短分支清单](../../../../../.tmp_v1706_expanded_6b_repair_examples_20261202/verification.json) · [v1715 完整后缀清单](../../../../../.tmp_v1715_fixed_student_branched_endings_20261202/verification.json)

## 风险监督版的四个正式开发回退

2026-12-04，研究端事后复核 v1702 与 Phi 的 32 对已曝光正式开发轨迹。逐局核对模型和原生记录 SHA。从自然开局到首次实际按键分歧，原生 522 维观测和此前按键相同。两条轨迹此后独立推进。下表的比较是诊断，不输出训练标签。 [v1702 正式开发审计](../../../../../.tmp_v1702_late_teacher_formal_development_20261202/verification.json)

| 首次分歧所在位置 | 分歧时生命库存 / Bomb | 之后 96 帧内死亡 Phi / 风险监督版 | 分歧到各自首次死亡的帧数 Phi / 风险监督版 |
|---|---:|---:|---:|
| 阶段 67，Boss 计时 566 | 4 / 0 | 0 / 0 | 748 / 328 |
| 6B 无可识别主 Boss 的路段 | 3 / 0 | 1 / 1 | 6 / 12 |
| 阶段 50，Boss 计时 635 | 3 / 0 | 0 / 0 | 2116 / 1736 |
| 阶段 19，Boss 计时 498 | 3 / 0 | 0 / 0 | 5928 / 6306 |

四个回退都在一次新选项启动时首次改变按键。三个首次分歧发生在目标阶段 61、67、71 之外，另一个发生在 67。所有四对在分歧后 96 帧内的死亡数和 Bomb 库存下降量都相同。两个改动将下一次死亡推迟，两个提前。阶段 67 的那对首个改动，原动作和新动作在 16、32 帧的几何余量读数均为截顶值。记录只能定位两条轨迹从何时开始分开，后续还有别的改动，不能把整局回退归因给首个动作。

同一风险监督版的 22 个保住的原胜局也都发生过实际按键分歧。下一轮试验需要在训练专用根上分别检验介入范围与路线效果，为原胜局和短时等价但整局结果不同的动作保留同起点完整后缀。现有正式开发记录作为诊断，不用于阈值、波次或路线拟合。

## 短期表现相同的完整终局对照

2026-12-04，研究端复核 v1679、v1688、v1715 的 143 条完整原生后缀，涉及 40 个训练起点。逐项核对各分支起始观测、物理输入、冻结权重、音频、独立重放和原生结局。同起点按前 8 帧实际动作去除相同输入的配对。短期一致要求已存 96 帧查询的原生结果五项相同，并且完整后缀前 96 帧的首次进入受击状态时刻、死亡数和 Bomb 库存下降量相同。

| 历史实验 | 完整后缀 | 前 8 帧实际输入不同的配对 | 短期一致且整局结果相反的配对 / 训练根 |
|---|---:|---:|---:|
| v1679 | 37 | 26 | 2 / 2 |
| v1688 | 37 | 26 | 0 / 0 |
| v1715 | 69 | 404 | 21 / 5 |

23 对胜负相反的样本来自 7 个训练根，包含守住原胜局和救回原败局两种方向。同根上的多条组合共用前缀及候选，训练采样按根归一，整个种子一起留出。动作编号是各自冻结学生的选项，不能作为跨模型的全局动作标签。 [v1679 完整后缀](../../../../../.tmp_v1679_late_onpolicy_ending_pairs_20261202/verification.json) · [v1688 完整后缀](../../../../../.tmp_v1688_late_after_first_ending_pairs_20261202/verification.json) · [v1715 完整后缀](../../../../../.tmp_v1715_fixed_student_branched_endings_20261202/verification.json)

补核到之前两批已有少量目标阶段整局后缀。v1679 在阶段 61 有一个起点（37730，决策 59607），原选项和沿用 Phi 两臂都无短期损失，但都未通关。v1688 在阶段 67 有两个起点（38604、38613），替代动作各少掉一命，但对应全部实测臂均完整通关。两个 71 起点的实测臂也都通关。这五个目标阶段起点有可复用的同结果对照，未发现同起点整局胜负相反的证据；R28 仍需补此前登记的 61、67 的低资源胜负配对。

## 既有动作排序的留出复算

对前节 23 个胜负相反配对，用保存的整颗种子折外分数复核终局排序头。终局收益沿用各训练脚本的定义，弃用纠错、直接沿用 Phi 的收益为 0。原动作模型重新做冻结推理。几何对照按实际首个物理动作的 32 帧余量排序。

| 排序依据 | 胜出动作排在前 | 平分 | 胜出动作排在后 |
|---|---:|---:|---:|
| 32 帧几何 | 4 | 9 | 10 |
| 原动作模型 | 13 | 0 | 10 |
| 只用整局标签的排序头 | 9 | 0 | 14 |
| 整局加实测短期辅助的排序头 | 7 | 0 | 16 |

两个历史原动作模型曾用其中 4 个训练根拟合。终局分数在各自排序头层面留出整根。在 3 个原动作模型也没拟合的根上，共 17 对，原动作模型、整局头、加入辅助的头分别排对 9、8、6 对。这是少量历史反例的回顾性结果，不能外推整局通关率。R28 保留原动作模型作为排序基准，优先核对新增原生胜负标签能否在独立训练根上改变正确选项；同根配对不作为独立证据重复计权。 [v1689 排序记录](../../../../../.tmp_v1689_late_horizon_auxiliary_fit_20261202/verification.json) · [v1716 排序记录](../../../../../.tmp_v1716_fixed_student_outcome_fit_20261202/verification.json)

## 记录身份

| 既存归档 | `results.json` SHA-256 |
|---|---|
| v1061 | `3d2a6599f5adc1041e52dc94358b5f754eeac2b5a2c5cf431f3a97f80e25a16f` |
| v1072 | `368973b86fe37111d54638b48cb1ed9647543f23f52401ebaf46b826fe7be9d9` |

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

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

controller = digest(Path('.tmp_v1038_terminal_group_update_20261130/initial.ts'))
assert controller == '9c09f373151be812c9b9e219d166e76036a2019bca7f96530bc3d54aa3d9249e'

def load(root):
    plan = read(root / 'plan.json')
    frames_to_hit = []
    saved = read(root / 'states.json')['states']
    source = read(root / 'baseline_verified.json')['cases']
    results = read(root / 'results.json')
    assert plan['choices'] == 36 and plan['forced_decisions'] == 16 and plan['decision_frames'] == 2
    assert len(saved) == len(source) == len(results['labels']) == 27
    assert all(all(case['equal'].values()) for case in source)
    states, bands, proofs = {}, defaultdict(dict), {}
    for state, case, label, planned in zip(saved, source, results['labels'], plan['states']):
        seed = state['seed']
        assert seed in range(36400, 36464)
        assert seed == case['seed'] == label['seed'] == planned['seed']
        assert planned['index'] == state['source_decisions'] and planned['shoot'] == state['shoot']
        folder = Path(state['folder'])
        name = folder / 'expected_observation.npy'
        assert digest(name) == state['observation_sha256']
        assert digest(folder / 'prefix.npy') == state['prefix_sha256']
        vector = np.load(name, allow_pickle=False)
        assert vector.shape == (522,)
        phase = vector[394:490].reshape(4,24)
        visible = phase[(phase[:,0] > .5) & (phase[:,1] > .5)]
        pattern = None
        if len(visible) == 1 and visible[0,3] > 0:
            x = visible[0]
            max_hp = round(float(x[3])*60000)
            pattern = (round(float(x[8])*512), max_hp, round(float(x[4])*max_hp))
            timer = round(float(x[5])*3600)
        else:
            timer = None
        assert state['frames'] == 2 * state['source_decisions']
        frames_to_hit.append(2 * (planned['hit_onset_index'] - state['source_decisions']))
        states[seed] = (pattern, timer, state, planned['hit_onset_index'])
        proofs[seed] = label
    for choice in range(36):
        for group in range(4):
            records = read(root / f'choice-{choice}-group-{group}.json')
            assert records['choice'] == choice and records['group'] == group
            for row in records['episodes']:
                seed = row['seed']
                assert seed in states and choice not in bands[seed]
                state = states[seed][2]
                branch = root / f'choice-{choice}-group-{group}' / f'campaign-{seed}'
                assert read(branch / 'episode.json') == row
                actual = row['forced_first_action']
                assert actual == (choice//2)*4 + state['shoot']*2 + choice%2
                assert row['mode'] == 'branch_probe' and row['forced_action_steps'] == 16
                assert row['warm_prefix']['frames'] == state['frames']
                assert row['warm_prefix']['folder'] == state['folder']
                assert row['checkpoint_sha256'] == controller and state['checkpoint_sha256'] == plan['reference_sha256']
                assert state['binary_sha256'] == plan['binary_sha256']
                assert row['visited_stages'] == [0,1,2,4,5,7]
                native = row['final_native_status']
                assert native['practice'] == native['retries'] == 0 and row['end'] != 'frame_cap'
                clear = native['cleared'] == 1 and native['supervisor'] == 9
                assert clear == row['normal_cleared'] == bool(proofs[seed]['scores'][choice])
                assert row['audio'] and all(all(a[k] == 0 for k in ('musicMode','playSounds','musicVolume','sfxVolume')) for a in row['audio'])
                if clear and actual % 2 == 0 and state['state']['bombs_remaining'] == 0:
                    archive = branch / 'trajectory.npz'
                    assert digest(archive) == row['trajectory_sha256']
                    with np.load(archive, allow_pickle=False) as trace:
                        assert np.all(trace['action'][:min(16, row['decisions'])] == actual)
                bands[seed][choice] = (actual, clear)
    assert all(len(v) == 36 for v in bands.values())
    print('source',root.name,digest(root / 'results.json'), len(states), int(sum(sum(ok for a, ok in v.values()) for v in bands.values())))
    print('lead',root.name,min(frames_to_hit),float(np.median(frames_to_hit)),max(frames_to_hit))
    return states, bands

later, later_actions = load(Path('.tmp_v1061_extended_branch_teacher_20261130'))
early, early_actions = load(Path('.tmp_v1072_earlier_branch_teacher_20261130'))
assert set(later) == set(early)
table = defaultdict(Counter)
wins = defaultdict(list)
for seed in sorted(later):
    le, ta, old, hit = later[seed]
    ea, tb, first, hit_early = early[seed]
    assert hit == hit_early
    assert first['source_record_sha256'] == old['source_record_sha256'] and first['trajectory_sha256'] == old['trajectory_sha256']
    prefix = np.load(Path(first['folder']) / 'prefix.npy', allow_pickle=False)
    full = np.load(Path(old['folder']) / 'prefix.npy', allow_pickle=False)
    assert len(prefix) < len(full) and np.array_equal(prefix, full[:len(prefix)])
    s = table[(ea[0] if ea else None, le[0] if le else None)]
    s['seeds'] += 1
    a, b = early_actions[seed], later_actions[seed]
    a = {action: clear for action, clear in a.values()}
    b = {action: clear for action, clear in b.values()}
    matching = a.keys() & b.keys()
    stock = [int(first['state']['bombs_remaining']),int(old['state']['bombs_remaining'])]
    s['equal_full_physical_action'] += len(matching)
    s['earlier_choices_won'] += sum(a.values())
    s['later_choices_won'] += sum(b.values())
    s['earlier_roots_rescued'] += any(a.values())
    s['later_roots_rescued'] += any(b.values())
    for action in matching:
        if a[action] and not b[action]:
            s['early_only'] += 1
        elif b[action] and not a[action]:
            s['late_only'] += 1
        elif a[action]:
            s['both_win'] += 1
        if action % 2 == 0 and stock == [0,0]:
            s['no_bomb_trials'] += 1
            s['no_bomb_early_only'] += a[action] and not b[action]
            s['no_bomb_late_only'] += b[action] and not a[action]
            s['no_bomb_both_win'] += a[action] and b[action]
    if ea == le and ea and ea[0] in (67,71):
        ew = {value[0]//4 for value in early_actions[seed].values() if value[0]%2 == 0 and value[1]}
        lw = {value[0]//4 for value in later_actions[seed].values() if value[0]%2 == 0 and value[1]}
        if ew:
            wins[ea[0], 'early'].append(ew)
        if lw:
            wins[ea[0], 'late'].append(lw)
        print('seed',seed,ea[0],tb,ta,int(first['frames']),int(old['frames']),stock,
              first['state']['player_power'],old['state']['player_power'], sorted(ew),sorted(lw))
for key,cnt in table.items():
    print('paired',key,dict(cnt))
for pair, contexts in wins.items():
    print('common_winning_move',pair,len(contexts),sorted(set.intersection(*contexts)))
'@ | python -
```

### 阶段 61 后缀复算

```powershell
@'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from tools.rl.v904_logic_learning import action_mask

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

runs = [
    ('early', '.tmp_v1072_earlier_branch_teacher_20261130', 64, '368973b86fe37111d54638b48cb1ed9647543f23f52401ebaf46b826fe7be9d9'),
    ('late', '.tmp_v1061_extended_branch_teacher_20261130', 8, '3d2a6599f5adc1041e52dc94358b5f754eeac2b5a2c5cf431f3a97f80e25a16f'),
]
seeds = {36440, 36451, 36458}
result = {}
for tag, directory, lead, expected in runs:
    root = Path(directory)
    assert digest(root / 'results.json') == expected
    config = read(root/'plan.json')
    planned = {r['seed']:r for r in config['states'] if r['seed'] in seeds}
    states = {r['seed']:r for r in read(root/'states.json')['states'] if r['seed'] in seeds}
    verified = {r['seed']:r for r in read(root/'baseline_verified.json')['cases'] if r['seed'] in seeds}
    labels = {r['seed']:r for r in read(root/'results.json')['labels'] if r['seed'] in seeds}
    assert set(planned)==set(states)==set(verified)==set(labels)==seeds
    expected_obs, native_hit = {}, {}
    for seed, state in states.items():
        assert all(verified[seed]['equal'].values())
        assert state['state']['bombs_remaining']==0 and state['state']['lives_remaining']==0
        assert state['binary_sha256']==config['binary_sha256'] and state['checkpoint_sha256']==config['reference_sha256']
        f=Path(state['folder'])
        assert digest(f/'prefix.npy')==state['prefix_sha256']
        assert digest(f/'expected_observation.npy')==state['observation_sha256']
        expected_obs[seed]=np.load(f/'expected_observation.npy',allow_pickle=False)
        src=Path(state['source'])
        if src.is_file():
            src=src.parent
        assert digest(src/'trajectory.npz')==state['trajectory_sha256']
        assert digest(src/'episode.json')==state['source_record_sha256']
        hit=planned[seed]['hit_onset_index']
        native_hit[seed]=2*hit
        assert native_hit[seed]-state['frames']==lead
    summary={seed:Counter() for seed in seeds}
    rows={}
    for choice in range(0,36,2):
        for group in range(4):
            bundle = read(root/f'choice-{choice}-group-{group}.json')
            for row in bundle['episodes']:
                seed=row['seed']
                if seed not in seeds:
                    continue
                state=states[seed]
                arm=root/f'choice-{choice}-group-{group}'/f'campaign-{seed}'
                assert row==read(arm/'episode.json')
                assert row['checkpoint_sha256']=='9c09f373151be812c9b9e219d166e76036a2019bca7f96530bc3d54aa3d9249e'
                assert row['warm_prefix']['frames']==state['frames'] and row['warm_prefix']['folder']==state['folder']
                assert row['decision_frames']==2 and row['forced_action_steps']==16
                action=choice//2*4+state['shoot']*2
                assert row['forced_first_action']==action and action%2==0
                assert not labels[seed]['scores'][choice] and not row['normal_cleared']
                assert row['final_native_status']['practice']==row['final_native_status']['retries']==0
                assert row['final_native_status']['cleared']==0 and row['end']!='frame_cap'
                assert row['audio'] and all(not a[k] for a in row['audio'] for k in ('musicMode','playSounds','musicVolume','sfxVolume'))
                archive=arm/'trajectory.npz'
                assert digest(archive)==row['trajectory_sha256']
                with np.load(archive,allow_pickle=False) as q:
                    feat,frames,actions,masks,death,bombs=(q[k] for k in ('features','frame','action','mask','native_deaths_delta','native_bombs_spent'))
                    assert np.all(q['stage']==7)
                assert np.all(np.diff(frames)==2) and frames[0]==state['frames']+2
                assert np.array_equal(feat[0],expected_obs[seed])
                forced=min(16,len(frames))
                assert np.all(actions[:forced]==action) and np.all(masks[:forced]==action_mask(action))
                assert not bombs.any()
                v=feat[:,394:490].reshape(-1,4,24)
                boss=(v[:,:,0]>.5)&(v[:,:,1]>.5)
                main_v=v[np.arange(len(v)),boss.argmax(1)]
                main=np.where(boss.sum(1)==1,np.rint(main_v[:,8]*512).astype(int),-1)
                assert main[0]==61
                losses=np.flatnonzero(death>0)
                assert len(losses)==1
                died=int(losses[0])
                active=(feat[:,8]>.5)|(feat[:,11]>.5)
                candidate=np.flatnonzero(active & np.r_[feat[1:,10]>.5,False])
                hits=candidate[(died-candidate>=0)&(died-candidate<17)]
                assert len(hits)==1
                hit=int(hits[0])
                elapsed=int(frames[hit]-2)-native_hit[seed]
                diff=np.flatnonzero((main[:hit+1]>=0)&(main[:hit+1]!=61))
                new=int(main[diff[0]]) if len(diff) else None
                s=summary[seed]
                s['arms']+=1
                s['avoid_original_band']+=elapsed>16
                s['survive_96']+=elapsed>96
                s['survive_256']+=elapsed>256
                s['survive_512']+=elapsed>512
                s['exit61_before_hit']+=new is not None
                s[f'die_in_{main[hit]}']+=1
                if new is not None:
                    prefix=np.load(Path(state['folder'])/'prefix.npy',allow_pickle=False)
                    assert prefix.ndim==1 and len(prefix)==state['frames']
                    assert main[hit]==67 and np.any(main[:hit]==67)
                    k67=int(np.flatnonzero(main[:hit]==67)[0])
                    clock=np.rint(main_v[:,5]*3600).astype(int)
                    for pre in (96,64,32):
                        i=hit-pre//2
                        if i<k67 or not ((main[i:hit+1]==67)&active[i:hit+1]&(feat[i:hit+1,3]==0)).all():
                            continue
                        origin=int(frames[i]-2)
                        complete=np.concatenate([prefix, masks[:i].repeat(2)]).astype('<u2')
                        assert len(complete)==origin
                        print('handoff 61 to 67',tag,seed,'initial_action',action,'native_frame',origin,
                              'lead',pre,'boss_timer',int(clock[i]),'hit_clock',int(clock[hit]),
                              'positive16',int((feat[i,339:393:3]>0).sum()),
                              'prefix_u16le',sha256(complete.tobytes()).hexdigest(),
                              'obs_f32le',sha256(feat[i].astype('<f4').tobytes()).hexdigest(),flush=True)
                rows[seed,action]=(elapsed,new,int(main[hit]))
    assert len(rows)==len(seeds)*18 and all(s['arms']==18 for s in summary.values())
    result[tag]=rows
    print(tag,'summary', {s:dict(c) for s,c in sorted(summary.items())},flush=True)
    for seed in sorted(seeds):
        local=sorted([(elapsed,a,new,end) for (s,a),(elapsed,new,end) in rows.items() if s==seed],reverse=True)
        print(tag,seed,'hit_delay_range',(min(z[0] for z in local),max(z[0] for z in local)),'best',local[:3],flush=True)
eligible=result['early'].keys() & result['late'].keys()
print('matched physical inputs',len(eligible), 'first hit >96 frames only early / only late / both',tuple(sum(pred(result['early'][k][0]>96,result['late'][k][0]>96) for k in eligible) for pred in (lambda a,b:a and not b,lambda a,b:b and not a,lambda a,b:a and b)))
'@ | python -
```

### 低资源教师原生对照复算

```powershell
@'
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from tools.rl.v904_logic_learning import action_mask

def read(path): return json.loads(path.read_text(encoding='utf-8'))
def digest(path): return sha256(path.read_bytes()).hexdigest()

cases=[
    ('.tmp_v1703_diverse_6b_resource_teacher_20261202','seed-38911',38911,((61,118238,50554,54),(67,121192,50652,58))),
    ('.tmp_v1693_low_stock_teacher_takeover_20261202','takeover-7',38605,((61,119216,50719,22),(67,121470,50791,58))),
]
for directory,run,seed,points in cases:
    root=Path(directory)
    folder=root/run
    proof=read(root/'verification.json')
    row=next(r for r in proof['rows'] if r.get('seed')==seed or (seed==38605 and r['takeover_stage']==7))
    ep=read(folder/'episode.json')
    assert proof['training_only'] and digest(folder/'episode.json')==row['episode_sha256']
    assert ep['seed']==seed and ep['warm_prefix']['frames']==0 and ep['visited_stages']==[0,1,2,4,5,7]
    native=ep['final_native_status']
    assert native['cleared']==1 and native['supervisor']==9 and native['practice']==native['retries']==0
    assert digest(folder/'independent-audit'/'verification.json')==row['replay_sha256']
    source=read(folder/'matched-prefix.json')
    trace=folder/'trajectory.npz'
    old=Path(source['source'])
    assert digest(trace)==ep['trajectory_sha256']
    for field,n in [('source_episode_sha256','episode.json'),('source_trajectory_sha256','trajectory.npz')]:
        assert digest(old/n)==source[field]
    base=read(old/'episode.json')['final_native_status']
    assert base['cleared']==0 and base['practice']==base['retries']==0
    with np.load(trace,allow_pickle=False) as teacher,np.load(old/'trajectory.npz',allow_pickle=False) as phi:
        n=source['controls_before_6B']
        assert np.array_equal(teacher['mask'][:n],phi['mask'][:n])
        assert np.array_equal(teacher['features'][:n+1],phi['features'][:n+1,:522])
        for phase,frame,serial,action in points:
            q=folder/'query_labels'/f'q-{serial}'
            labels=read(q/'outcomes.json')
            assert labels['origin_frame']==frame and labels['selected_forced_action']==action and labels['query_horizon_frames']==96
            obs=q/'observation.npy'
            assert digest(obs)==labels['observation_sha256']
            vector=np.load(obs,allow_pickle=False)
            assert np.rint(vector[402]*512)==phase and vector[2]==0.25 and vector[3]==0
            i=frame//2
            assert teacher['frame'][i]==frame+2 and np.array_equal(vector,teacher['features'][i])
            assert np.all(teacher['action'][i:i+4]==action) and np.all(teacher['mask'][i:i+4]==action_mask(action))
            assert np.all(teacher['teacher_corrected'][i:i+4]==1)
            first=labels['cases'][0]
            picked=next(r for r in labels['cases'] if r['forced_action']==action)
            assert first['forced_action'] is None and first['score'][1:3]==[1,1]
            assert picked['score'][1:3]==[0,0] and picked['decisions']==48 and action%2==0
            assert picked['final_state']['deaths']==first['final_state']['deaths']-1
            safe=[r['forced_action'] for r in labels['cases'][1:] if r['forced_action']%2==0 and r['score'][1:3]==[0,0]]
            print(seed,phase,frame,int(round(float(vector[399])*3600)),action,len(safe),digest(q/'outcomes.json'),labels['observation_sha256'],flush=True)
print('Four same-state 96-frame teacher query observations and executed 8-frame controls verified.')
'@ | python -
```

### 已有学习标签的阶段覆盖复算

```powershell
@'
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return sha256(p.read_bytes()).hexdigest()

roots=Path('.tmp_v1706_expanded_6b_repair_examples_20261202')
report=read(roots/'verification.json')
assert report['training_only'] and sha(roots/'local_actions.npz')==report['data_sha256']
with np.load(roots/'local_actions.npz',allow_pickle=False) as t:
    assert set(t['seed'])==set(report['seeds'])
    x=t['features']; seed=t['seed']; index=t['source_index']
    phase=np.rint(x[:,402]*512).astype(int)
    for a,b in [(38911,118238),(38911,121192),(38605,119216),(38605,121470)]:
        print('v1706 membership',a,b,np.flatnonzero((seed==a) & (index==b//2)).tolist(),flush=True)
    print('v1706 phase support',dict(Counter(phase)),flush=True)

root=Path('.tmp_v1715_fixed_student_branched_endings_20261202')
audit=read(root/'verification.json')
assert audit['training_only']
totals=0
for row in audit['rows']:
    phases, observed=set(),Counter()
    for arm in row['arms']:
        e=Path(arm['source'])/'episode.json'
        source=e.with_name('trajectory.npz')
        assert sha(e)==arm['episode_sha256']
        rec=read(e)
        assert sha(source)==rec['trajectory_sha256'] and rec['seed']==row['seed']
        st=rec['final_native_status']
        assert st['practice']==st['retries']==0
        assert bool(st['cleared']==1 and st['supervisor']==9)==arm['normal_cleared']
        with np.load(source, allow_pickle=False) as q:
            x=q['features'][0,394:490].reshape(4,24)
        keep=(x[:,0]>.5)&(x[:,1]>.5)
        phases.add(int(round(x[keep][0,8]*512)) if keep.sum()==1 else -1)
        observed['cleared']+=arm['normal_cleared']
        observed['failed']+=not arm['normal_cleared']
        totals+=1
    assert len(phases)==1
    print('v1715',row['seed'],row['branch_index'],phases.pop(),row['source_student_clear'],dict(observed),flush=True)
assert totals==audit['actual_complete_replays']
'@ | python -
```

### 历史风险监督版首次按键分歧复算

```powershell
@'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return sha256(p.read_bytes()).hexdigest()

root=Path('.tmp_v1702_late_teacher_formal_development_20261202')
report=read(root/'verification.json')
history=Path('.tmp_v1008_phase_feature_training_20261130/masked/development')
allowed=set(read(Path('configs/normal/stability_expanded_protocol.json'))['development_roots'])
assert report['actual_native_full_replays']==len(report['rows'])==len(allowed)==32
assert {r['seed'] for r in report['rows']}==allowed

def load(base,expected,model):
    record=base/'episode.json'
    assert sha(record)==expected
    ep=read(record); archive=base/'trajectory.npz'
    assert ep['checkpoint_sha256']==model and sha(archive)==ep['trajectory_sha256']
    s=ep['final_native_status']
    assert ep['warm_prefix'] is None and ep['start_stage']==0
    assert ep['visited_stages']==[0,1,2,4,5,7] and s['practice']==s['retries']==0
    assert ep['normal_cleared']==bool(s['cleared']==1 and s['supervisor']==9)
    with np.load(archive,allow_pickle=False) as f:
        out={k:f[k] for k in ('frame','features','mask','stage','action','native_deaths_delta','native_bombs_spent')}
        if 'reference_action' in f:
            out.update({k:f[k] for k in ('reference_action','remaining_before','option_decision','option')})
    assert (np.diff(out['frame'])==2).all() and out['frame'][0]==2
    return ep,out

def positions(x):
    p=x[:,394:490].reshape(-1,4,24)
    main=(p[:,:,0]>.5)&(p[:,:,1]>.5)
    full=p[np.arange(len(x)),main.argmax(1)]
    sub=np.where(main.sum(1)==1,np.rint(full[:,8]*512),-1).astype(int)
    timer=np.rint(full[:,5]*3600).astype(int)
    return sub,timer

firsts={kind:Counter() for kind in ('loss','win','both_lose')}
for row in report['rows']:
    seed=row['seed']; name=f'campaign-{seed}'
    candidate,cur=load(root/'campaigns'/name,row['source_record_sha256'],report['checkpoint_sha256'])
    baseline,old=load(history/name,row['baseline_record_sha256'],candidate['reference_sha256'])
    assert baseline['normal_cleared']==row['Phi_clear'] and candidate['normal_cleared']==row['native_clear']
    idx=int(np.flatnonzero(cur['stage']==7)[0])
    assert idx==int(np.flatnonzero(old['stage']==7)[0])==row['exact_controls_before_6B']
    assert np.array_equal(cur['mask'][:idx],old['mask'][:idx])
    assert np.array_equal(cur['features'][:idx+1,:522],old['features'][:idx+1])
    n=min(len(cur['frame']),len(old['frame']))
    diff=np.flatnonzero(cur['mask'][:n]!=old['mask'][:n])
    if not len(diff):
        assert len(cur['frame'])==len(old['frame']) and row['Phi_clear']==row['native_clear']
        firsts['win' if row['Phi_clear'] else 'both_lose']['unchanged']+=1
        continue
    i=int(diff[0])
    assert np.array_equal(cur['features'][:i+1,:522],old['features'][:i+1])
    assert cur['reference_action'][i]==old['action'][i]
    phase,clock=positions(cur['features'][idx:])
    j=i-idx
    kind='loss' if seed in report['regressions'] else 'win' if row['Phi_clear'] else 'both_lose'
    firsts[kind][int(phase[j])]+=1
    if kind!='loss':
        continue
    option_i=int(np.flatnonzero((cur['option_decision'][:i+1]!=0)&(cur['option'][:i+1]!=0))[-1])
    x=cur['features'][i]
    g16=x[339:393:3]; g32=x[522:576:3]
    a,b=int(cur['action'][i]),int(old['action'][i])
    short_ok=(float(g16[b//4]),float(g16[a//4]))
    long_ok=(float(g32[b//4]),float(g32[a//4]))
    c_trace=cur['features']
    deadc=np.flatnonzero(cur['native_deaths_delta'][i:]>0)+i
    deado=np.flatnonzero(old['native_deaths_delta'][i:]>0)+i
    base_sub,_=positions(old['features'][idx:])
    print('regression',seed,'frame',2*i,'phase',int(phase[j]),'clock',int(clock[j]),'option_start_frame',2*option_i,
          'old_new_action',(b,a),'geom16/32',(short_ok,long_ok),'life_bomb',(float(x[2])*4,float(x[3])),
          'first_death_original_candidate',((2*(int(deado[0])-i),int(base_sub[deado[0]-idx])) if len(deado) else None,
                                           (2*(int(deadc[0])-i),int(phase[deadc[0]-idx])) if len(deadc) else None),
          'deltas_96_after',tuple(int(f[i:i+48].sum()) for f in (old['native_deaths_delta'],cur['native_deaths_delta'],old['native_bombs_spent'],cur['native_bombs_spent'])),
          'last_before_failure',(int(phase[deadc[-1]-idx]),int(clock[deadc[-1]-idx])) if len(deadc) else None,
          flush=True)
print('counts', {k:dict(v) for k,v in firsts.items()}, 'sha',sha(root/'verification.json'))
'@ | python -
```

### 短期一致配对与动作排序复算

```powershell
@'
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import torch

def read(path): return json.loads(path.read_text(encoding='utf-8'))
def sha(path): return sha256(path.read_bytes()).hexdigest()

def ranking_inputs(prefix, fit, parent_file, short_name, source_fit):
    folder = Path(fit)
    plan_file = read(folder/'plan.json')
    report = read(folder/'verification.json')
    upstream = read(Path(parent_file).parent/'plan.json')
    assert report['training_only'] and upstream['training_only'] and plan_file['training_only']
    assert sha(Path(parent_file))==plan_file['parent_sha256']
    parent=torch.jit.load(parent_file,map_location='cpu').eval()
    primary = folder/('terminal_targets.npz' if prefix=='1715' else 'audited_targets.npz')
    assert sha(primary)==report.get('data_sha256',report.get('target_sha256'))
    with np.load(primary,allow_pickle=False) as content:
        targets={k:content[k] for k in content.files}
    seeds=targets['seed' if prefix=='1715' else 'root']
    folds=plan_file.get('whole_terminal_fold_roots',plan_file.get('fold_root_sets'))
    assert len(set(s for fold in folds for s in fold)) == sum(map(len,folds))
    assert {s for fold in folds for s in fold}==set(seeds)
    table={(int(s),int(i),int(o)):k for k,(s,i,o) in enumerate(zip(seeds,targets['index'],targets['option']))}
    assert len(table)==len(seeds)
    paths={name:folder/(name+('_held.npy' if prefix=='1715' else '_out_of_fold.npy')) for name in ('terminal',short_name)}
    predictions={name:np.load(path,allow_pickle=False) for name,path in paths.items()}
    expected_scores={
        '1679': {'terminal':'6fca8d8c1669500be6583d1f47e80ea596f3a23b79cefef17030ffc24594c413',
                 'horizon':'0d9a056023bfe4574a593fc02b35f53ed40f1df75d3b3f6322476a1c3cb513be'},
        '1715': {'terminal':'33b59697aed9715f5c6666bf16846afd1b616adb5e63c838d932ebddf27195b7',
                 'measured':'b7ca1bc8aa01fafc8d9525d8fd47843b948a55cc70191a1b2e86f40f712260c9'},
    }
    for name,values in predictions.items():
        assert sha(paths[name])==expected_scores[prefix][name]
        probs=values[:,:3]
        assert len(seeds)==len(probs) and np.allclose(probs.sum(1),1)
        labels=targets['label' if prefix=='1715' else 'normal']
        changed=labels!=1
        assert (np.sign(probs[:,2]-1.5*probs[:,0])[changed]==labels[changed]-1).sum()==report['models'][name]['held_direction_correct']
        print('held array',prefix,name,sha(paths[name]),flush=True)
    assert plan_file.get('sources',plan_file.get('proofs'))[source_fit]==sha(Path(source_fit)/'verification.json')
    return parent,targets,table,predictions,set(upstream['fitted_roots']),short_name

torch.set_num_threads(1)
ranking={
 '1679':ranking_inputs('1679','.tmp_v1689_late_horizon_auxiliary_fit_20261202',
                       '.tmp_v1673_late_teacher_fit_retry_20261202/local_risk.ts','horizon',
                       '.tmp_v1679_late_onpolicy_ending_pairs_20261202'),
 '1715':ranking_inputs('1715','.tmp_v1716_fixed_student_outcome_fit_20261202',
                       '.tmp_v1707_fixed_current_action_fit_20261202/include_current.ts','measured',
                       '.tmp_v1715_fixed_student_branched_endings_20261202'),
}

runs=(
    Path('.tmp_v1679_late_onpolicy_ending_pairs_20261202'),
    Path('.tmp_v1688_late_after_first_ending_pairs_20261202'),
    Path('.tmp_v1715_fixed_student_branched_endings_20261202'),
)
for run in runs:
    audit_file=run/'verification.json'
    audit,plan=read(audit_file),read(run/'plan.json')
    assert audit['training_only'] and plan['training_only']
    overall=Counter()
    metrics={mode:Counter() for mode in ('geom32','parent','terminal','aux')}
    per_seed={mode:{} for mode in metrics}
    exposed=set()
    phases=Counter()
    for row in audit['rows']:
        arm_data=[]
        orig=row['branch_index']*2
        for arm in row['arms']:
            path=Path(arm['source'])
            epfile=path/'episode.json'
            assert sha(epfile)==arm['episode_sha256']
            e=read(epfile); n=e['final_native_status']
            assert e['checkpoint_sha256']==plan['checkpoint_sha256'] and e['seed']==row['seed']
            assert e['forced_option']==arm['option'] and e['visited_stages']==[0,1,2,4,5,7]
            assert e['end']!='frame_cap' and e['warm_prefix']['frames']==orig and n['practice']==n['retries']==0
            assert bool(n['cleared']==1 and n['supervisor']==9)==e['normal_cleared']==arm['normal_cleared']
            assert e['audio'] and all(all(not a[k] for k in ('musicMode','playSounds','musicVolume','sfxVolume')) for a in e['audio'])
            review=path.parent.parent/f"audit-{arm['option']:02d}"/'verification.json'
            assert sha(review)==arm['independent_replay_sha256']
            silent=read(review)
            assert silent['all_replayed576_equal'] and silent['native_final_equal']
            assert silent['all_actual72_inputs_equal'] and silent['all_option_memory_equal']
            assert silent['source_record_sha256']==arm['episode_sha256'] and silent['source']==arm['source']
            trace=path/'trajectory.npz'
            assert sha(trace)==e['trajectory_sha256']
            with np.load(trace,allow_pickle=False) as q:
                x=q['features']
                frames=q['frame']
                assert frames[0]==orig+2 and len(frames)==arm['controls'] and np.all(np.diff(frames)==2)
                stages=q['stage']
                assert np.all(stages==7)
                death=q['native_deaths_delta']
                spent=q['native_bombs_spent']
                action=q['action']
                if len(x)>48:
                    # Observation row 48 is the native state after 48 two-frame decisions.
                    dying=np.flatnonzero(x[:49,10]>.5)
                    marks=(int(death[:48].sum()),int(spent[:48].sum()),int(dying[0]) if len(dying) else -1)
                else:
                    marks=None
                arm_data.append(dict(option=arm['option'], win=arm['normal_cleared'],first=x[0].copy(),
                                     controls=action[:4].tolist(), score=tuple(arm['measured_short_native_score'][:5]),actual96=marks))
        assert all(np.array_equal(arm_data[0]['first'],a['first']) for a in arm_data)
        x=arm_data[0]['first'][394:490].reshape(4,24)
        bosses=(x[:,0]>.5)&(x[:,1]>.5)
        phase=int(round(float(x[bosses][0,8])*512)) if bosses.sum()==1 else -1
        phases[phase]+=1
        if phase in (61, 67, 71):
            print('critical phase',row['seed'],row['branch_index'],phase,row['actual_student_option'],row['source_student_clear'],
                  [(a['option'],a['win'],a['score'],a['actual96']) for a in arm_data],flush=True)

        tag=run.name[6:10]
        input_rank=ranking.get(tag)
        if input_rank:
            proposer,targets,table,preds,trained_sources,shortname=input_rank
            vector=arm_data[0]['first']
            feature=torch.from_numpy(vector.copy()).unsqueeze(0)
            with torch.inference_mode():
                prior=proposer.reference(feature[:,:522])[0]
                logits=proposer.option_logits(feature,prior)[0][0].numpy()
            baseline=next(arm for arm in arm_data if arm['option']==0)
            for arm in arm_data:
                arm['geom32']=float(vector[522+3*(arm['controls'][0]//4)])
                arm['parent']=float(logits[arm['option']])
                if arm['option']==0:
                    arm['terminal']=arm['aux']=0.
                    continue
                key=(row['seed'],row['branch_index'],arm['option'])
                if key not in table:
                    continue
                k=table[key]
                assert np.array_equal(targets['x'][k],vector)
                target=targets['normal' if tag=='1679' else 'label'][k]
                assert target==int(arm['win'])-int(baseline['win'])+1
                arm['terminal']=float(preds['terminal'][k,2]-1.5*preds['terminal'][k,0])
                arm['aux']=float(preds[shortname][k,2]-1.5*preds[shortname][k,0])

        local=Counter()
        witnesses=[]
        for left,right in combinations(arm_data,2):
            if left['controls']==right['controls']:
                local['same_initial_input']+=1
                continue
            local['distinct_input_pairs']+=1
            different_ending=left['win']!=right['win']
            same_short=left['score']==right['score']
            same_actual=left['actual96'] is not None and left['actual96']==right['actual96']
            local['short_equal']+=same_short
            local['actual96_equal']+=same_actual
            local['short_equal_different_ending']+=same_short and different_ending
            local['actual96_equal_different_ending']+=same_actual and different_ending
            local['both_equal_different_ending']+=same_short and same_actual and different_ending
            if same_short and same_actual and different_ending:
                win,lose=(left,right) if left['win'] else (right,left)

                if input_rank:
                    for mode in ('geom32','parent','terminal','aux'):
                        if mode not in win or mode not in lose:
                            metrics[mode]['missing']+=1
                            continue
                        gap=win[mode]-lose[mode]
                        result='tie' if abs(gap)<1e-7 else 'correct' if gap>0 else 'wrong'
                        metrics[mode][result]+=1
                        per_seed[mode].setdefault(row['seed'],Counter())[result]+=1
                    if row['seed'] in trained_sources:
                        exposed.add(row['seed'])

                witnesses.append((win['option'],lose['option'],win['score'],win['actual96']))
        overall.update(local)
        overall['arms']+=len(arm_data)
        overall['origins_with_conflicts']+=bool(witnesses)
        if witnesses:
            print('witness',run.name,row['seed'],row['branch_index'],phase,row['actual_student_option'],row['source_student_clear'],len(witnesses),witnesses[:3],flush=True)
    assert overall['arms']==audit['actual_complete_replays']
    print(run.name,'SHA',sha(audit_file),'summary',dict(overall),'origin_phase',dict(sorted(phases.items())),flush=True)
    if run.name[6:10] in ranking:
        print('rank',run.name[6:10],{k:dict(v) for k,v in metrics.items()},
              'parent exposed roots',sorted(exposed),'by-root',per_seed,'macro',
              {m:round(float(np.mean([(c['correct']+.5*c['tie'])/sum(c.values()) for c in roots.values()])),4)
               for m,roots in per_seed.items() if roots},flush=True)

'@ | python -
```

