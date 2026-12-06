# NORM-R28 · 捡 P、Boss 输出和逃生路线

2026-12-02 研究端根据用户观看 40226 回放后的意见签发。本工单优先验证三类行为。先做相同原生起点的单项对照，保留能减少丢命或 Bomb 并带来真实终局收益的做法。NORM-R27-A 继续收取已有试验的最小回执。

## 本机执行结果

2026-12-04 按用户直接执行授权，在本机静音的 WSL 原生逻辑环境采集并训练。本次未使用开发、保留或最终种子。

| 采集或训练 | 已核验结果 |
|---|---|
| 40209 原路径 | 118836 帧状态、64 帧原始后缀与原生终局一致 |
| 阶段 61 原败局 | 两个起点共 57 条完整后缀，零通关 |
| 阶段 67、71 | 94 条完整后缀，三个救回和三个回退动作 |
| 阶段 61 原胜局 | 30 条完整后缀，一个回退动作 |
| Power、Boss 输出 | 四个同起点的 240 帧窗口配对，共 8 条独立原生重放 |
| 路线模型 | 181 个完整终局标签，5,850 次实际梯度更新，整根留出零救回、零回退，5/10 与原 Phi 相同 |

三组完整后缀全部进行独立 576 维原生重放。另检查 378 份私有配置的声音四项均为零。路线模型冻结在 `.tmp_norm_r28_route_fit_20261204/route.ts`，SHA `76480817b63649ce125d5ccc3180ad518984db3e8081415ac004fdaccbd7b908`。没有替换保留策略，正式开发最好仍为 26/32。 [训练结果](../../../../../.tmp_norm_r28_route_fit_20261204/verification.json) · [阶段 61](../../../../../.tmp_norm_r28_61_20261204/verification.json) · [阶段 67、71](../../../../../.tmp_norm_r28_67_71_20261204/verification.json) · [资源窗口](../../../../../.tmp_norm_r28_resources_20261204/verification.json)

## 训练端执行顺序

1. 核验随工单转交的原生起点索引、训练端的引擎和源轨迹，并完成静音配置。实现下方入口。先复验同前缀 Phi 的原生状态、输入和终局，确认所用的道具、敌机和事件查询能取得实际数据。 [原生起点索引](R28_NATIVE_ORIGINS_40200.json)
2. 从索引执行捡 P、Boss 输出和撤离的同起点配对，按各项窗口定义逐项留回执。保留原胜局和原败局，以及成功、回退和无效的路线。某个接口不足时先完成能独立验证的其它项，并注明缺失证据。
3. 以原生配对为标签，在训练专用根上区分路线选择与介入时机。记录留出根上的实际首个输入分歧、救回、回退和完整通关。通过开发资格才申请新最终面板。所有总结保留对应模型、源码和结果 SHA。

## 先验一条原生基准

首个核对用阶段 61 的原始败局 40209，固定起点为原生 118836 帧。复用 v1508 的关卡入口校验、按键前缀恢复和 `CampaignLogicEnv` 的 576 维观察。先核对索引、记录、前缀、观察、引擎和游戏数据身份，再从自然开局恢复。逐步复核原始后缀剩余 64 帧、终局原生状态和静音。此命令验证冻结原始路径的重放。

从训练端仓库根目录运行以下命令。若第二步在训练端运行失败，回执附实际命令、退出码、首个失败的断言和引擎日志位置。可以先发第一步结果作为资产回执。

```powershell
$normR28Preflight = @'
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
import socket
from pathlib import Path

import numpy as np

def digest(data):
    return sha256(data).hexdigest()

def file_hash(path):
    return digest(path.read_bytes())

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

parser=argparse.ArgumentParser()
parser.add_argument('--native', action='store_true')
parser.add_argument('--binary', type=Path)
parser.add_argument('--game', type=Path)
parser.add_argument('--out', type=Path)
args=parser.parse_args()
paths=list(Path('Document/Update/Alpha/v9.0.0').glob('2026-12-02*/R28_NATIVE_ORIGINS_40200.json'))
assert len(paths)==1
index_file=paths[0]
assert file_hash(index_file)=='72e3ca902e5523d506d9282c1b27f26f8be0a74e96f42872b633b9cc52c2cc70'
index=read(index_file)
assert index['training_only'] and index['team']==0 and index['decision_frames']==2
choice=next(v for v in index['origins'] if v['seed']==40209 and v['native_frame']==118836)
root=Path(index['cohort'])
assert file_hash(root/'plan.json')==index['cohort_plan_sha256']
assert file_hash(root/'verification.json')==index['cohort_verification_sha256']
plan=read(root/'plan.json')
assert plan['training_only'] and 40209 in plan['seeds'] and 40209 not in plan['known_seeds_excluded_from_allocation']
src=index['sources']['40209']
folder=Path(src['directory'])
epfile=folder/'episode.json'
npz=folder/'trajectory.npz'
assert file_hash(epfile)==src['episode_sha256']
assert file_hash(npz)==src['trajectory_sha256']
episode=read(epfile)
assert episode['trajectory_sha256']==src['trajectory_sha256']
assert episode['checkpoint_sha256']==index['phi_checkpoint_sha256']
assert episode['reference_sha256']==index['phi_reference_sha256']
assert episode['binary_sha256']==index['simulator_sha256']
assert episode['warm_prefix'] is None and episode['start_stage']==0 and episode['natural_start']
assert episode['visited_stages']==[0,1,2,4,5,7]
final=episode['final_native_status']
assert not final['practice'] and not final['retries']
with np.load(npz,allow_pickle=False) as q:
    arrays={name:q[name] for name in ('features','frame','action','mask','stage')}
i=choice['decision_index']
frame=choice['native_frame']
assert arrays['frame'][i-1]==frame==2*i and arrays['frame'][i]==frame+2
assert np.all(np.diff(np.r_[0,arrays['frame'][:i+1]])==2)
assert arrays['stage'][i]==choice['stage_id']==7
original=arrays['features'][i].astype('<f4')
assert original.shape==(576,)
assert int(round(float(original[402])*512))==choice['boss']['main_ecl_subroutine']==61
assert original[3]==0
assert int(arrays['action'][i])==choice['reference_action']
assert int(arrays['mask'][i])==choice['reference_input_mask']
prefix=arrays['mask'][:i].astype('<u2').repeat(2)
assert len(prefix)==frame and digest(prefix.tobytes())==choice['prefix_u16le_sha256']
assert digest(original.tobytes())==choice['observation_f32le_sha256']
proof={'seed':40209,'origin_native_frame':frame,'decision_index':i,
       'input_prefix_u16le_sha256':choice['prefix_u16le_sha256'],
       'observation_f32le_sha256':choice['observation_f32le_sha256']}
assert int(arrays['frame'][-1])==episode['frames']==final['frame']==frame+64
proof['recorded_remaining_frames']=episode['frames']-frame
print(json.dumps({'offline_preflight':proof}),flush=True)
if not args.native:
    raise SystemExit(0)

assert args.binary and args.game and args.out
assert os.environ.get('SDL_AUDIODRIVER')=='dummy'
assert file_hash(args.binary)==index['simulator_sha256']
manifest=read(Path('Document/Update/Alpha/v4.1.0/evidence/WP00/assets.json'))
for name in ('th08.dat','thbgm.dat'):
    asset_id='game_data_th08' if name=='th08.dat' else 'game_data_thbgm'
    asset=next(a for a in manifest['assets'] if a['id']==asset_id)
    data=args.game/name
    assert data.stat().st_size==asset['size_bytes']
    checksum=sha256()
    with data.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024),b''):
            checksum.update(chunk)
    assert checksum.hexdigest()==asset['sha256']

from tools.rl.v1508_early_stage_paired_endings import RECIPE, restore
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import require_muted

assert asdict(RECIPE)==episode['recipe']
assert len(arrays['frame'])-i==32
with CampaignLogicEnv(args.binary,args.game,args.out) as env:
    state,observed,cooldown,native=restore(env,episode,arrays,i)
    cfg_before=require_muted(env.data)
    assert native['frame']==state['frame']==env.frames==frame
    assert not native['practice'] and not native['retries']
    assert state['stage']==7 and state['player_state']==choice['player_state']
    assert state['lives_remaining']==choice['life_stock'] and state['bombs_remaining']==choice['bombs']
    assert state['player_power']==choice['player_power']
    assert digest(observed.astype('<f4').tobytes())==choice['observation_f32le_sha256']
    for j in range(i,len(arrays['frame'])):
        action=int(arrays['action'][j])
        state,observed,cooldown,_,ending=env.fast_step(action,int(arrays['mask'][j]),cooldown,RECIPE,2)
        assert env.frames==arrays['frame'][j]
        if j+1<len(arrays['frame']):
            assert np.array_equal(observed,arrays['features'][j+1])
    cfg_after=require_muted(env.data)
    assert env.frames==episode['frames']
    assert ending==final, (ending, final)
    assert state==episode['final_state'], {k:(state[k],v) for k,v in episode['final_state'].items() if state[k]!=v}
proof.update(native_576_equal=True,matched_followup_frames=64,
             origin_native=native,final_native=ending,muted_before=cfg_before,muted_after=cfg_after,
             binary_sha256=index['simulator_sha256'],source_sha256=file_hash(epfile),
             host=socket.gethostname(),checked_at=datetime.now(timezone.utc).isoformat())
result=args.out/'r28-origin-verification.json'
with result.open('x',encoding='utf-8') as stream:
    json.dump(proof,stream,indent=2)
print(json.dumps(proof),flush=True)
'@

$normR28Preflight | python -
if ($LASTEXITCODE -ne 0) { throw "NORM-R28 offline asset preflight failed" }
$normR28Preflight | wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u - --native --binary .tmp_v1004_phase_release_20261130/th08-sim --game /root/v400-data/game --out .tmp_norm_r28_preflight_40209
if ($LASTEXITCODE -ne 0) { throw "NORM-R28 native baseline replay failed" }
```

本机按用户授权直接执行。原生结果保存在 `.tmp_norm_r28_preflight_40209_final/r28-origin-verification.json`，包含起点状态、64 帧后缀、原生终局和两次静音核验。复跑时使用新的输出目录。

## 研究端离线复算

读取研究端的 40226 演示轨迹，SHA-256 `fc54c261d63ffef52fdbdd3004a828e8674d52fde5523529537c3202a7b35ead` 与该局记录相等。冻结策略 SHA-256 为 `ec790bae74f7a552d29899b1981a66b5bf25d71ccbdb1aafff361f3d241a6f08`。轨迹有 63,776 次两帧决策，原生记录为完整通关。以下数字来自这一局。 [历史演示身份](../../../../../ASSET_SYNC.md#200-静音-normal-通关演示与本地回放)

| 观察项 | 研究端复算 |
|---|---|
| 未满 P | 第 1、2 关始终未满；第 3 关结束达到 128；6B 入场 117，11,982 / 13,978 次决策未满 |
| 射击键 | 全局 61,120 / 63,776 次按住；Boss 标签可见的 43,989 次中，42,155 次按住，约 95.8%；与 Phi 的射击位逐项相同 |
| Boss 水平站位 | Boss 标签可见时，4B 的绝对水平偏差中位数 12.7 像素、第 90 百分位 105.8 像素；6B 分别为 8.9、62.3 像素。这些是站位读数，实际命中和伤害需要另测 |
| 6B 死亡位置 | 帧 105340、113970、120366，纵坐标约 415、432、429；对应观测的 Bomb 都是 0。是否已失去可用出口要用同前缀动作分支核验 |

进一步对齐到三次原生受击状态切换。第一次受击前约 32 帧，18 个固定移动里有 9 个在现有 32 帧几何评分上高于安全阈值。到受击前约 16 帧，这个计数已归零。后两次受击前，固定移动评分仍给出若干正分选项，实际输入在受击决策上换成了短期几何评分为负的方向。一个对照应检验提早撤离，另一个应检验换向时复核退出方向。这些计数来自现有几何评分，路线能否安全脱离仍须原生分支实测。

补充复算显示，后两次死亡前一拍，两个时域都正的候选分别为 12 和 10 个，到实际受击决策都为零。同拍只拦有替代方向的危险换向，在本局零 Bomb 的 7,011 次活跃决策中触发零次。逃生臂首先比较提前约 32 帧保留退路的路线。若要覆盖丢 Bomb 的场景，还需先另采有 Bomb 时的 32 帧观测，并核验读取前后原生状态与帧号一致。 [完整复算与命令](RESEARCH_R28_ESCAPE_40226.md)

原始动作在三处受击前各 32 帧已经改变方向 4、2、3 次。首 8 帧有两处改变过物理输入。原策略本身须保留为独立对照，固定单段和多段使用等长的 32 帧控制窗。 [输入复算与重放入口](RESEARCH_R28_ESCAPE_SEQUENCE_40226.md)

补核 32 条 Phi 训练轨迹。11 个败局末次受击全部为零 Bomb、双时域正分方向为零，其中 9 局早 32 帧仍有正分方向。32 局均曾在 6B 满 P，末次死亡后均未恢复到满 P。优先对照 6B 末次致命受击前的多段路线和死亡后的 P 恢复，同时保留原胜局。另有 v1954 三个较早起点的 57 条固定动作对照，救回只出现在 40226，保留作历史对照。 [32 局原版轨迹与原生起点](RESEARCH_R28_COHORT_40200.md)

观测源码确认 394 维编码包含累计 P、Boss 标签、位置和截断生命值。现行 576 维策略没有掉落物类型和位置。已封存的对应引擎源码有 `ITEMS [offset [limit<=16]]` 只读分页，返回道具槽位、类型、状态、精确位置及计时，原生道具枚举区分小 P、大 P、满 P 和点道具。先由训练端验证实际运行的二进制在零推进观察中支持该命令。Boss 截断生命包含哨兵，测实际伤害时需按原生实体和同攻击阶段读取。现行动作风险编码给 18 个固定移动提供短时几何评分，32 帧附加观测按既有风险域启用。 [观测设计](../../../../../Document/Update/Alpha/v9.0.0/NORMAL_STABILITY_2026_11_30.md) · [双时域编码](../../../../../touhou_rl/training_arena/dual_horizon.py) · [实战观测范围](../../../../../touhou_rl/training_arena/campaign_logic.py)

## 训练端任务

**范围**　由训练端执行代理在新文件 `tools/rl/normal_r28_behavior_probe.py` 编写采样及审计入口，优先复用原生共享控制、只读道具与敌机接口、几何搜索和独立重放工具。最小验证仅使用既有训练专用 `40200–40231` 中的路径，产物写入唯一的 `.tmp_norm_r28_behavior_20261202` 目录。演示轨迹用于定位现象，实验以训练端核验过的训练组轨迹为来源。禁止修改引擎、ABI、依赖、游戏状态、既有 checkpoint、旧证据或最终注册表。若只读接口不足以取得某类数据，保留缺口和可执行的其他臂。所有游戏实例按 §9 静音。

**首轮起点索引**　研究端从原记录核对 17 个训练种子的 27 个起点，捡 P 5 个、Boss 输出 3 个、撤离 19 个。索引 SHA-256 为 `72e3ca902e5523d506d9282c1b27f26f8be0a74e96f42872b633b9cc52c2cc70`。复用 `v1508.restore` 的帧语义。`decision_index=j` 是下一动作行，原生起点为 `frame[j-1]`。`prefix_u16le_sha256` 为 `np.repeat(mask[:j], 2)` 按小端 uint16 连续字节计算。`observation_f32le_sha256` 为 `features[j]` 按小端 float32 连续字节计算。恢复后同时核对这两项、角色、难度、资源及阶段，再做分支。源日志身份不符的起点记录为缺口，按同一取样口径在训练端另行确认。 [机器可读起点索引](R28_NATIVE_ORIGINS_40200.json) · [原生起点恢复入口](../../../../../tools/rl/v1508_early_stage_paired_endings.py#L39)

1. **捡 P**　从未满 P 且可见小 P、大 P 或满 P 的状态采样。沿既有 Phi 路径自然重放到同一决策点，比较原动作和保留退路的短截取路线。只在神经观测侧使用活体道具的相对位置、类型及当前 P 缺口。用实际道具状态变化加 P 增量验证拾取，逐项排除死亡掉落、阶段切换和其他来源。记录窗口内净 P、吃到的真实 P 道具数、死亡、Bomb 及到 Boss 或下一关时的 P。满 P 时保持基准动作。
2. **Boss 输出**　起点选在 Boss 可受伤且射击位已开的阶段。保持射击和 Bomb 开关规则，只比较同一原生前缀后的基准走位与安全跟随、保持可命中站位的路线。以同一个 Boss 同一攻击阶段的普通射击有效伤害或实际击破时间为主读数。单列 Bomb 伤害、阶段切换和无敌区间。水平误差和射击位仅用于诊断。
3. **避免死路**　在真实 Boss 高压窗口比较冻结策略自由动作、单个固定方向和两至三段可换向的路线。两个干预臂各控制 32 帧，期间使用相同的射击与 Bomb 规则，到期恢复同一冻结策略。记录最近危险、可达的后续安全出口数、贴边后保留的撤离方向、首受击时间及后续资源。独立审计器按段长度重建动作和逐帧掩码，核对初始状态、分支哈希和完整终局。现有 v1509 固定首四次决策的审计规则须针对多段输入扩展。模型上线只读当前及过去观测。采样覆盖原始胜局、败局、中央受击和边缘受击。 [三组对照定义](RESEARCH_R28_ESCAPE_SEQUENCE_40226.md)

逃生臂首轮从 Phi 的 40203、40209、40215、40226 选取早 32 帧尚有正分方向的末次受击起点，使用 40207 与 40217 检查该窗口起点已归零的情况。另从原始胜局的同一 Boss 阶段取高压窗口，在看到任何新结局前固定取样和两臂路线生成规则。若使用其他策略或引擎版本，按原生日志重新对齐这些窗口。 [Phi 起点表](RESEARCH_R28_COHORT_40200.md)

几何条件用作采样。32 局复算里，「双正出口收缩」在原胜局触发 919 次，只有 16 次对上提前 24–40 帧的致死受击。要求原动作两档同时为负，在 11 个败局的末次致死窗口一次都未触发。门控标签以同起点原生分支的实际结果为准，纳入同阶段原胜局和未致死高压窗的对照。训练时按整颗根分折，报告介入次数、救回和回退，再用冻结全程策略比较完整通关。 [触发覆盖复算](RESEARCH_R28_ESCAPE_TRIGGER_40200.md)

阶段路线对照作为逃生臂的独立样本。优先用 6B 主 ECL 子程序 67 的计时 328–334、608–614、748–754 和子程序 71 的 458–462，按报告中的原生起点恢复。67 的 1171–1172 保留作跨波次对照，较早三处在两批历史训练根均有死亡和存活。比较冻结 Phi、原 32 帧局部改向和从波次前约 64 帧开始、随当前弹束约束调整的多段路线。复验阶段与计时、进场坐标、路线中间动作、通过后余量和完整终局。按整颗种子留出并另保留未用于拟合的波次，记录原胜局回退。子程序 55 的计时 319–320 同时有中央原地致死和中央原地存活样例，用作检查固定站位的对照。 [跨局波次复现与样本](RESEARCH_R28_BOSS_WAVE_REPLICATION.md) · [末次受击与站位](RESEARCH_R28_BOSS_POSTURE_40200.md)

复用 v1061/v1072 已遇到的真实胜出与失败状态。阶段 67 的 144 对同物理无 Bomb 动作中只有较早分支救回，三组救回移动各不相同。阶段 71 的 180 对中，25 对仅较早救回、15 对仅较晚救回，10 对两边均救回。67 的新采样优先在较早起点测进出通道，71 同时保留较早和较晚介入候选。为每个候选记录可用通道及近距离弹束约束，继续保护不需要介入的基准路径。 [已复核的原生早晚分支](RESEARCH_R28_BOSS_NATIVE_BRANCHES.md)

阶段 61 补充：既有正式开发两版各有 3 个败局在阶段 61 耗尽生命。仅在 67、71 的已有窗口改变输入，按历史暴露范围最多触及 3 个败局，合计至多 29/32。增加 61 的训练侧配对。40209 在帧 118804 和原索引帧 118836 两处比较原策略、等长单段和分段撤离，复核资源、实际命中和整局终局。40218 与 40204 分别在报告登记的同阶段原胜起点做配对回退检查。旧 27 项索引继续使用原 SHA。 [开发覆盖与训练起点](RESEARCH_R28_BOSS_WAVE_REPLICATION.md#正式开发的干预覆盖)

保留前段资源对照。既有 42 个训练败局里，原来在阶段 61 耗尽生命的 7 根，都有仅改 4B/5 的真实通关路径。已重算这些路径的 112,912 次实际 6B 动作，全部仍为同一冻结 Phi。前段臂和 6B 局部臂先独立验证整局净救回，随后再试组合，按阶段记录生命、Bomb、P 和实际终局。 [前段保资源实测复算](RESEARCH_R28_BOSS_WAVE_REPLICATION.md#进入-6b-前保资源的历史证据)

已曝光的正式开发只读审计显示，历史 4B/5 候选先后救回原 Phi 六个败局中的五个，涵盖全部三个阶段 61 败局。救回最多的冻结候选救回四局并回退四局，仍为 26/32。训练端在见新结果前固定前段与 6B 臂的组合规则，并为原胜局保留成对原生轨迹，考核净救回。正式开发的种子和轨迹继续隔离。 [历史正式开发覆盖](RESEARCH_R28_BOSS_WAVE_REPLICATION.md#历史正式开发中的救回覆盖)

前段对照拆开首次动作和第二动作。较晚第二动作版在原组相对首动作救回的七局全部来自已拟合种子。在未拟合的 402 组，同一权重实际改变七局输入，相对只执行首动作零救回、一回退。两方案都可作为历史对照，默认接力策略仍待新的整根留出净胜证据。 [晚第二动作分组复算](RESEARCH_R28_COHORT_40200.md#晚第二动作的拟合与复现差异)

阶段 61 到 67 的接力对照有三个已重建的历史训练起点。36440 的三条原生分支已过 61，随后均在 67 死亡。先选 v1072 提前 64 帧、动作 42 的分支，在 119968 核验含第一次改向的完整原生前缀，再从同一个 67 状态分别继续历史冻结后缀、执行等长分段撤离后交还同一策略。记录 67 的分歧、资源、受击和完整终局。此分支只作训练组内因果对照。 [接力起点和前缀身份](RESEARCH_R28_BOSS_NATIVE_BRANCHES.md#阶段-61-通过后继续到-67)

复用既有低资源教师的四个同起点原生对照。38911 在 118238、121192 帧，38605 在 119216、121470 帧，分别经过 61 和 67，实际纠错均为零 Bomb。四个起点已有 v1706 的 96 帧动作结果。优先用既有观察和原生前缀把基准、实际教师动作及一个同样短期安全的动作各续跑至整局终局。只在各臂开头对动作作等长 8 帧干预，之后使用同一冻结在线策略。若缺既存教师前缀，先执行 402 组已登记对照。 [教师路径与标签覆盖](RESEARCH_R28_BOSS_NATIVE_BRANCHES.md#已有低资源教师路线与标签缺口)

既有 16 帧余量在 23 个可救回起点上，严格正分筛选只保留 13 个，最高分动作只命中 7 个。阶段路线采样保留几何排序靠前和接近阈值的路线，并让原生执行验证下一段是否可走、波次能否通过、自然资源和完整终局。对需要降级或中止的路线记录当时的当前观测与原因。上线的触发和切换仍以跨种子原胜局及败局对照选择。 [候选筛选离线复核](RESEARCH_R28_BOSS_GEOMETRY_RANK.md)

v1706 原生短分支复算表明，两档几何均为正会让阶段 61 的 42 个可避开起点漏掉 11 个、阶段 71 的 24 个漏掉 14 个；阶段 67 几何首位又经常并列。40209 两个起点先遍历 18 个无 Bomb 单段组合，保留两档分数用于描述，不做硬排除。再从不同撤离方向选等长分段候选并跑到原生终局。 [576 维几何筛选复算](RESEARCH_R28_BOSS_GEOMETRY_RANK.md#新一轮-576-维几何筛选覆盖)

分开测方向与动作时长。历史阶段 61 的 16 个起点里，相同首动作固定 8 帧与 32 帧分别在 3、14 处避开 96 帧内致死受击；同一冻结权重的全局 32 帧版却比 8 帧版少一局胜利。R28 保留 8 帧和 32 帧的同方向单段基线，分段臂保持总长 32 帧，记录在第 8、16、24 帧首次换向的原生差异与整局终局。 [原生动作时长复算](RESEARCH_R28_ESCAPE_SEQUENCE_40226.md#相同方向的原生执行时长对照)

阶段 71 单列过第一波、仍在同阶段的首个死亡、阶段结束及完整 Normal 终局。历史同一波次的 144 条无 Bomb 分支中有 39 条通过原受击点后 96 帧，28 条随后仍在 71 死亡。为多段路线决策保留能过第一波却在同阶段失败的实际对照，以及同一起点的完整胜出路线。根据全程资源和终局结果选择上线候选。 [阶段 71 长短期结果与实际路径](RESEARCH_R28_BOSS71_DURABLE_ESCAPE.md)

原版脚本确认 67 主波次有 140 刻度辅助等待；71 的 72 号子发射器按发射时玩家方位生成瞄准环射。71 可增加发射前换位对照，与现有发射后避让对照各自从相同起点比较。40203 帧 125272、40210 帧 121328、40231 帧 124002 都在已观测瞄准发射窗口约 52 帧前，并带原胜、原败对照。按子发射器实际计时、原生出生弹束和朝向验证换位的效果。 [脚本和发射前起点](RESEARCH_R28_BOSS_WAVE_SOURCE.md)

发射前窗口可由现有逻辑观测识别。两批 96 局有 73 局进入 71，73 局在子发射器首次观察到 120 前 56 帧已看到其当前计时，期间原 Phi 都原地等待。策略试验沿用当前状态中的计时和危险特征；需要完整弹束的发射因果审计只在核验窗口查询 `EVENTS` 与 `HAZARDS`。 [跨训练组观测覆盖](RESEARCH_R28_BOSS_WAVE_SOURCE.md)

冻结 Phi 在这 73 个窗都没有提前方向输入，2,117 条实测观测将阶段块置零后，分数、价值和实际动作均相同。阶段 71 的同起点配对优先比较基准、发射前侧移后保留退路、发射后局部避让。两种改向臂统一控制时长、射击和 Bomb 规则。先验证站位能否改变这一环的实际出射角，以及能否降低同阶段后续死亡，再评估只在该波次启用的阶段条件路线选择。按整颗训练种子留出，保留基准胜局。 [冻结策略与方向输入复算](RESEARCH_R28_BOSS_WAVE_SOURCE.md#冻结策略对阶段时钟的使用)

验收阶段路线时记录适用波次数、模型支持次数和实际按键改变次数。历史 v1074 的已见训练组救回 15 局，但正式开发只有 7 次支持匹配，32 局全部物理动作仍等于 Phi。新拟合以完整种子和波次留出进行配对，报告实际首个输入分歧、可归因救回和回退。支持和决策的配置在训练组内确定，正式开发的历史轨迹仅作上述事后审计。 [训练救回与开发动作对照](RESEARCH_R28_BOSS_POLICY_TRANSFER.md)

历史风险监督版的四个正式回退，其首次按键分歧后 96 帧内两臂死亡数、Bomb 库存下降量均相同。R28 在训练专用胜败根中加入短窗口等价但完整终局有分歧的对照，分别保存触发观察、等长输入段和冻结策略后缀。局部死亡和资源读数用于诊断，候选晋级仍看整局净救回和原胜局回退。正式开发回退只作聚合诊断。 [历史风险监督版回退复算](RESEARCH_R28_BOSS_NATIVE_BRANCHES.md#风险监督版的四个正式开发回退)

可复用的整局监督对照已从 v1679、v1688、v1715 复核。23 对短期一致而整局胜负相反，来自 7 个训练根。已有 61、67、71 的五个起点仅覆盖整局同结果对照。验收前先用训练根上的历史胜负配对核对长程排序；在 R28 的低资源目标阶段原生补齐差异标签后再拟合，整颗种子留出且同根配对不重复加权。 [短期一致与完整终局复盘](RESEARCH_R28_BOSS_NATIVE_BRANCHES.md#短期表现相同的完整终局对照)

已复算历史排序基准。23 对短期一致的完整胜负，原动作模型排对 13，对应的整局头折外排对 9，整局加短期辅助头排对 7。原模型未拟合的 3 根共 17 对，依次为 9、8、6。新拟合先和原动作模型做整根留出比较，原策略仍是完整对照。 [既有排序留出复算](RESEARCH_R28_BOSS_NATIVE_BRANCHES.md#既有动作排序的留出复算)

旧动作表整根留出中，用绝对计时或 140 刻度波内计时检索，阶段 67 较早起点的 3 个已知可救回案例均未被首选命中。保留波内计时用于跨轮采样，把近邻检索和原几何排序作为对照。新路线标签来自当前前缀下原生执行的动作序列及实际终局。 [路线检索对照](RESEARCH_R28_BOSS_ROUTE_RETRIEVAL.md)

捡 P 的采样区分直接截取、聚焦越线回收和 Phi 基准。回收线及原生聚焦状态按当前弹种实测。首次满 P 时，另记是否发生清弹和其他道具就地转换。先验证 `ITEMS` 的每页帧号、全量槽位覆盖及同帧重复读取相等。再对同一输入比对只读查询打开与关闭时的原生状态哈希及终局，检查查询有无干扰。缺少足够证据的事件只记录累计净 P。 [恢复窗口与原生机制](RESEARCH_R28_POWER_40226.md)

捡 P 首轮优先在重生后首个可移动保护帧做同起点对照，记录保护期退出时、退出后及下一波的 P 和自然资源。当前两批共 285 次可恢复死亡，保护期内 210 次回 P，仅 51 次增量达到 8 P。单次非终局死亡的本次掉落总值 12 P，资源收益以实际拾取和期末净 P 为主，满 P 转换和由此触发的清弹另报。报告已给出 402 组相同 112 P 起点、有无保护期恢复及原胜败对照的帧号。 [96 局的重生期复算](RESEARCH_R28_POWER_RESPAWN_96.md)

捡 P 回执区分拾取量、实际射击档位变化和火力储备。本地登记的 team 0 普通与聚焦射击在 80–127 P 沿用各自同一档，两份弹种的原生回收线均为 y=128。训练端核对 `th08.dat` 身份和实际弹种。112 P 起点先验证安全拾取和后续资源；另可复查 40216 帧 125698 的 79→97 P 跨档样例及道具来源。 [原生弹种表与跨档复算](RESEARCH_R28_POWER_SHOT_TIERS.md)

Boss 输出优先使用 `ENEMIES` 的同帧槽位、生命和 `flags1`，检查接受伤害位、可扣血位和耐久符卡位，再与阶段号及计时对齐。配对起点的 P、Bomb 和聚焦条件相同。在有实际掉血的阶段比较保持原站位与安全对准，另采持续射击但生命不动的对照窗口。Boss 生命突变、计时重置、Bomb 及原生伤害来源不明的情况保留原始读数并单列。 [输出窗口复算](RESEARCH_R28_BOSS_40226.md)

Boss 输出首选阶段 34 的 40200 帧 114026 和 40213 帧 115464，各自核验可伤性和撤离通道后做同前缀配对。历史同起点 32 帧输出可能相同，即使路线末端离 Boss 很远或很近。输出回执并列 32 帧净生命、持续 120–240 帧或阶段击破时间、实际 Bomb 事件、掉命及完整终局。阶段 26 在两批 161,016 次近对准且射击的合格观察里生命始终不动，优先用作可伤门控对照。 [两批输出复算与固定输入对照](RESEARCH_R28_BOSS_OUTPUT_96.md)

研究端核验的原版 6B 脚本显示，26 关闭接受伤害和可扣血，27 起始重新开启。34 在起始设置 420 刻度减伤，71 在 ECL 计时 90 开启可扣血并设置 2,400 刻度减伤。训练端先核对游戏数据身份，再验证初始可伤位和实际掉血。输出窗口将减伤期间和后续分开。现有观测未直接给出剩余减伤时按原生标志、阶段计时和实测净 HP 报告。 [6B 原生脚本可伤性](RESEARCH_R28_BOSS_DAMAGE_FLAGS.md)

每个方向先用少量原始胜、败配对做因果试验。所有臂自然继承关卡资源，除相应行为外共用冻结基准及协议。由训练端在看新结果前登记三类样本的起点选择规则、各臂控制长度及主指标，保留所有胜负。报告按同种子给出 P、可伤窗口内有效输出、死亡和终局。Bomb 以独立逐帧重放的 `EVENTS` 中 `BOMB_STARTED` 计释放次数。核对两帧边界的原生哈希和资源，记录同帧库存变化，排除同一帧叠加的补给再归因消耗枚数。按键、库存净变化、归因缺口和事件覆盖范围单列。先核验一个包含实际释放、补给及死亡的切片再扩样。只用训练组拟合和挑选组合，再冻结权重及行为规则做未参与拟合和选择的完整自然开局比较。 [Bomb 离线复算与原生事件](RESEARCH_R28_BOMB_40226.md)

入口实现后运行下面的验证命令。报告记录实际命令、退出码、主机代号、时间、源码与资产 SHA、样本分母、每臂真实效果、失败原因、音频证明及最终注册表摘要。复用原生独立重放校验器，并把无变更基准的实际输入、原生状态和终局对齐作为前置核验。

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -m pytest -p no:cacheprovider --basetemp .tmp_norm_r28_pytest_run -q tests/test_stability_panels.py tests/test_v912_normal_campaign.py
$origins = 'Document/Update/Alpha/v9.0.0/2026-12-02_Normal稳定通关复盘/R28_NATIVE_ORIGINS_40200.json'
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u -m tools.rl.normal_r28_behavior_probe --cohort .tmp_v1920_state3_replication_training_cohort_20261202 --origins $origins --out .tmp_norm_r28_behavior_fresh
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u -m tools.rl.normal_r28_resource_probe --cohort .tmp_v1920_state3_replication_training_cohort_20261202 --origins $origins --out .tmp_norm_r28_resources_fresh
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u -m tools.rl.normal_r28_route_fit --paired .tmp_norm_r28_behavior_fresh --out .tmp_norm_r28_route_fit_fresh
```

最终能力仍按完整 Normal 自然开局、原生通关与 Ending、无续关、无练习、无注入资源验收。开发门 **30/32**，最终两批各 32 个全新种子，合计 **61/64**、每批至少 **30/32**，另核对两条完整绘制参考。
