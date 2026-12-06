"""Join audited short-hit and terminal measurements by physical action and origin."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import BINARY, REFERENCE
from touhou_rl.training_arena.logic import sha256

HORIZON = 16
FULL = (
    'v1557_stage5_first_trigger_endings', 'v1567_stage5_coverage_endings',
    'v1570_stage5_refit_proposal_branches', 'v1572_stage5_timing_contrasts',
    'v1574_stage5_loss_resource_branches', 'v1582_stage5_deployed_training_branches',
    'v1589_stage5_action_timing_jitter',
)


def read(path):
    return json.loads(path.read_text())


def native_hit(player_states):
    state = np.r_[0, player_states]
    hits = np.flatnonzero(np.isin(state[:-1], [0,3]) & (state[1:] == 2))
    return None if not len(hits) else int(2*(hits[0]+1))


def feature_hit(x):
    assert len(x) == HORIZON + 1 and x[0,8] > .5
    states = x[1:,8:12].argmax(-1)
    assert np.all(x[1:,8:12].max(-1) > .5)
    return native_hit(states)


def standard_rows(excluded, base_root):
    archives, proofs = defaultdict(list), {}
    for version in FULL:
        root = base_root / f'.tmp_{version}_20261202'
        path = root/'verification.json'
        p = read(path)
        proofs[str(path)] = sha256(path)
        assert p.get('training_only', True)
        for check in p.get('audits',p.get('checks')):
            assert check['all_NN_actions_masks_memory_rewards_equal']
            assert check['normal_cleared'] == check['original_clear'] or check['native_full576_replayed']
            file = Path(check['source'])/'episode.json'
            ep = read(file)
            assert ep['seed'] == check['seed'] and file.is_relative_to(root)
            assert ep['seed'] not in excluded and valid_seed(ep['seed'])
            assert sha256(file) == check['episode_sha256']
            assert ep['checkpoint_sha256'] == sha256(REFERENCE) and ep['binary_sha256'] == sha256(BINARY)
            assert ep['source_natural_start'] and not ep['continues'] and not ep['natural_start']
            assert ep['origin_state']['stage'] == 5 and ep['origin_state']['player_state'] == 0
            assert ep['initial_forced_frames'] == 8 and ep['forced_action'] is not None
            assert ep['normal_cleared'] == check['normal_cleared']
            archives[ep['source']].append((ep,check,file))
    return archives,proofs


def valid_seed(seed):
    return 37000 <= seed < 37112 or 37400 <= seed < 37432


def merge(rows, seed, index, obs, ref, prev, action, hit, terminal, proof, root_outcome):
    key = seed,index,action
    if key in rows:
        old = rows[key]
        assert old['reference'] == ref and old['previous'] == prev and np.array_equal(old['x'],obs),key
        assert old['hit_frames'] == hit and old['Phi_clear'] == root_outcome,key
        if terminal is not None:
            assert old['terminal'] is None or old['terminal'] == terminal
            old['terminal'] = terminal
        old['proofs'].append(proof)
    else:
        rows[key] = {'seed':seed,'index':index,'action':action,'reference':ref,'previous':prev,'x':obs.copy(),
            'hit_frames':hit,'terminal':terminal,'Phi_clear':root_outcome,'proofs':[proof]}


def full_windows(rows, archives):
    examined, censored = 0,[]
    for base, citations in archives.items():
        source = Path(base)
        original, trace = source/'episode.json',source/'trajectory.npz'
        orig = read(original)
        assert orig['natural_start'] and orig['warm_prefix'] is None and not orig['continues']
        record_hash, trace_hash = sha256(original),sha256(trace)
        assert trace_hash == orig['trajectory_sha256']
        with np.load(trace, allow_pickle=False) as z:
            x,actions,stage,frame=[z[k] for k in ('features','action','stage','frame')]
        for ep,check,file in citations:
            assert ep['source_record_sha256'] == record_hash and ep['source_trajectory_sha256'] == trace_hash
            assert ep['seed'] == orig['seed'] and check['original_clear'] == orig['normal_cleared']
            ep_data = file.with_name('trajectory.npz')
            assert sha256(ep_data) == ep['trajectory_sha256']
            examined += 1
            i,seed=ep['source_index'],ep['seed']
            assert int(frame[i-1]) == ep['origin_frame']
            with np.load(ep_data, allow_pickle=False) as z:
                alt_x = z['features'][:HORIZON+1]
                alt_stage = z['stage'][:HORIZON+1]
                assert np.all(z['action'][:4] == ep['forced_action'])
            assert np.array_equal(alt_x[0],x[i])
            if len(alt_x) < HORIZON+1 or not (np.all(alt_stage==5) and np.all(stage[i:i+HORIZON+1]==5)):
                censored.append(str(file))
                continue
            common = (seed,i,x[i],int(actions[i]),int(actions[i-1]))
            phi = orig['normal_cleared']
            merge(rows,*common,-1,feature_hit(x[i:i+HORIZON+1]),0,str(original),phi)
            merge(rows,*common,ep['forced_action'],feature_hit(alt_x),int(ep['normal_cleared'])-int(phi),str(file),phi)
    return examined,censored


def short_windows(rows, root, excluded):
    p = root/'verification.json'
    proof = read(p)
    assert proof['training_only']
    for r in proof['rows']:
        assert r['seed'] not in excluded and 37400 <= r['seed'] < 37432
        assert r['parent_origin_unchanged']
        archive=Path(r['trace'])
        assert sha256(archive)==r['trace_sha256']
        with np.load(archive,allow_pickle=False) as z:
            x,a,n=[z[k] for k in ('initial_observation','actions','player_states')]
        arms=r['native_branches']
        assert a.shape==n.shape==(len(arms),HORIZON) and arms[0]['arm']=='Phi'
        for j,arm in enumerate(arms):
            action=-1 if j==0 else arm['forced_action']
            hit=native_hit(n[j])
            assert hit==arm['first_hit_frames']
            if j:
                assert np.all(a[j,:4]==action)
            if (hit is None)!=(arms[0]['first_hit_frames'] is None):
                assert arm['ordinary_replay_audio'] is not None
            merge(rows,r['seed'],r['index'],x,r['prior_action'],r['previous_action'],action,hit,
                0 if j==0 else None,str(archive),r['source_Phi_clear'])
    return sha256(p)


def main(fit,pilot,expansion,out):
    args=read(fit/'plan.json')
    excluded=set(args['heldout_roots'] + list(range(37500,37532)))
    archives,proofs=standard_rows(excluded,Path('.'))
    rows={}
    examined,censored=full_windows(rows,archives)
    for source in [pilot]+([expansion] if expansion is not None else []):
        proofs[str(source/'verification.json')]=short_windows(rows,source,excluded)
    ordered=[rows[k] for k in sorted(rows)]
    risk=[r['hit_frames'] is not None for r in ordered]
    added=[r for r in ordered if r['action']>=0 and r['hit_frames'] is not None and rows[(r['seed'],r['index'],-1)]['hit_frames'] is None]
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    archive=out/'action_risk.npz'
    np.savez_compressed(archive,features=np.stack([r['x'] for r in ordered]),seed=np.asarray([r['seed'] for r in ordered]),
        origin_index=np.asarray([r['index'] for r in ordered]),action=np.asarray([r['action'] for r in ordered]),
        reference=np.asarray([r['reference'] for r in ordered]),previous=np.asarray([r['previous'] for r in ordered]),
        hit32=np.asarray(risk),first_hit_frames=np.asarray([r['hit_frames'] if r['hit_frames'] is not None else -1 for r in ordered]),
        clear_delta=np.asarray([r['terminal'] if r['terminal'] is not None else np.nan for r in ordered],dtype=np.float32),
        phi_clear=np.asarray([r['Phi_clear'] for r in ordered]))
    summary={'data_sha256':sha256(archive),'source_proof_sha256':proofs,'fit_plan_sha256':sha256(fit/'plan.json'),
        'full_ending_outcomes_examined':examined,'censored_full_windows':censored,'actual_distinct_origins':len({k[:2] for k in rows}),
        'actual_distinct_arms':len(rows),'actual_hits':sum(risk),'actual_induced_hit_arms':len(added),
        'actual_measured_intervention_returns':sum(r['action']>=0 and r['terminal'] is not None for r in ordered),
        'source_training_roots':sorted({r['seed'] for r in ordered}),'protected_roots':sorted(excluded),
        'unknown_terminal_unlabeled':sum(r['terminal'] is None for r in ordered)}
    save_json(out/'verification.json',{**summary,'rows':[{k:v for k,v in r.items() if k!='x'} for r in ordered]})
    print('measured native action risk joined',summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','pilot','out'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--expansion',type=Path)
    a=p.parse_args()
    main(a.fit,a.pilot,a.expansion,a.out)
