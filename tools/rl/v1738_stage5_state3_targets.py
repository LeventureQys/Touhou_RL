"""Seal observed state-3 terminal labels and check their causal clock coverage."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1732_stage5_timed_endings import SCREEN
from touhou_rl.training_arena.logic import sha256


def load_origin(arms, index, seed):
    first = Path(arms[0]['source'])/'episode.json'
    record = read(first)
    assert sha256(first)==arms[0]['episode_sha256'] and record['seed']==seed
    source = Path(record['source'])
    path = source/'trajectory.npz'
    assert sha256(path)==record['source_trajectory_sha256']
    with np.load(path,allow_pickle=False) as q:
        x = q['features']
        live = (q['stage']==5)&(x[:,11]>.5)&(x[:,8]<.5)&(x[:,3]==0)
        assert live[index] and np.all(x[index,522:]==0)
        begins = np.flatnonzero(live&~np.r_[False,live[:-1]])
        start = int(begins[np.searchsorted(begins,index,side='right')-1])
        # The deployment clock can know only the elapsed length of the
        # currently observed contiguous window.
        triggers = [int(i+115) for i in begins if i+115<len(live) and live[i:i+116].all()]
        match = bool(triggers and triggers[0]==index)
        return x[index].copy(), int(q['action'][index]), index-start, match


def outcome(arm,seed,index,prior):
    folder = Path(arm['source'])
    path = folder/'episode.json'
    record = read(path)
    audit = folder.parent/f'audit-{arm["arm"]}'/'verification.json'
    proof = read(audit)
    assert sha256(path)==arm['episode_sha256']==proof['episode_sha256']
    assert proof['native_full576_replayed'] and proof['all_NN_actions_masks_memory_rewards_equal']
    assert record['checkpoint_sha256']==sha256(REFERENCE) and record['seed']==seed and record['source_index']==index
    assert record['origin_state']['player_state']==3 and record['origin_state']['bombs_remaining']==0
    assert record['normal_cleared']==arm['normal_cleared']==proof['normal_cleared']
    action = record['forced_action']
    if action is None:
        return 0,bool(record['normal_cleared']),sha256(audit)
    assert action%4==prior%4 and action%2==0 and record['initial_forced_frames']==8
    return 1+(action//4)*2,bool(record['normal_cleared']),sha256(audit)


def main(args):
    identity()
    panel = registry()
    fit = read(args.fit/'plan.json')
    assert panel==fit['registered_final_panels']
    protected = set(fit['protected_never_gradient'])|set(SCREEN)
    first = read(args.first/'verification.json')
    additional = read(args.more/'verification.json')
    assert first['training_only'] and additional['training_only'] and additional['actual_roots']==8
    groups = [first,*additional['rows']]
    assert len({r['seed'] for r in groups})==len(groups)==9
    evidence = [args.first,args.more]
    if args.causal:
        aligned = read(args.causal/'verification.json')
        assert aligned['training_only'] and aligned['actual_roots']==5
        assert read(args.causal/'plan.json')['causal_age']==115
        assert {r['seed'] for r in aligned['rows']}.issubset(r['seed'] for r in groups)
        groups.extend(aligned['rows'])
        evidence.append(args.causal)
    assert len({(r['seed'],r['source_index']) for r in groups})==len(groups)
    assert set(r['seed'] for r in groups).isdisjoint(protected)
    features, outcomes, records = [], [], []
    for group in sorted(groups,key=lambda r:(r['seed'],r['source_index'])):
        seed,index = group['seed'],group['source_index']
        x,prior,age,causal_match = load_origin(group['arms'],index,seed)
        score = np.full(37,-1,np.int8)
        measured = {}
        for arm in group['arms']:
            option,clear,proof = outcome(arm,seed,index,prior)
            assert score[option]<0
            score[option] = int(clear)
            measured[str(option)] = {'arm':arm['arm'],'normal_cleared':clear,'audit_sha256':proof}
        assert score[0]>=0
        features.append(x)
        outcomes.append(score)
        records.append({'seed':seed,'index':index,'age_decisions':age,'first_causal_age115_matches':causal_match,
                        'original_Phi_action':prior,'measured':measured})
    out = args.out
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'training_only':True,'protected_never_gradient':sorted(protected),
        'Phi_sha256':sha256(REFERENCE),'source_sha256':sha256(__file__),
        'evidence':{str(p):sha256(p/'verification.json') for p in evidence},
        'scope':'current 522 observation, remaining 54 equal zero, one forced 8-frame movement then frozen Phi'})
    values = np.stack(outcomes)
    np.savez_compressed(out/'terminal_targets.npz',features=np.stack(features),outcomes=values,
        seed=[r['seed'] for r in records],index=[r['index'] for r in records],
        age_decisions=[r['age_decisions'] for r in records],
        first_causal_age115_matches=[r['first_causal_age115_matches'] for r in records])
    mixed = (values==1).any(-1)&(values==0).any(-1)
    assert registry()==panel
    summary = {'training_only':True,'gradient_updates':0,'actual_origins':len(records),'actual_ending_labels':int((values>=0).sum()),
        'actual_distinct_seeds':len({r['seed'] for r in records}),
        'mixed_outcomes':int(mixed.sum()),'matches_first_causal_age115':sum(r['first_causal_age115_matches'] for r in records),
        'dataset_sha256':sha256(out/'terminal_targets.npz')}
    save_json(out/'verification.json',{**summary,'rows':records})
    print('state-3 terminal targets',summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('first','more','fit','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--causal',type=Path)
    args = parser.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
