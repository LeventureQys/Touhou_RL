"""Measure native terminal outcomes for known forecast proposals on new training roots."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1149_dual_collision_policy import DualCollisionHead
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1626_early_forecast_natural_audit import audit, read
from tools.rl.v1627_early_forecast_first_proposal_endings import trial
from touhou_rl.training_arena.logic import sha256

HEADS=('head-historical.pt','head-37408.pt')


def main(a):
    identity()
    torch.set_num_threads(2)
    quota=read(a.cohort/'plan.json')
    assert quota['disjoint_from_development_validation_and_final'] and quota['seeds']==list(range(37700,37732))
    assert a.offset in (0,8,16,24)
    seeds=quota['seeds'][a.offset:a.offset+8]
    assert set(seeds).isdisjoint(quota['known_seeds_excluded_from_allocation'])
    staged=[]
    for seed in seeds:
        source=a.cohort/'natural'/f'campaign-{seed}'
        ep=read(source/'episode.json')
        path=a.cohort/'audit'/source.name/'verification.json'
        proof=read(path)
        assert ep['seed']==seed and ep['natural_start'] and ep['warm_prefix'] is None and not ep['continues']
        assert ep['normal_cleared']==proof['normal_cleared'] and ep['reference_sha256']==sha256(REFERENCE)
        assert proof['source_record_sha256']==sha256(source/'episode.json')
        assert proof['all_actual72_inputs_equal'] and proof['all_option_memory_equal'] and proof['native_events_and_terminal_reward_equal']
        staged.append({'seed':seed,'record_sha256':proof['source_record_sha256'],'source':str(source),
            'trajectory_sha256':ep['trajectory_sha256'],'audit_sha256':sha256(path)})
    phi=torch.jit.load(str(REFERENCE),map_location='cpu').eval()
    fit=read(a.fit/'verification.json')
    assert fit['frozen_Phi_unchanged']
    heads=[]; check_ids={}
    known={f"head-{r['train_new_seed'] or 'historical'}.pt":r['head_sha256'] for r in fit['runs']}
    for name in HEADS:
        path=a.fit/name
        assert sha256(path)==known[name]
        state=torch.load(path,map_location='cpu',weights_only=True)
        assert state['steps']==600 and state['plan_sha256']==sha256(a.fit/'plan.json')
        net=DualCollisionHead(phi.directions.detach().clone()); net.load_state_dict(state['head'],strict=True)
        heads.append(net.eval()); check_ids[name]=known[name]
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    save_json(a.out/'plan.json',{'training_only':True,'seeds':seeds,'cohort_plan_sha256':sha256(a.cohort/'plan.json'),
        'sources':staged,'head_sha256':check_ids,'source_sha256':sha256(__file__),'binary_sha256':sha256(BINARY),
        'Phi_sha256':sha256(REFERENCE),'SDL_AUDIODRIVER':'dummy','scope':'8-frame first causal proposal, then frozen Phi through native Ending'})
    with torch.inference_mode():
        proposals=[audit(r,phi,heads,torch.device('cpu')) for r in staged]
    save_json(a.out/'first_proposals.json',{'rows':proposals})
    rows=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(trial,a.out,p,[(n,x['first_proposal']) for n,x in zip(HEADS,p['gates'])]) for p in proposals]
        for future in as_completed(futures):
            rows.append(future.result())
            save_json(a.out/'progress.json',{'actual_roots':len(rows),'rows':rows})
    rows.sort(key=lambda r:r['seed'])
    assert [r['seed'] for r in rows]==seeds
    result={'training_only':True,'actual_training_roots':len(rows),'Phi_clears':sum(r['Phi_clear'] for r in rows),
        'candidate_clears':{n:sum(r['policies'][n]['normal_cleared'] for r in rows) for n in HEADS},
        'actual_native_endings':sum(len(r['actual_arms']) for r in rows),
        'actual_controls':sum(x['controls'] for r in rows for x in r['actual_arms']),'gradient_updates':0,'rows':rows}
    save_json(a.out/'verification.json',result)
    print('new training-side native proposal labels',{k:v for k,v in result.items() if k!='rows'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cohort','fit','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--offset',type=int,required=True)
    a=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
