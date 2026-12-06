"""Repeat the best early first intervention on the remaining training-side roots."""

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

NAME='head-37408.pt'


def main(a):
    identity()
    torch.set_num_threads(2)
    earlier=read(a.screen/'verification.json')
    assert earlier['training_only'] and earlier['actual_training_roots']==8 and earlier['candidate_clears'][NAME]==7
    fit=read(a.fit/'verification.json'); lock=read(a.fit/'plan.json')
    ck=a.fit/NAME
    fit_result=next(r for r in fit['runs'] if r['train_new_seed']==37408)
    assert fit['frozen_Phi_unchanged'] and sha256(ck)==fit_result['head_sha256']
    selected=torch.load(ck,map_location='cpu',weights_only=True)
    assert selected['training_seed']==37408 and selected['steps']==600 and selected['plan_sha256']==sha256(a.fit/'plan.json')
    alloc=read(a.cohort/'plan.json'); episodes=read(a.cohort/'verification.json')
    assert alloc['disjoint_from_development_validation_and_final'] and episodes['actual_audited_games']==32
    used={r['seed'] for r in earlier['rows']}|{37408,37409,37419,37428,37430}
    seeds=sorted(set(alloc['seeds'])-used)
    assert len(seeds)==19 and set(seeds).isdisjoint(lock['protected_never_gradient']+lock['historical_training_roots'])
    assert set(seeds).isdisjoint(alloc['known_seeds_excluded_from_allocation'])
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    save_json(a.out/'plan.json',{'seeds':seeds,'training_only':True,'used_or_teacher_excluded':sorted(used),
        'checkpoint_sha256':sha256(ck),'first_screen_proof_sha256':sha256(a.screen/'verification.json'),
        'full_training_cohort_proof_sha256':sha256(a.cohort/'verification.json'),'source_sha256':sha256(__file__),
        'binary_sha256':sha256(BINARY),'Phi_sha256':sha256(REFERENCE),'SDL_AUDIODRIVER':'dummy',
        'scope':'same .8/.3 first action, same shooting and zero Bomb, repeat action eight frames then frozen Phi'})
    reference=torch.jit.load(str(REFERENCE),map_location='cpu').eval()
    head=DualCollisionHead(reference.directions.detach().clone())
    head.load_state_dict(selected['head'],strict=True)
    items=[r for r in episodes['rows'] if r['seed'] in seeds]
    assert [r['seed'] for r in items]==seeds and all(r['all_physical_actions_equal_reference'] for r in items)
    with torch.inference_mode():
        proposals=[audit(r,reference,[head.eval()],torch.device('cpu')) for r in items]
    save_json(a.out/'first_proposals.json',{'rows':proposals})
    rows=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(trial,a.out,row,[(NAME,row['gates'][0]['first_proposal'])]) for row in proposals]):
            rows.append(future.result())
            save_json(a.out/'progress.json',{'audited_roots':len(rows),'rows':rows})
    rows.sort(key=lambda r:r['seed'])
    assert [r['seed'] for r in rows]==seeds
    result={'training_only':True,'gradient_updates':0,'audited_roots':len(rows),'Phi_clears':sum(r['Phi_clear'] for r in rows),
        'candidate_clears':sum(r['policies'][NAME]['normal_cleared'] for r in rows),
        'rescues':[r['seed'] for r in rows if not r['Phi_clear'] and r['policies'][NAME]['normal_cleared']],
        'regressions':[r['seed'] for r in rows if r['Phi_clear'] and not r['policies'][NAME]['normal_cleared']],
        'actual_native_replays':sum(len(r['actual_arms']) for r in rows),
        'actual_controls':sum(a['controls'] for r in rows for a in r['actual_arms']),'rows':rows}
    save_json(a.out/'verification.json',result)
    print('early forecast broader training screen audited',{k:v for k,v in result.items() if k!='rows'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('fit','cohort','screen','out'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
