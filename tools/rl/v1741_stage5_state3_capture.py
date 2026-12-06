"""Acquire state-3 terminal labels at clocks implementable on the running policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1682_fresh_late_training_cohort import STATE3_TRAINING_SEEDS
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1736_stage5_state3_endings import run
from touhou_rl.training_arena.logic import sha256

SCREEN = tuple(range(39400,39412))
AGES = (85,105,115)
ROOTS = (38602,38603,38604,38605,38606,38607,38608,38609,38610,
         38901,38905,38908,38910,38913,38914,38915)
ANCHOR_CLOCKS = {38900:(85,),38906:(85,105),38909:(85,),38912:(85,105)}


def find_age(row, age):
    path = Path(row['source'])/'trajectory.npz'
    assert sha256(path)==row['trajectory_sha256']
    with np.load(path,allow_pickle=False) as q:
        x,stage = q['features'],q['stage']
    scope = (stage==5)&(x[:,11]>.5)&(x[:,8]<.5)&(x[:,3]==0)
    start = np.flatnonzero(scope&~np.r_[False,scope[:-1]])
    end = np.flatnonzero(scope&~np.r_[scope[1:],False])
    for a,b in zip(start,end):
        if b-a>=age:
            i = int(a+age)
            # The trigger is already observable at i. A shortened hold is
            # outside this full eight-frame label set and is logged separately.
            return (i,int(b-i+1))
    return None,0


def main(args):
    identity()
    protected = set(read(args.protection/'plan.json')['protected_never_gradient'])|set(SCREEN)
    panel = registry()
    if args.expanded_cohort:
        cohort_plan = read(args.expanded_cohort/'plan.json')
        assert cohort_plan['seeds']==list(STATE3_TRAINING_SEEDS) and cohort_plan['registered_final_panels']==panel
        cohorts = [args.expanded_cohort]
        roots = STATE3_TRAINING_SEEDS
    else:
        cohorts = args.cohorts
        roots = ROOTS
    schedule = ANCHOR_CLOCKS if args.anchor_clocks else {seed:(AGES[k%2],115) for k,seed in enumerate(roots)}
    assert set(schedule).isdisjoint(protected)
    rows = {}
    for folder in cohorts:
        proof = read(folder/'verification.json')
        assert proof['training_only'] and proof['all_actions_are_frozen_reference']
        for row in proof['rows']:
            if row['seed'] in schedule:
                assert row['seed'] not in rows
                rows[row['seed']] = row
    assert set(rows)==set(schedule)
    out = args.out
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    candidates = []
    for seed,clocks in schedule.items():
        for age in clocks:
            i,residual = find_age(rows[seed],age)
            candidates.append({'seed':seed,'age_decisions':age,'index':i,'remaining_scope_decisions':residual,
                               'run':i is not None and residual>=4})
    save_json(out/'plan.json',{'training_only':True,'candidates':candidates,'roots':list(schedule),'Phi_sha256':sha256(REFERENCE),
        'binary_sha256':sha256(BINARY),'registered_final_panels':panel,'SDL_AUDIODRIVER':'dummy',
        'source_sha256':sha256(__file__),'cohort_proof_sha256':{str(p):sha256(p/'verification.json') for p in cohorts},
        'protected_never_gradient':sorted(protected),'selection':'first online clock reached in zero-Bomb state 3; capture all full holds'})
    result = []
    with ProcessPoolExecutor(max_workers=2 if args.anchor_clocks else 4,mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = {pool.submit(run,rows[c['seed']],out/f"seed-{c['seed']}-age-{c['age_decisions']}",c['age_decisions']):c
                for c in candidates if c['run']}
        for f in as_completed(jobs):
            item,c = f.result(),jobs[f]
            assert item['source_index']==c['index'] and item['seed']==c['seed']
            result.append({**item,'age_decisions':c['age_decisions']})
            save_json(out/'progress.json',{'actual_origins':len(result),'planned_origins':len(jobs)})
    assert len(result)==sum(c['run'] for c in candidates) and registry()==panel
    arms = [(r,a) for r in result for a in r['arms']]
    summary = {'training_only':True,'gradient_updates':0,'actual_roots':len(set(r['seed'] for r in result)),
        'actual_origins':len(result),'actual_complete_native_replays':len(arms),'actual_controls':sum(a['decisions'] for _,a in arms),
        'actual_rescue_arms':sum(a['normal_cleared'] and not r['Phi_clear'] for r,a in arms),
        'actual_regressions':sum(not a['normal_cleared'] and r['Phi_clear'] for r,a in arms),
        'private_audio_configs_muted':2*len(arms)}
    save_json(out/'verification.json',{**summary,'rows':sorted(result,key=lambda r:(r['seed'],r['age_decisions']))})
    print('state-3 native clock capture',summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--cohorts',type=Path,nargs=2)
    source.add_argument('--expanded-cohort',type=Path)
    parser.add_argument('--protection',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--anchor-clocks',action='store_true')
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists() and not (args.expanded_cohort and args.anchor_clocks)
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
