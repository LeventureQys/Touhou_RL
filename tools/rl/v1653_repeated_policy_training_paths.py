"""Collect real on-policy training paths from the fixed repeated-repair student."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import roll, verify
from touhou_rl.training_arena.logic import sha256

WINS=(37401,37702)
LOSSES=(37414,37726)


def main(a):
    identity()
    fit=read(a.fit/'verification.json'); fp=read(a.fit/'plan.json')
    assert fit['training_only'] and fit['frozen_Phi']
    checkpoint=a.fit/'terminal.ts'; fixed=sha256(checkpoint)
    assert fixed==fit['models']['terminal']['checkpoint_sha256'] and fp['Phi_sha256']==sha256(REFERENCE)
    seeds=sorted(WINS+LOSSES); original={}; sources={}
    assert set(seeds).isdisjoint(fp['protected_never_gradient'])
    for cohort in a.cohorts:
        plan=read(cohort/'plan.json'); proof=read(cohort/'verification.json')
        assert plan['disjoint_from_development_validation_and_final'] and proof['actual_audited_games']==32
        selected={r['seed']:r for r in proof['rows'] if r['seed'] in seeds}
        assert set(selected).isdisjoint(original)
        original.update(selected); sources[str(cohort/'verification.json')]=sha256(cohort/'verification.json')
    assert set(original)==set(seeds) and {s for s,r in original.items() if r['normal_cleared']}==set(WINS)
    assert all(r['all_physical_actions_equal_reference'] for r in original.values())
    a.out.mkdir(exist_ok=False); (a.out/'audit').mkdir()
    shutil.copy2(__file__,a.out/Path(__file__).name)
    save_json(a.out/'plan.json',{'training_only':True,'seeds':seeds,'cohort_proof_sha256':sources,
        'source_sha256':sha256(__file__),'checkpoint_sha256':fixed,'fit_plan_sha256':sha256(a.fit/'plan.json'),
        'Phi_sha256':sha256(REFERENCE),'ordinary_sha256':sha256(BINARY),'SDL_AUDIODRIVER':'dummy',
        'recorded_Phi_wins':list(WINS),'recorded_Phi_losses':list(LOSSES),
        'scope':'new natural student whole trajectories, keep actual outcomes; subsequent local branches use only these training paths'})
    roll(a.out/'student',seeds,checkpoint)
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        checks=[f.result() for f in [pool.submit(verify,a.out,'student',seed,checkpoint,True) for seed in seeds]]
    rows=[]
    for c in checks:
        folder=a.out/'student'/f"campaign-{c['seed']}"; record=read(folder/'episode.json')
        assert sha256(folder/'trajectory.npz')==record['trajectory_sha256'] and sha256(checkpoint)==fixed
        with np.load(folder/'trajectory.npz',allow_pickle=False) as f:
            start=np.flatnonzero(f['option_decision'].astype(bool)&(f['option']>0))
            indices=[{'index':int(i),'stage':int(f['stage'][i]),'action':int(f['action'][i]),
                'prior':int(f['reference_action'][i]),'frame':int(f['frame'][i-1])} for i in start]
        rows.append({**c,'source':str(folder),'source_record_sha256':sha256(folder/'episode.json'),
            'trajectory_sha256':record['trajectory_sha256'],'Phi_clear':original[c['seed']]['normal_cleared'],
            'actual_intervention_indices':indices})
    save_json(a.out/'verification.json',{'training_only':True,'actual_roots':len(rows),'student_clears':sum(r['normal_cleared'] for r in rows),
        'Phi_clears':sum(r['Phi_clear'] for r in rows),'actual_controls':sum(r['decisions'] for r in rows),
        'actual_interventions':sum(len(r['actual_intervention_indices']) for r in rows),'native_full_replays':len(rows),'rows':rows})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohorts',type=Path,nargs=2,required=True)
    for name in ('fit','out'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
