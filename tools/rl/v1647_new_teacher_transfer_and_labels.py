"""Replay Stage 6B handoff and export locally verified new teacher labels."""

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

from tools.rl import v1620_reactive_teacher_action_data as export
from tools.rl import v1621_teacher_prefix_phi_6b as switch
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import identity
from touhou_rl.training_arena.logic import sha256


def main(teacher,cohort,out):
    identity()
    proof=export.read(teacher/'verification.json'); plan=export.read(teacher/'plan.json'); allocation=export.read(cohort/'plan.json')
    assert plan['training_only'] and proof['training_only'] and proof['actual_roots']==proof['teacher_clears']==2
    seeds=tuple(r['seed'] for r in proof['rows'])
    assert seeds==tuple(plan['seeds']) and set(seeds).issubset(allocation['seeds'])
    assert allocation['disjoint_from_development_validation_and_final'] and set(seeds).isdisjoint(allocation['known_seeds_excluded_from_allocation'])
    out.mkdir(exist_ok=False)
    paths=(Path(__file__),Path(export.__file__),Path(switch.__file__))
    for path in paths:
        shutil.copy2(path,out/path.name)
    save_json(out/'plan.json',{'training_only':True,'training_roots':seeds,'cohort_plan_sha256':sha256(cohort/'plan.json'),
        'teacher_proof_sha256':sha256(teacher/'verification.json'),'source_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in paths},
        'SDL_AUDIODRIVER':'dummy','scope':'natural replay of teacher through Stage 5 then frozen Phi; export both early and later measured action panels'})
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        outcomes=[pool.submit(switch.measure,(teacher,out,r),seeds) for r in proof['rows']]
        features=[pool.submit(export.gather,(teacher/f"seed-{r['seed']}",out,r),seeds) for r in proof['rows']]
        end=[f.result() for f in outcomes]
        save_json(out/'switch_verified.json',{'rows':end,'training_only':True,'clears':sum(r['teacher_until_6B_then_Phi_cleared'] for r in end)})
        shards=[f.result() for f in features]
    data={k:np.concatenate([r[k] for r in shards]) for k in shards[0]}
    file=out/'local_actions.npz'
    np.savez_compressed(file,**data)
    result={'training_only':True,'seeds':seeds,'actual_cases':len(end),'terminal_Phi_clears':sum(r['teacher_until_6B_then_Phi_cleared'] for r in end),
        'actual_origins':len(data['seed']),'actual_early_origins':int(np.sum(np.isin(data['stage'],[4,5]))),
        'actual_short_native_queries':data['physical_action'].size,'data_sha256':sha256(file),'gradient_updates':0}
    save_json(out/'verification.json',result)
    print('new cohort teacher handoff and action data',result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('teacher','cohort','out'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a.teacher,a.cohort,a.out)
    except Exception as e:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(e)})
        raise
