"""Verify teacher coverage on the remaining first-intervention training failures."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1591_stage5_action_hit_probe import FORK_SHA
from tools.rl import v1617_stage6b_reactive_teacher_pairs as teacher
from touhou_rl.training_arena.logic import sha256


def main(pairs, survey, switch, out):
    identity()
    assert sha256(teacher.teacher.BINARY)==FORK_SHA
    paths=[d/'verification.json' for d in (pairs,survey,switch)]
    p,s,a=(teacher.read(path) for path in paths)
    assert all(doc['training_only'] for doc in (p,s,a)) and a['cleared_after_6B_switch']==2
    assert p['actual_training_roots']==32 and p['hindsight_upper_bound']==28
    excluded={r['seed'] for r in a['rows']}
    seeds=sorted(set(p['both_policies_fail_where_Phi_failed'])-excluded)
    assert seeds==[37419,37428,37430]
    roots=[r for r in s['rows'] if r['seed'] in seeds]
    assert [r['seed'] for r in roots]==seeds and all(r['training_only'] for r in roots)
    out.mkdir(exist_ok=False)
    source=Path(__file__)
    shutil.copy2(source,out/source.name)
    save_json(out/'plan.json',{'seeds':seeds,'training_only':True,'SDL_AUDIODRIVER':'dummy',
        'ordinary_sha256':sha256(BINARY),'fork_sha256':FORK_SHA,'Phi_sha256':sha256(REFERENCE),
        'sources':{str(p.relative_to(ROOT)):sha256(p) for p in (source,Path(teacher.__file__),Path(teacher.teacher.__file__))},
        'seed_and_switch_proofs':{str(p):sha256(p) for p in paths},'max_workers':2,
        'scope':'same natural repeated repair teacher on each uncovered training failure; verify ending before admitting data'})
    rows=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(teacher.run,out,r) for r in roots]
        for future in as_completed(futures):
            rows.append(future.result())
            save_json(out/'progress.json',{'audited_rows':rows})
    save_json(out/'verification.json',{'training_only':True,'gradient_updates':0,'actual_roots':len(rows),
        'teacher_clears':sum(r['teacher_cleared'] for r in rows),'rows':sorted(rows,key=lambda r:r['seed'])})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('pairs','survey','switch','out'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a.pairs,a.survey,a.switch,a.out)
    except Exception as e:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(e)})
        raise
