"""Collect continuous native repair teachers from distinct new training failures."""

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


def main(a):
    identity()
    assert sha256(teacher.teacher.BINARY)==FORK_SHA
    proof=teacher.read(a.resources/'verification.json')
    cohort=teacher.read(a.cohort/'verification.json'); plan=teacher.read(a.cohort/'plan.json')
    assert proof['training_only'] and cohort['training_only'] and cohort['actual_audited_games']==32
    assert plan['disjoint_from_development_validation_and_final']
    group=next(r for r in proof['cohorts'] if r['run']==str(a.cohort))
    assert group['inputs_sha256']==sha256(a.cohort/'verification.json')
    failed=[r for r in group['rows'] if not r['clear'] and '7' in r['entry']]
    lowest=min(failed,key=lambda r:(r['entry']['7']['lives_remaining'],r['entry']['7']['bombs_remaining'],r['seed']))
    stock=next(r for r in failed if r['entry']['7']['lives_remaining']==3 and r['entry']['7']['bombs_remaining']>=2)
    selected=[lowest,stock]; seeds=[r['seed'] for r in selected]
    assert seeds==[37706,37720] and set(seeds).issubset(plan['seeds'])
    assert set(seeds).isdisjoint(plan['known_seeds_excluded_from_allocation'])
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    save_json(a.out/'plan.json',{'training_only':True,'seeds':seeds,'rows':selected,'source_sha256':sha256(__file__),
        'runner_source_sha256':sha256(teacher.__file__),'reactive_teacher_source_sha256':sha256(teacher.teacher.__file__),
        'resource_survey_sha256':sha256(a.resources/'verification.json'),'Phi_sha256':sha256(REFERENCE),
        'ordinary_sha256':sha256(BINARY),'fork_sha256':FORK_SHA,'SDL_AUDIODRIVER':'dummy',
        'scope':'repeated native lookahead from Stage 4B, contrasted starting resources, independent input replay'})
    rows=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(teacher.run,a.out,r) for r in selected]):
            rows.append(future.result())
            save_json(a.out/'progress.json',{'audited_rows':rows})
    save_json(a.out/'verification.json',{'training_only':True,'actual_roots':len(rows),
        'teacher_clears':sum(r['teacher_cleared'] for r in rows),'rows':sorted(rows,key=lambda r:r['seed'])})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('resources','cohort','out'):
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
