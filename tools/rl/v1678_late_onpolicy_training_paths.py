"""Collect frozen 6B student paths on balanced original winners and losers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import roll
from tools.rl.v1674_late_teacher_screen import check
from touhou_rl.training_arena.logic import sha256

WINS=(37703,37714,37721,37729)
LOSSES=(37707,37711,37716,37730)


def main(args):
    identity()
    model=args.fit/'local_risk.ts'
    checkpoint=sha256(model)
    fit=read(args.fit/'verification.json')
    protection=read(args.fit/'plan.json')
    base_proof=args.cohort/'verification.json'
    base=read(base_proof)
    assert fit['training_only'] and fit['frozen_Phi'] and checkpoint==fit['models']['local_risk']['checkpoint_sha256']
    assert base['training_only'] and base['actual_audited_games']==32
    assert read(args.cohort/'plan.json')['disjoint_from_development_validation_and_final']
    seeds=sorted(WINS+LOSSES)
    assert set(seeds).isdisjoint(protection['protected_never_gradient'])
    refs={r['seed']:r for r in base['rows'] if r['seed'] in seeds}
    assert set(refs)==set(seeds) and {s for s,r in refs.items() if r['normal_cleared']}==set(WINS)
    for row in refs.values():
        src=Path(row['source'])
        assert row['all_physical_actions_equal_reference'] and sha256(src/'episode.json')==row['record_sha256']
        assert sha256(src/'trajectory.npz')==row['trajectory_sha256']
    args.out.mkdir(exist_ok=False)
    (args.out/'audit').mkdir()
    paths=(Path(__file__),ROOT/'tools/rl/v1674_late_teacher_screen.py')
    for path in paths:
        shutil.copy2(path,args.out/path.name)
    save_json(args.out/'plan.json',{'training_only':True,'seeds':seeds,'original_wins':WINS,'original_losses':LOSSES,
        'checkpoint_sha256':checkpoint,'Phi_sha256':sha256(REFERENCE),'simulator_sha256':sha256(BINARY),
        'baseline_proof_sha256':sha256(base_proof),'SDL_AUDIODRIVER':'dummy',
        'source_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for p in paths},
        'scope':'balanced natural training roots, exactly the same pre-6B path as Phi, late changes use frozen student'})
    rows=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        for i in (0,4):
            batch=seeds[i:i+4]
            assert sha256(model)==checkpoint
            roll(args.out/'student',batch,model)
            jobs=[pool.submit(check,args.out,'student',s,model,True,Path(refs[s]['source'])) for s in batch]
            for job in jobs:
                row=job.result(); seed=row['seed']
                source=args.out/'student'/f'campaign-{seed}'
                episode=read(source/'episode.json')
                assert sha256(source/'trajectory.npz')==episode['trajectory_sha256'] and episode['checkpoint_sha256']==checkpoint
                rows.append({**row,'source':str(source),'source_record_sha256':sha256(source/'episode.json'),
                    'trajectory_sha256':episode['trajectory_sha256'],'Phi_cleared':refs[seed]['normal_cleared']})
            save_json(args.out/'progress.json',{'fully_audited_games':len(rows)})
    assert len(rows)==8 and all(row['full_native_replay'] for row in rows)
    result={'training_only':True,'actual_roots':len(rows),'native_full_replays':len(rows),'Phi_clears':len(WINS),
        'student_clears':sum(row['native_clear'] for row in rows),'actual_controls':sum(row['controls'] for row in rows),
        'actual_starts':sum(row['intervention_starts'] for row in rows),
        'exact_pre6B_controls':sum(row['identical_pre6B_controls'] for row in rows),
        'rescues':[r['seed'] for r in rows if r['native_clear'] and not r['Phi_cleared']],
        'regressions':[r['seed'] for r in rows if r['Phi_cleared'] and not r['native_clear']],'gradient_updates':0}
    save_json(args.out/'verification.json',{**result,'rows':rows})
    print('late student balanced training states',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','cohort','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
