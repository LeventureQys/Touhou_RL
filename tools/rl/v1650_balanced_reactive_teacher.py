"""Compare continuous native repair on original wins and original losses."""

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

WINNERS=(37702,37713)
LOSERS=(37726,37728)


def main(a):
    identity()
    assert sha256(teacher.teacher.BINARY)==FORK_SHA
    allocation=teacher.read(a.cohort/'plan.json'); audited=teacher.read(a.cohort/'verification.json')
    assert allocation['disjoint_from_development_validation_and_final'] and audited['training_only']
    assert audited['actual_audited_games']==32
    seeds=set(WINNERS+LOSERS)
    assert seeds.issubset(allocation['seeds']) and seeds.isdisjoint(allocation['known_seeds_excluded_from_allocation'])
    original={r['seed']:r for r in audited['rows'] if r['seed'] in seeds}
    assert {s for s,r in original.items() if r['normal_cleared']}==set(WINNERS)
    assert all(r['all_physical_actions_equal_reference'] for r in original.values())
    positive=teacher.read(a.harmed/'verification.json'); negative=teacher.read(a.unrescued/'verification.json')
    assert positive['training_only'] and negative['training_only']
    regressions=positive['models']['categorical']['causal_out_of_fold']['1.0']['regressions']
    assert set(WINNERS).issubset(regressions)
    for seed in LOSERS:
        row=next(r for r in negative['rows'] if r['seed']==seed)
        assert not row['Phi_clear'] and all(not arm['normal_cleared'] for arm in row['actual_arms'])
    rows_in=[{**original[s],'source_record_sha256':original[s]['record_sha256']} for s in (37702,37726,37713,37728)]
    a.out.mkdir(exist_ok=False)
    sources=(Path(__file__),Path(teacher.__file__),Path(teacher.teacher.__file__))
    for source in sources:
        shutil.copy2(source,a.out/source.name)
    save_json(a.out/'plan.json',{'training_only':True,'original_wins':WINNERS,'original_losses':LOSERS,
        'cohort_proof_sha256':sha256(a.cohort/'verification.json'),'harmed_proof_sha256':sha256(a.harmed/'verification.json'),
        'unrescued_proof_sha256':sha256(a.unrescued/'verification.json'),'source_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in sources},
        'Phi_sha256':sha256(REFERENCE),'ordinary_sha256':sha256(BINARY),'fork_sha256':FORK_SHA,
        'SDL_AUDIODRIVER':'dummy','max_workers':3,'scope':'same repeated teacher; count both kept wins and rescued losses in selected training roots'})
    rows=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        for f in as_completed([pool.submit(teacher.run,a.out,r) for r in rows_in]):
            r=f.result()
            assert r['Phi_cleared']==original[r['seed']]['normal_cleared']
            rows.append(r)
            save_json(a.out/'progress.json',{'audited_rows':rows})
    assert {r['seed'] for r in rows}==seeds
    report={'training_only':True,'actual_roots':len(rows),'baseline_clears':sum(r['Phi_cleared'] for r in rows),
        'teacher_clears':sum(r['teacher_cleared'] for r in rows),
        'rescues':[r['seed'] for r in rows if not r['Phi_cleared'] and r['teacher_cleared']],
        'regressions':[r['seed'] for r in rows if r['Phi_cleared'] and not r['teacher_cleared']],
        'full_teacher_frames':sum(r['frames'] for r in rows),'gradient_updates':0,'rows':sorted(rows,key=lambda r:r['seed'])}
    save_json(a.out/'verification.json',report)
    print('balanced repeated teacher ending', {k:v for k,v in report.items() if k!='rows'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('cohort','harmed','unrescued','out'):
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
