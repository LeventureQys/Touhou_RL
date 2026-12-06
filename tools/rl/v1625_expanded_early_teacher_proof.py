"""Check the early-only repair hypothesis on newly audited training teachers."""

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
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1620_reactive_teacher_action_data import gather, read
from tools.rl.v1621_teacher_prefix_phi_6b import measure
from touhou_rl.training_arena.logic import sha256


def main(a):
    identity()
    assert a.seeds and set(a.seeds).issubset({37419,37428,37430}) and len(set(a.seeds))==len(a.seeds)
    allocation=read(a.expansion/'plan.json')
    assert allocation['training_only'] and set(a.seeds).issubset(allocation['seeds'])
    proof=a.expansion/'verification.json'
    if proof.is_file():
        candidates=read(proof)['rows']
    else:
        candidates=read(a.expansion/'progress.json')['audited_rows']
    chosen={r['seed']:r for r in candidates if r['seed'] in a.seeds}
    assert sorted(chosen)==sorted(a.seeds) and all(r['teacher_cleared'] and r['early_input_equal'] for r in chosen.values())
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    save_json(a.out/'plan.json',{'training_only':True,'seeds':sorted(chosen),'sources_after_independent_native_replay':chosen,
        'source_sha256':sha256(__file__),'teacher_allocation_sha256':sha256(a.expansion/'plan.json'),'SDL_AUDIODRIVER':'dummy',
        'scope':'local selected teacher actions and actual end with Phi controlled from first observed 6B frame'})
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        switch=[pool.submit(measure,(a.expansion,a.out,row)) for row in chosen.values()]
        data=[pool.submit(gather,(a.expansion/f'seed-{s}',a.out,row)) for s,row in chosen.items()]
        outcomes=[future.result() for future in switch]
        save_json(a.out/'switch_verified.json',{'training_only':True,'rows':sorted(outcomes,key=lambda x:x['seed']),
            'actual_cases':len(outcomes),'cleared':sum(r['teacher_until_6B_then_Phi_cleared'] for r in outcomes)})
        shards=[future.result() for future in data]
    values={k:np.concatenate([x[k] for x in shards]) for k in shards[0]}
    dataset=a.out/'local_actions.npz'
    np.savez_compressed(dataset,**values)
    result={'training_only':True,'seeds':sorted(chosen),'completed_natural_switches':len(outcomes),
        'terminal_Phi_clears':sum(r['teacher_until_6B_then_Phi_cleared'] for r in outcomes),
        'actual_origins':len(values['seed']),'actual_early_origins':int(np.sum(np.isin(values['stage'],[4,5]))),
        'actual_short_native_queries':values['physical_action'].size,'data_sha256':sha256(dataset),'gradient_updates':0}
    save_json(a.out/'verification.json',result)
    print('extended teacher prefix and data verified',result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expansion',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',required=True)
    args=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
