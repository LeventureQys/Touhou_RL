"""Export audited teacher actions from balanced winning and losing starts."""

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
from touhou_rl.training_arena.logic import sha256


def main(source,out):
    identity()
    plan=read(source/'plan.json'); proof=read(source/'verification.json')
    assert plan['training_only'] and proof['training_only'] and proof['teacher_clears']==proof['actual_roots']==4
    seeds=tuple(r['seed'] for r in proof['rows'])
    assert set(seeds)==set(plan['original_wins']+plan['original_losses'])
    assert {r['seed'] for r in proof['rows'] if r['Phi_cleared']}==set(plan['original_wins'])
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'training_only':True,'seeds':seeds,'source_sha256':sha256(__file__),
        'teacher_proof_sha256':sha256(source/'verification.json'),'SDL_AUDIODRIVER':'dummy',
        'scope':'store actually chosen physical actions and all short native comparisons; verify every augmented observation independently'})
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(gather,(source/f"seed-{r['seed']}",out,r),seeds) for r in proof['rows']]
        shards=[f.result() for f in futures]
    data={k:np.concatenate([s[k] for s in shards]) for k in shards[0]}
    file=out/'local_actions.npz'; np.savez_compressed(file,**data)
    stats={str(s):{'original_clear':s in plan['original_wins'],'origins':int((data['seed']==s).sum()),
        'early':int(((data['seed']==s)&np.isin(data['stage'],[4,5])).sum())} for s in seeds}
    save_json(out/'verification.json',{'training_only':True,'seeds':seeds,'actual_origins':len(data['seed']),
        'actual_early_origins':sum(r['early'] for r in stats.values()),'actual_short_native_queries':int(data['physical_action'].size),
        'data_sha256':sha256(file),'seed_coverage':stats,'gradient_updates':0})
    print('balanced teacher observation rows',stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a.source,a.out)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
