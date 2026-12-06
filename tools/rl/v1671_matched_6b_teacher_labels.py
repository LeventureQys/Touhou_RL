"""Export causal observations and native action labels from the two matched 6B rescues."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1620_reactive_teacher_action_data import gather, read
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from touhou_rl.training_arena.logic import sha256


def main(source,out):
    identity()
    proof=read(source/'verification.json')
    assert proof['training_only'] and proof['actual_teacher_clears']==proof['actual_roots']==2
    seeds={r['seed'] for r in proof['rows']}
    assert seeds=={37701,37726} and all(row['same_6B_entry'] for row in proof['rows'])
    assert all(not row['source_normal_cleared'] and row['teacher_normal_cleared'] for row in proof['rows'])
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'training_only':True,'source_proof_sha256':sha256(source/'verification.json'),
        'source_sha256':sha256(__file__),'SDL_AUDIODRIVER':'dummy','seeds':sorted(seeds),
        'scope':'actual matched-entry teacher actions and real native short queries; later results only used as labels'})
    jobs=[(source/f"seed-{row['seed']}",out,{**row,'independent_replay_sha256':row['replay_sha256']}) for row in proof['rows']]
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        shards=[job.result() for job in [pool.submit(gather,case,seeds) for case in jobs]]
    rows={key:np.concatenate([data[key] for data in shards]) for key in shards[0]}
    assert set(rows['seed'])==seeds and (rows['stage']==7).all()
    archive=out/'local_actions.npz'
    np.savez_compressed(archive,**rows)
    configs=list(out.glob('shards/*/game/th08.cfg'))
    assert len(configs)==len(seeds)
    for path in configs:
        assert all(decode(path).get(k)==0 for k in FIELDS)
    result={'training_only':True,'actual_origins':len(rows['seed']),'actual_native_short_queries':rows['physical_action'].size,
        'actual_committed_repairs':int((rows['teacher_selected_action']>=0).sum()),
        'actual_zero_Bomb_origins':int((rows['features'][:,3]==0).sum()),'private_audio_configs_muted':len(configs),
        'data_sha256':sha256(archive),'seeds':sorted(seeds),'gradient_updates':0}
    save_json(out/'verification.json',result)
    print('matched 6B labels',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a.source,a.out)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
