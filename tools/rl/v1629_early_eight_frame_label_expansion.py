"""Expand execution-aligned early resource labels across four training roots."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from tools.rl.v1591_stage5_action_hit_probe import FORK_BINARY, FORK_SHA
from tools.rl.v1624_early_eight_frame_action_contrast import measure, read
from touhou_rl.training_arena.logic import sha256


def rows_for(archive,seed,excluded):
    result=[]
    with np.load(archive,allow_pickle=False) as data:
        x=data['features']; stage=data['stage']; indices=data['source_index']
        valid=(data['seed']==seed)&(x[:,8]>.5)&(x[:,3]==0)&~np.isin(indices,list(excluded))
        for s in (4,5):
            candidates=np.flatnonzero(valid&(stage==s))
            assert len(candidates)>=6
            chosen=candidates[np.linspace(1,len(candidates)-2,3,dtype=int)]
            for j in chosen:
                result.append({'seed':seed,'index':int(indices[j]),'stage':s,'observation522':x[j,:522].tolist(),
                    'physical_action':data['physical_action'][j].tolist(),'fatal_held32':data['native_first_fatal_step'][j].tolist(),
                    'teacher_selected':int(data['teacher_selected_action'][j])})
    return result


def main(a):
    identity()
    assert sha256(FORK_BINARY)==FORK_SHA
    previous=read(a.previous/'verification.json')
    assert previous['training_only'] and previous['actual_origins']==12
    seen={(r['seed'],r['index']) for r in previous['rows']}
    blocks=[(a.teacher,a.data,(37408,37409)),(a.expansion,a.expansion_data,(37419,37428))]
    measure_jobs=[]; origins=[]; proof_files=[a.previous/'verification.json']
    for teachers,data,seeds in blocks:
        teacher_proof=read(teachers/'verification.json'); data_proof=read(data/'verification.json')
        assert teacher_proof['training_only'] and data_proof['training_only'] and tuple(data_proof['seeds'])==seeds
        archive=data/'local_actions.npz'; assert sha256(archive)==data_proof['data_sha256']
        proof_files.extend((teachers/'verification.json',data/'verification.json'))
        for seed in seeds:
            entry=next(r for r in teacher_proof['rows'] if r['seed']==seed)
            assert entry['teacher_cleared'] and entry['early_input_equal']
            choices=rows_for(archive,seed,[i for s,i in seen if s==seed])
            assert len(choices)==6
            origins.extend({k:r[k] for k in ('seed','index','stage')} for r in choices)
            measure_jobs.append((seed,entry,teachers/f'seed-{seed}',choices,a.out))
    unique={(r['seed'],r['index']) for r in origins}
    assert len(unique)==24 and unique.isdisjoint(seen)
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    save_json(a.out/'plan.json',{'training_only':True,'selected_before_native_queries':origins,
        'previous_proofs':{str(p):sha256(p) for p in proof_files},'source_sha256':sha256(__file__),
        'ordinary_sha256':sha256(BINARY),'fork_sha256':FORK_SHA,'Phi_sha256':sha256(REFERENCE),
        'SDL_AUDIODRIVER':'dummy','scope':'8-frame commitment then Phi, all original 36 physical arms plus dynamic Phi, fatal in first 32 frames'})
    rows=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(measure,job) for job in measure_jobs]):
            rows.extend(future.result())
            save_json(a.out/'progress.json',{'measured_origins':len(rows),'replayed_native_arms':sum(len(r['independently_replayed_arm_indices']) for r in rows)})
    rows.sort(key=lambda r:(r['seed'],r['index']))
    assert {(r['seed'],r['index']) for r in rows}==unique
    old=np.asarray([r['fatal_held32'] for r in rows])<16
    current=np.asarray([r['fatal_held8_then_phi'] for r in rows])<16
    assert np.array_equal(old[:,0],current[:,0])
    result={'training_only':True,'actual_origins':len(rows),'actual_native_arms':current.size,
        'hold32_risky_to_eight_safe':int(np.sum(old&~current)),'hold32_safe_to_eight_risky':int(np.sum(~old&current)),
        'ordinary_native_replays':sum(len(r['independently_replayed_arm_indices']) for r in rows),
        'rows':rows,'gradient_updates':0}
    save_json(a.out/'verification.json',result)
    print('additional actual early eight-frame labels',len(rows),current.size,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('teacher','data','expansion','expansion-data','previous','out'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
