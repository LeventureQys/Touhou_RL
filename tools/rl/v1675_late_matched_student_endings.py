"""Measure frozen late students on the exact original failed training prefixes."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1377_fullending_option_teacher import batch_campaigns
from tools.rl.v1378_fullending_teacher_audit import audit
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from touhou_rl.training_arena.logic import sha256


def run(name,path,seed,base,source_sha,out):
    torch.set_num_threads(1)
    record=read(base/'episode.json')
    assert sha256(base/'episode.json')==source_sha and sha256(base/'trajectory.npz')==record['trajectory_sha256']
    assert record['natural_start'] and record['warm_prefix'] is None and not record['normal_cleared']
    with np.load(base/'trajectory.npz',allow_pickle=False) as f:
        data={k:f[k] for k in ('features','action','mask','frame','stage','option_decision')}
    x=data['features']
    allowed=(data['stage']==7)&((x[:,8]>.5)|(x[:,11]>.5))&(x[:,3]==0)&data['option_decision'].astype(bool)
    start=int(np.flatnonzero(allowed)[0])
    model=torch.jit.load(str(path)).eval()
    with torch.inference_mode():
        option=int(model(torch.from_numpy(x[start]))[0].argmax())
    result=batch_campaigns(out,[seed],path,base,record,data,start,[option])[0]
    assert result['end']!='frame_cap' and result['warm_prefix']['source_decisions']==start
    source=out/f'option-{option:02d}'/f'campaign-{seed}'
    reviewed=audit(source,path,out/'audit',replay=True)
    assert all(reviewed[k] for k in ('all_replayed576_equal','native_final_equal','all_actual72_inputs_equal','all_option_memory_equal'))
    with np.load(source/'trajectory.npz',allow_pickle=False) as f:
        assert np.array_equal(f['features'][0],x[start]) and (f['stage']==7).all()
        alternatives=int(((f['option']>0)&f['option_decision'].astype(bool)).sum())
    return {'seed':seed,'policy':name,'start_decision':start,'first_actual_option':option,'actual_interventions':alternatives,
        'nature_prefix_full_replayed':True,'normal_cleared':reviewed['normal_cleared'],'audited_controls':reviewed['decisions'],
        'episode_sha256':sha256(source/'episode.json'),'audit_sha256':sha256(out/'audit'/'verification.json')}


def main(args):
    identity()
    fit=read(args.fit/'verification.json')
    matched=read(args.teacher/'verification.json')
    assert fit['training_only'] and matched['training_only'] and matched['actual_teacher_clears']==matched['actual_roots']==2
    policies={name:args.fit/f'{name}.ts' for name in fit['models']}
    ids={name:sha256(p) for name,p in policies.items()}
    assert all(ids[name]==result['checkpoint_sha256'] for name,result in fit['models'].items())
    cases=[(row['seed'],Path(row['source']),read(args.teacher/f"seed-{row['seed']}"/'matched-prefix.json')) for row in matched['rows']]
    assert {seed for seed,_,_ in cases}=={37701,37726}
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,args.out/Path(__file__).name)
    save_json(args.out/'plan.json',{'training_only':True,'scope':'first 6B eligible decision of exact original recorded failed trajectory; use fixed actor through native ending',
        'source_sha256':sha256(__file__),'ordinary_sha256':sha256(BINARY),'Phi_sha256':sha256(REFERENCE),'SDL_AUDIODRIVER':'dummy',
        'teacher_proof_sha256':sha256(args.teacher/'verification.json'),'frozen_checkpoints':ids,
        'actual_initial_source_hashes':{seed:row['source_episode_sha256'] for seed,_,row in cases}})
    rows=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        tasks=[pool.submit(run,name,policy,seed,source,row['source_episode_sha256'],args.out/f'{name}-{seed}')
               for name,policy in policies.items() for seed,source,row in cases]
        for future in as_completed(tasks):
            rows.append(future.result())
            save_json(args.out/'progress.json',{'native_replays':len(rows)})
    result={'training_only':True,'audited_endings':len(rows),'audited_controls':sum(r['audited_controls'] for r in rows),
        'clears':{name:sum(r['normal_cleared'] for r in rows if r['policy']==name) for name in policies},'gradient_updates':0}
    save_json(args.out/'verification.json',{**result,'rows':sorted(rows,key=lambda r:(r['policy'],r['seed']))})
    print('matched 6B frozen students',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','teacher','out'):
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
