"""Verify phase observations on complete real native on-policy input traces."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,save_json
from touhou_rl.training_arena.logic import LogicEnv,sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv


def verify(job):
    binary,reference,game,source,folder=job
    source,folder=Path(source),Path(folder);row=json.loads((source/'episode.json').read_text())
    assert row['warm_prefix'] is None and sha256(source/'trajectory.npz')==row['trajectory_sha256']
    with np.load(source/'trajectory.npz',allow_pickle=False) as data:part={key:data[key].copy() for key in data.files}
    x=part['features'];actions=part['action'];masks=part['mask'];frames=part['frame']
    values=np.empty((len(x),522),np.float32);hashes=[];recipe=Recipe(**row['recipe'])
    maximum=0.
    with PhaseLogicEnv(binary,game,folder/'phase') as env:
        env.reset(row['seed']);assert env.reset_reply['hash']==row['reset_hash']
        state,vector,reply=env.observe(2,0,recipe);cooldown=0
        same_state,same_vector,same_reply=env.observe(2,0,recipe)
        assert state==same_state and reply['hash']==same_reply['hash'] and np.array_equal(vector,same_vector)
        channel=env.channel
        for i,(action,mask,frame) in enumerate(zip(actions,masks,frames)):
            error=float(np.abs(vector[:394]-x[i]).max());maximum=max(maximum,error)
            assert error==0,(row['seed'],i,error)
            values[i]=vector
            state,vector,cooldown,info,status=env.fast_step(int(action),int(mask),cooldown,recipe,int(frame)-env.frames)
            assert env.channel is channel and env.frames==int(frame)
            hashes.append(int(info['reply']['hash'],16))
        final=state;audio=env.audio
    references=[]
    with LogicEnv(reference,game,folder/'reference') as env:
        env.reset(row['seed'])
        for mask,frame in zip(masks,frames):
            state,info=env.step(int(mask),int(frame)-env.frames)
            references.append(int(info['reply']['hash'],16))
        reference_audio=env.audio
    assert np.array_equal(hashes,references)
    physical=lambda state:{k:v for k,v in state.items() if k!='stage_generation'}
    assert physical(final)==physical(state)==physical(row['final_state'])
    part['features']=values
    np.savez_compressed(folder/'trajectory.npz',**part)
    np.save(folder/'phase_hashes.npy',np.asarray(hashes,np.uint64));np.save(folder/'reference_hashes.npy',np.asarray(references,np.uint64))
    extended=dict(row);extended.update(observation_features=522,observation_encoder='native394-v1 plus phase128-v1',
        trajectory_sha256=sha256(folder/'trajectory.npz'),extended_from={'folder':str(source),'record_sha256':sha256(source/'episode.json'),'trajectory_sha256':row['trajectory_sha256']})
    save_json(folder/'episode.json',extended)
    extras=values[:,394:];result={'seed':row['seed'],'source':str(source),'decisions':len(x),'frames':row['frames'],'native394_max_error':maximum,
        'phase_feature_min':extras.min(0).tolist(),'phase_feature_max':extras.max(0).tolist(),'nonconstant_phase_features':int((np.ptp(extras,axis=0)>0).sum()),
        'hash_mismatches':0,'final_physics_equal':True,'repeated_observation_hash_unchanged':True,'audio':audio+reference_audio,
        'trajectory_sha256':extended['trajectory_sha256'],'scope':'same actual inputs, no future stepping or state writes; appended current timers only; not a new success or learned gain'}
    save_json(folder/'verification.json',result)
    print('phase features verified',row['seed'],len(x),'base error',maximum,'hash mismatches0','varying extras',result['nonconstant_phase_features'],flush=True)
    return result


def main(args):
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/'runner_source.py')
    jobs=[tuple(map(str,(args.binary,args.reference,args.game,source,args.out/f'case-{i}'))) for i,source in enumerate(args.sources)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:rows=list(pool.map(verify,jobs))
    save_json(args.out/'verification.json',{'binary_sha256':sha256(args.binary),'reference_sha256':sha256(args.reference),'cases':rows,
        'all_native394_exact':True,'all_hashes_equal':True,'decisions':sum(r['decisions'] for r in rows),'scope':'complete input replay and current phase export; no full-game policy or stability claim'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','reference','game','out'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--sources',type=Path,nargs='+',required=True);parser.add_argument('--workers',type=int,default=2)
    main(parser.parse_args())
