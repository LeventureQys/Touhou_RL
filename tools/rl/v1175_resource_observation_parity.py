"""Verify the selective auxiliary forecast on a full actual resource student trajectory."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json,action_mask
from tools.rl.v1058_terminal_branch_teacher import BINARY,RECIPE
from touhou_rl.training_arena.resource_logic import ResourceLogicEnv
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False);torch.set_num_threads(1);deadline=time.monotonic()+1800
    while not (args.source/'episode.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('complete actual cold trajectory required')
        time.sleep(5)
    row=json.loads((args.source/'episode.json').read_text())
    assert row['warm_prefix'] is None and row['start_stage']==0 and row['observation_features']==576
    assert sha256(args.source/'trajectory.npz')==row['trajectory_sha256'] and sha256(args.checkpoint)==row['checkpoint_sha256']
    model=torch.jit.load(str(args.checkpoint),map_location='cpu').eval();assert model.residual_stage==3
    with np.load(args.source/'trajectory.npz',allow_pickle=False) as data:
        x=data['features'].copy();actions=data['action'].copy();masks=data['mask'].copy();frames=data['frame'].copy()
    skipped=0;active=0;started=time.perf_counter()
    with ResourceLogicEnv(BINARY,'/root/v400-data/game',args.out/'engine') as env:
        reset=env.reset(row['seed']);assert reset==row['reset_state'] and env.reset_reply['hash']==row['reset_hash']
        cd=0;state,vector,_=env.observe(2,cd,RECIPE)
        with torch.inference_mode():
            for i in range(len(x)):
                assert np.array_equal(vector[:522],x[i,:522]),(i,'original522')
                if state['stage'] in (4,5) and state['player_state']==0:
                    active+=1;assert np.array_equal(vector,x[i]),(i,'active576')
                else:
                    skipped+=1;assert not vector[522:].any()
                logits,_=model(torch.from_numpy(vector));assert int(logits.argmax())==int(actions[i]),(i,'actor action')
                assert action_mask(int(actions[i]))==int(masks[i])
                step=int(frames[i])-env.frames;assert step in (1,2)
                state,vector,cd,info,native=env.fast_step(int(actions[i]),int(masks[i]),cd,RECIPE,step)
        assert state==row['final_state'] and native==row['final_native_status']
        env.close()
        save_json(args.out/'verification.json',{'source':str(args.source),'source_record_sha256':sha256(args.source/'episode.json'),
                  'checkpoint_sha256':sha256(args.checkpoint),'decisions':len(x),'all_original522_equal':True,
                  'all_active576_equal':True,'all_neural_actions_equal':True,'native_final_status':native,
                  'inactive_forecast_reads_skipped':skipped,'active_forecast_reads':active,'seconds':time.perf_counter()-started,'audio':env.audio,
                  'scope':'complete actual cold resource student trace parity; inactive54 explicitly zero padded and never used by this stage/PS-gated policy; no future logic query'})
    print('selective resource observations/actions equal',len(x),'inactive forecast reads avoided',skipped,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('.tmp_v1166_resource_collision_training_20261130/candidate-0/training/campaign-36500'))
    parser.add_argument('--checkpoint',type=Path,default=Path('.tmp_v1166_resource_collision_training_20261130/candidate-0/policy.ts'))
    parser.add_argument('--out',type=Path,default=Path('.tmp_v1175_resource_observation_parity_20261130'))
    main(parser.parse_args())
