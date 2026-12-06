"""Check unchanged real native522 and state while reading extra geometry."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import RECIPE,BINARY
from touhou_rl.training_arena.dual_horizon import DualHorizonEnv
from touhou_rl.training_arena.logic import sha256


def main():
    out=Path('.tmp_v1145_dual_horizon_parity_20261130');out.mkdir(exist_ok=False)
    source=Path('.tmp_v1089_diverse_training_reference_20261130/reference/campaign-36500')
    row=json.loads((source/'episode.json').read_text());assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
    with np.load(source/'trajectory.npz',allow_pickle=False) as data:
        x=data['features'].copy();a=data['action'].copy();masks=data['mask'].copy();frames=data['frame'].copy()
    with DualHorizonEnv(BINARY,'/root/v400-data/game',out/'engine') as env:
        reset=env.reset(row['seed']);assert reset==row['reset_state'] and env.reset_reply['hash']==row['reset_hash']
        state,vector,_=env.observe(2,0,RECIPE);assert np.array_equal(vector[:522],x[0]) and vector.shape==(576,)
        cd=0
        for i,(action,mask) in enumerate(zip(a,masks)):
            state,vector,cd,info,native=env.fast_step(int(action),int(mask),cd,RECIPE,2)
            assert env.frames==frames[i] and np.isfinite(vector).all()
            if i+1<len(x):assert np.array_equal(vector[:522],x[i+1]),(i,'native522 changed')
            if (i+1)%8192==0:print('dual current-state parity',i+1,env.frames,flush=True)
        assert native==row['final_native_status']
        differences={k:[row['final_state'][k],v] for k,v in state.items() if row['final_state'][k]!=v}
        assert set(differences).issubset({'stage_generation'})
        env.close()
        save_json(out/'verification.json',{'source_record_sha256':sha256(source/'episode.json'),'seed':row['seed'],
                  'decisions':len(a),'frames':env.frames,'all_original522_inputs_equal':True,'native_final_status':native,
                  'observer_origin_differences':differences,'audio':env.audio,'binary_sha256':sha256(BINARY),
                  'scope':'same actual inputs and physics; extra54 use current native geometry extrapolation only, zero game advance per peek; no student performance'})
    print('dual observation complete actual parity',len(a),flush=True)


if __name__=='__main__':main()
