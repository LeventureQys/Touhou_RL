"""Check selective auxiliary observations on the exact current frozen terminal NN."""
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v1254_campaign_fast_rollouts import initialize
from tools.rl.v1058_terminal_branch_teacher import BINARY,RECIPE
from tools.rl.v904_logic_learning import save_json,action_mask
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv,risk_active
from touhou_rl.training_arena.logic import sha256

def main():
    out=Path('.tmp_v1253_terminal_observation_parity_20261130');out.mkdir(exist_ok=False);torch.set_num_threads(1)
    checkpoint=Path('.tmp_v1243_wide_gate_refinement_20261130/candidate-0/policy.ts')
    source=checkpoint.parent/'training/campaign-36507';row=json.loads((source/'episode.json').read_text())
    assert row['start_stage']==7 and row['warm_prefix'] is not None and row['observation_features']==576
    assert sha256(checkpoint)==row['checkpoint_sha256'] and sha256(source/'trajectory.npz')==row['trajectory_sha256']
    prefix=Path(row['warm_prefix']['folder']);assert sha256(prefix/'metadata.json')==row['warm_prefix']['metadata_sha256']
    model=torch.jit.load(str(checkpoint)).eval();assert model.residual_stage==7
    with np.load(source/'trajectory.npz',allow_pickle=False) as d:x=d['features'].copy();actions=d['action'].copy();masks=d['mask'].copy();frames=d['frame'].copy()
    slot=initialize((BINARY,'/root/v400-data/game',out/'engine',row['seed'],RECIPE,180000,91200+row['seed'],CampaignLogicEnv,str(prefix)))
    env=slot['env'];state=slot['state'];vector=slot['vector'];cd=slot['cooldown'];active=skipped=0;started=time.perf_counter()
    try:
        with torch.no_grad():
            for i in range(len(x)):
                assert np.array_equal(vector[:522],x[i,:522]),(i,'original522')
                if risk_active(state):active+=1;assert np.array_equal(vector,x[i]),(i,'active576')
                else:skipped+=1;assert not vector[522:].any()
                logits,_=model(torch.from_numpy(vector));assert int(logits.argmax())==int(actions[i]),(i,'NN action')
                assert action_mask(int(actions[i]))==int(masks[i]);step=int(frames[i])-env.frames;assert step in (1,2)
                state,vector,cd,info,native=env.fast_step(int(actions[i]),int(masks[i]),cd,RECIPE,step)
        assert state==row['final_state'] and native==row['final_native_status']
        env.close()
        save_json(out/'verification.json',{'source':str(source),'source_record_sha256':sha256(source/'episode.json'),
            'checkpoint_sha256':sha256(checkpoint),'decisions':len(x),'all_original522_equal':True,'all_active576_equal':True,
            'all_neural_actions_equal':True,'native_final_status':native,'inactive_forecast_reads_skipped':skipped,
            'active_forecast_reads':active,'seconds':time.perf_counter()-started,'audio':env.audio,
            'scope':'current exact frozen terminal NN on full actual warm suffix, combined with independent full-cold composite parity; inactive54 padding explicit, no native state/action change'})
        print('current terminal NN selective observation parity',len(x),'skipped',skipped,flush=True)
    finally:
        env.close()

if __name__=='__main__':main()
