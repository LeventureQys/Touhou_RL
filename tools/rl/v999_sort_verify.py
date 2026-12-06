import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v982_native_observation_verify import python_observation
from touhou_rl.training_arena.fast_logic import FastLogicEnv
source=Path('.tmp_v989_diverse_normal_ppo_20261130/initial-dev/campaign-35100')
row=json.loads((source/'episode.json').read_text());i=24704
with np.load(source/'trajectory.npz') as data:x,actions,masks,frames=[data[k].copy() for k in ('features','action','mask','frame')]
timeline=np.repeat(masks,frames-np.r_[0,frames[:-1]]).astype(np.int64)
out=Path('.tmp_v999_sort_probe_fixed_20261130');out.mkdir(exist_ok=False)
recipe=Recipe(**row['recipe'])
with FastLogicEnv('/root/v999_native_features_scalar_power_20261130/build/th08-sim','/root/v400-data/game',out/'native') as env:
 env.reset(row['seed']);env.sequence(timeline[:int(frames[i-1])-2]);before=env.state()
 env.observe(int(actions[i-2]),int(round(x[i-1,393]*32)),recipe)
 python_observation(env,before,int(actions[i-2]),int(round(x[i-1,393]*32)),recipe)
 env.sequence(timeline[env.frames:int(frames[i-1])]);state,native,_=env.observe(int(actions[i-1]),int(round(x[i,393]*32)),recipe)
 reference=python_observation(env,state,int(actions[i-1]),int(round(x[i,393]*32)),recipe)
 bad=np.flatnonzero(np.abs(reference-x[i])>1e-5)
 player=np.array([state['player_x'],state['player_y']],np.float32)
 beams=[]
 for b in env.hazards().lasers:
  dx=b.position[0]-player[0];dy=b.position[1]-player[1]
  power=dx**2+dy**2;mul=dx*dx+dy*dy
  beams.append(dict(slot=b.slot,position=b.position,dx=float(dx),dy=float(dy),power=float(power),mul=float(mul),power_bits=int(power.view(np.uint32)),mul_bits=int(mul.view(np.uint32))))
 result=dict(indices=bad.tolist(),source=x[i,bad].tolist(),native=native[bad].tolist(),python=reference[bad].tolist(),lasers=beams,state=state)
 save_json(out/'diagnostics.json',result)
 print("sort probe",result["indices"],"native-Python maximum",float(np.abs(native-reference).max()))
