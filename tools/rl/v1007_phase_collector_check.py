"""Check both selectable collectors on the same real natural initial state."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v985_fast_campaign import batch_campaigns
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv

out=Path('.tmp_v1007_phase_collector_check_20261130');out.mkdir(exist_ok=False)
shutil.copy2(__file__,out/'runner_source.py')
recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)
old=batch_campaigns('/root/v988_native_features_optimized_20261130/build/th08-sim','/root/v400-data/game',out/'legacy',[32000],'.tmp_v989_diverse_normal_ppo_20261130/initial.ts',recipe,cap=128)
new=batch_campaigns('/root/v1004_native_phase_20261130/build/th08-sim','/root/v400-data/game',out/'phase',[32000],'.tmp_v1005_phase_policy_check_20261130/initial.ts',recipe,cap=128,env_class=PhaseLogicEnv)
with np.load(out/'legacy/campaign-32000/trajectory.npz') as first,np.load(out/'phase/campaign-32000/trajectory.npz') as second:
 assert np.array_equal(first['features'],second['features'][:,:394])
 assert all(np.array_equal(first[key],second[key]) for key in ['action','mask','frame','value','native_deaths_delta','native_bombs_spent','native_stage_change'])
save_json(out/'verification.json',{'frames':128,'native394_observations_and_actions_equal':True,'audio':old[0]['audio']+new[0]['audio'],
          'scope':'short real transport and policy parity check only; does not prove complete campaign or learned ability'})
print('legacy and phase collector parity checked',flush=True)
