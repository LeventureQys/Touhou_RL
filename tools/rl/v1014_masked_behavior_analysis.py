"""Check unchanged early play and characterize the learned late controller."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1005_phase_policy import PhasePolicy
from touhou_rl.training_arena.logic import sha256

torch.set_num_threads(1)
source=Path('.tmp_v1008_phase_feature_training_20261130/masked')
out=Path('.tmp_v1014_masked_behavior_20261130');out.mkdir(exist_ok=False);shutil.copy2(__file__,out/'runner_source.py')
record=json.loads((source/'results.json').read_text());checkpoint=source/'policy.ts'
model=torch.jit.load(str(checkpoint),map_location='cpu');assert not model.use_phase_features
foundation=Path('.tmp_v989_diverse_normal_ppo_20261130/initial.ts');base=torch.jit.load(str(foundation),map_location='cpu')
assert all(torch.equal(value,model.state_dict()['base.inner.'+key]) for key,value in base.state_dict().items())
without_shoot=PhasePolicy(foundation,False);without_shoot.load_state_dict(model.state_dict());without_shoot.eval()
with torch.no_grad():without_shoot.adjustment[-1].weight[3].zero_();without_shoot.adjustment[-1].bias[3].zero_()
rows=[];total_early=0;counter=np.zeros(6,np.int64)
for row in record['episodes']:
 seed=row['seed'];folder=source/'development'/f'campaign-{seed}'
 old_folder=Path('.tmp_v989_diverse_normal_ppo_20261130/initial-dev')/f'campaign-{seed}'
 with np.load(folder/'trajectory.npz',allow_pickle=False) as data:new={key:data[key].copy() for key in ('features','action','stage','frame','mask')}
 with np.load(old_folder/'trajectory.npz',allow_pickle=False) as data:old={key:data[key].copy() for key in ('features','action','stage','frame','mask')}
 stop=int(np.flatnonzero(new['stage']>=3)[0]);old_stop=int(np.flatnonzero(old['stage']>=3)[0]);assert stop==old_stop
 assert np.array_equal(new['features'][:stop,:394],old['features'][:stop])
 assert all(np.array_equal(new[key][:stop],old[key][:stop]) for key in ('action','stage','frame','mask'))
 total_early+=stop
 late=np.flatnonzero((new['stage']>=3)&(new['features'][:,8]>.5))[::32]
 x=torch.from_numpy(new['features'][late]).float();stats=np.zeros(6,np.int64)
 with torch.inference_mode():
  for chunk in x.split(512):
   logits,value=model(chunk);prior,_=base(chunk[:,:394].contiguous());no_shoot,_=without_shoot(chunk)
   other=chunk.clone();other[:,394:]=torch.flip(other[:,394:],dims=(0,))
   unchanged=model(other)
   assert torch.equal(logits,unchanged[0]) and torch.equal(value,unchanged[1])
   action=logits.argmax(-1);before=prior.argmax(-1)
   stats+=np.array([len(chunk),int((action!=before).sum()),int((action//4!=before//4).sum()),
                    int(((action//2)%2!=(before//2)%2).sum()),int((action%2!=before%2).sum()),int((action!=no_shoot.argmax(-1)).sum())])
 counter+=stats
 baseline=json.loads((old_folder/'episode.json').read_text())
 rows.append({'seed':seed,'baseline_clear':baseline['normal_cleared'],'candidate_clear':row['normal_cleared'],'early_exact_decisions':stop,'sample_counts':stats.tolist()})
result={'checkpoint_sha256':sha256(checkpoint),'frozen_base_parameters_equal':True,'first_three_stages_exact_decisions':total_early,'episodes':rows,
        'sample_count_columns':['states','any_action_changed_from_prior','movement_changed','shoot_changed','bomb_changed','learned_shoot_residual_intervention_changed_action'],
        'sample_totals':counter.tolist(),'new_wins':sum(r['candidate_clear'] and not r['baseline_clear'] for r in rows),
        'new_losses':sum(not r['candidate_clear'] and r['baseline_clear'] for r in rows),'masked_phase_inputs_invariant_in_samples':True,
        'scope':'same32 development, actual early trajectory parity; late decisions sampled every32 for diagnosis; shoot-head intervention is offline, not an end-to-end ablation result'}
save_json(out/'verification.json',result)
print('masked behavior',total_early,'early exact',counter.tolist(),'new wins/losses',result['new_wins'],result['new_losses'],flush=True)
