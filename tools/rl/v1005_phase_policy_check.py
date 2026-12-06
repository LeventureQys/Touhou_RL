"""Verify zero-residual phase policy behavior on complete real input traces."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1005_phase_policy import PhasePolicy,export_phase
from touhou_rl.training_arena.logic import sha256

torch.set_num_threads(1);torch.manual_seed(1005)
out=Path('.tmp_v1005_phase_policy_check_20261130');out.mkdir(exist_ok=False)
shutil.copy2(__file__,out/'runner_source.py');shutil.copy2(Path(__file__).with_name('v1005_phase_policy.py'),out/'policy_source.py')
foundation=Path('.tmp_v989_diverse_normal_ppo_20261130/initial.ts')
model=PhasePolicy(foundation);checkpoint=out/'initial.ts';export_phase(model,checkpoint)
scripted=torch.jit.load(str(checkpoint),map_location='cpu');base=torch.jit.load(str(foundation),map_location='cpu')
records=[]
for index in range(2):
 folder=Path(f'.tmp_v1004_phase_features_verified_20261130/case-{index}');row=json.loads((folder/'episode.json').read_text())
 with np.load(folder/'trajectory.npz',allow_pickle=False) as data:x=torch.from_numpy(data['features'].copy()).float()
 max_logit=max_value=0.;actions_differ=0
 with torch.inference_mode():
  for chunk in x.split(512):
   logits,value=scripted(chunk);old_logits,old_value=base(chunk[:,:394].contiguous())
   max_logit=max(max_logit,float((logits-old_logits).abs().max()));max_value=max(max_value,float((value-old_value).abs().max()))
   actions_differ+=int((logits.argmax(-1)!=old_logits.argmax(-1)).sum())
 assert max_logit==max_value==0 and actions_differ==0
 records.append({'seed':row['seed'],'decisions':len(x),'max_logit_error':max_logit,'max_value_error':max_value,'actions_differ':actions_differ,
                 'source_sha256':sha256(folder/'trajectory.npz')})
save_json(out/'verification.json',{'checkpoint_sha256':sha256(checkpoint),'foundation_sha256':sha256(foundation),'records':records,
          'all_actor_and_value_outputs_exact':True,'zero_residual':True,'scope':'same actual input traces; initial behavior equivalence only, no newly learned or independent success'})
print('phase initial actor/value verified',records,flush=True)
