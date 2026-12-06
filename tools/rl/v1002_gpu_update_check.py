"""Validate an actual CUDA PPO update and its CPU deployment export."""

import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v942_stable_normal_ppo import StablePolicy,export,update
from touhou_rl.training_arena.logic import sha256

out=Path('.tmp_v1002_gpu_update_check_20261130');out.mkdir(exist_ok=False)
shutil.copy2(__file__,out/'runner_source.py');shutil.copy2(Path(__file__).with_name('v942_stable_normal_ppo.py'),out/'update_source.py')
torch.set_num_threads(1);torch.manual_seed(1002);torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
initial=Path('.tmp_v989_diverse_normal_ppo_20261130/initial.ts');foundation=Path('.tmp_v961_phase_ecl_ppo_20261130/policy-4.ts')
before=torch.jit.load(str(initial),map_location='cpu').state_dict()
model=StablePolicy(foundation,True);model.load_state_dict(before);model.cuda()
optimizer=torch.optim.AdamW([{'params':list(model.context.parameters())+list(model.adjustment.parameters()),'lr':.0001},{'params':model.critic.parameters(),'lr':.0006}],weight_decay=.001)
folders=[Path(f'.tmp_v989_diverse_normal_ppo_20261130/sample-1/campaign-{seed}') for seed in range(32000,32008)]
started=time.perf_counter();metrics=update(model,optimizer,folders,.1,.02,.05,gae_lambda=.9999);torch.cuda.synchronize()
after={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
assert all(torch.equal(before[k],v) for k,v in after.items() if k.startswith('base.'))
actor_delta=sum(float((v-before[k]).square().sum()) for k,v in after.items() if k.startswith(('context.','adjustment.')))
assert actor_delta>0
cpu_model=StablePolicy(foundation,True);cpu_model.load_state_dict(after);checkpoint=out/'policy.ts';export(cpu_model,checkpoint)
assert all(torch.equal(after[k],v) for k,v in torch.jit.load(str(checkpoint),map_location='cpu').state_dict().items())
torch.save({'model':after,'optimizer':optimizer.state_dict(),'rng':torch.random.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},out/'optimizer.pt')
result={'initial_sha256':sha256(initial),'metrics':metrics,'seconds':time.perf_counter()-started,'actor_squared_parameter_change':actor_delta,
        'frozen_base_equal':True,'cpu_export_parameters_equal':True,'checkpoint_sha256':sha256(checkpoint),'scope':'real native on-policy PPO update; no independent campaign success claim'}
save_json(out/'verification.json',result);print('CUDA PPO update validated',result,flush=True)
