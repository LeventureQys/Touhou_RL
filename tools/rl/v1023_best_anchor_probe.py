"""Use the same real PPO batch to test anchoring to the stronger retained policy."""

import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v912_normal_campaign import summary
from tools.rl.v942_stable_normal_ppo import update
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v1005_phase_policy import PhasePolicy,export_phase
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv

out=Path('.tmp_v1023_best_anchor_probe_20261130');out.mkdir(exist_ok=False)
for name in ('v1023_best_anchor_probe.py','v942_stable_normal_ppo.py','v1005_phase_policy.py','v985_fast_campaign.py'):shutil.copy2(Path(__file__).with_name(name),out/name)
source=Path('.tmp_v1012_masked_continuation_20261130');parent=Path('.tmp_v1008_phase_feature_training_20261130/masked')
foundation=Path('.tmp_v989_diverse_normal_ppo_20261130/initial.ts');binary=Path('/root/v1004_native_phase_20261130/build/th08-sim')
torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
snapshot=torch.load(parent/'optimizer.pt',map_location='cpu',weights_only=True)
model=PhasePolicy(foundation,False);model.load_state_dict(snapshot['model']);model.cuda()
optimizer=torch.optim.AdamW([{'params':list(model.context.parameters())+list(model.adjustment.parameters()),'lr':.0001},
                            {'params':model.critic.parameters(),'lr':.0006}],weight_decay=.001)
optimizer.load_state_dict(snapshot['optimizer'])
anchor=torch.jit.load(str(parent/'policy.ts'),map_location='cuda').eval()
for parameter in anchor.parameters():parameter.requires_grad_(False)
torch.random.set_rng_state(snapshot['rng']);torch.cuda.set_rng_state(snapshot['cuda_rng'])
folders=[source/'sample-1'/f'campaign-{seed}' for seed in range(34000,34016)]
records=[]
for folder in folders:
 row=json.loads((folder/'episode.json').read_text());assert row['checkpoint_sha256']==sha256(parent/'policy.ts')
 assert row['mode']=='sample' and row['warm_prefix'] is None and row['sampling_temperature']==.1
 records.append({'seed':row['seed'],'folder':str(folder),'trajectory_sha256':row['trajectory_sha256']})
plan={'parent':str(parent),'parent_checkpoint_sha256':sha256(parent/'policy.ts'),'parent_optimizer_sha256':sha256(parent/'optimizer.pt'),
      'foundation_sha256':sha256(foundation),'binary_sha256':sha256(binary),'data':records,'gae_lambda':.9999,'temperature':.1,
      'comparison':str(source/'round-1.json'),'changed':'same lambda0.9999 and actual on-policy batch; KL reference switched from old20/32 prior to retained26/32 policy; resumed weights, momentum and permutation seed unchanged',
      'scope':'new training candidate; original actor and source data preserved; fixed32 development, not final acceptance'}
save_json(out/'plan.json',plan);before=time.perf_counter()
metrics=update(model,optimizer,folders,.1,.02,.05,gae_lambda=.9999,anchor_policy=anchor);torch.cuda.synchronize()
state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
assert all(torch.equal(value,state[key]) for key,value in snapshot['model'].items() if key.startswith('base.'))
target=out/'candidate';target.mkdir();cpu=PhasePolicy(foundation,False);cpu.load_state_dict(state);checkpoint=target/'policy.ts';export_phase(cpu,checkpoint)
torch.save({'model':state,'optimizer':optimizer.state_dict(),'rng':torch.random.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),'plan_sha256':sha256(out/'plan.json')},target/'optimizer.pt')
record={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'use_phase_features':False,'base_equal':True,'actor_changed':any(not torch.equal(value,snapshot['model'][key]) for key,value in state.items() if key.startswith('adjustment.')),
        'update':metrics,'update_seconds':time.perf_counter()-before}
assert record['actor_changed'];save_json(target/'update.json',record)
print('best-anchor candidate trained',record,flush=True)
del model,optimizer,cpu,anchor;torch.cuda.empty_cache()
development=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.);rows=[]
for start in range(0,len(development),8):
 rows.extend(batch_campaigns(binary,'/root/v400-data/game',target/'development',development[start:start+8],checkpoint,recipe,env_class=PhaseLogicEnv))
 save_json(target/'progress.json',{'summary':summary(rows)})
record.update(development=summary(rows),episodes=rows);save_json(target/'results.json',record)
save_json(out/'results.json',{'plan':plan,'candidate':record,'goal_complete':False})
print('best-anchor development',record['development'],flush=True)
