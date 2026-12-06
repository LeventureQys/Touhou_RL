"""Matched GPU PPO experiment with current-phase inputs enabled or masked."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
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


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    for name in ('v1008_phase_feature_training.py','v1005_phase_policy.py','v942_stable_normal_ppo.py','v985_fast_campaign.py'):
        shutil.copy2(Path(__file__).with_name(name),args.out/name)
    for name in ('phase_logic.py','fast_logic.py','logic.py'):
        shutil.copy2(ROOT/'touhou_rl/training_arena'/name,args.out/name)
    started=time.monotonic()
    while not Path('.tmp_v1006_phase_training_data_20261130/verification.json').exists():
        if time.monotonic()-started>1800:raise TimeoutError('phase data verification not complete')
        print('phase PPO waiting for verified native training traces',flush=True);time.sleep(30)
    proofs=[Path('.tmp_v1004_phase_features_verified_20261130/verification.json'),Path('.tmp_v1006_phase_training_data_20261130/verification.json')]
    for path in proofs:
        verification=json.loads(path.read_text())
        assert verification['binary_sha256']==sha256(args.binary) and verification['all_native394_exact'] and verification['all_hashes_equal']
    source_folders=[Path(f'.tmp_v1004_phase_features_verified_20261130/case-{i}') for i in range(2)]
    source_folders.extend(Path(f'.tmp_v1006_phase_training_data_20261130/case-{i}') for i in range(6))
    torch.set_num_threads(1);torch.manual_seed(1008);torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    initial=Path('.tmp_v1005_phase_policy_check_20261130/initial.ts')
    foundation=Path('.tmp_v989_diverse_normal_ppo_20261130/initial.ts')
    initial_state=torch.jit.load(str(initial),map_location='cpu').state_dict()
    original=torch.jit.load(str(foundation),map_location='cpu')
    protocol=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text());development=protocol['development_roots']
    plan={'binary_sha256':sha256(args.binary),'foundation_sha256':sha256(foundation),'initial_tensor_source_sha256':sha256(initial),
          'proofs':{str(p):sha256(p) for p in proofs},'training_seeds':list(range(32000,32008)),'development':development,
          'paired':'same parameter tensors, architecture including shooting residual, optimizer settings, gamma/lambda, rewards and permutation seed; only phase features masked/enabled',
          'gae_lambda':.9999,'temperature':.1,'scope':'PPO on exact actor-equivalent augmented native data; complete development after one update; not final acceptance'}
    save_json(args.out/'plan.json',plan)
    records=[]
    for label,use_phase in (('masked',False),('phase',True)):
        folder=args.out/label;folder.mkdir();model=PhasePolicy(foundation,use_phase);model.load_state_dict(initial_state)
        start_checkpoint=folder/'initial.ts';export_phase(model,start_checkpoint)
        dataset=folder/'dataset';dataset.mkdir();folders=[];equivalence=[]
        for source in source_folders:
            row=json.loads((source/'episode.json').read_text());assert row['seed'] in plan['training_seeds'] and row['mode']=='sample'
            assert row['checkpoint_sha256']==sha256(foundation) and sha256(source/'trajectory.npz')==row['trajectory_sha256']
            with np.load(source/'trajectory.npz',allow_pickle=False) as data:features=torch.from_numpy(data['features'].copy()).float()
            maximum_logit=maximum_value=0.
            with torch.inference_mode():
                for chunk in features.split(512):
                    logits,value=model(chunk);old_logits,old_value=original(chunk[:,:394].contiguous())
                    maximum_logit=max(maximum_logit,float((logits-old_logits).abs().max()));maximum_value=max(maximum_value,float((value-old_value).abs().max()))
            assert maximum_logit==maximum_value==0,(label,row['seed'],maximum_logit,maximum_value)
            target=dataset/f"campaign-{row['seed']}";target.mkdir();shutil.copy2(source/'trajectory.npz',target/'trajectory.npz')
            original_behavior={'checkpoint_sha256':row['checkpoint_sha256'],'input_features':394,'source':str(source),
                               'source_record_sha256':sha256(source/'episode.json'),'trajectory_sha256':row['trajectory_sha256']}
            row.update(checkpoint_sha256=sha256(start_checkpoint),original_behavior=original_behavior,
                       actor_and_value_equivalent=True,use_phase_features=use_phase)
            save_json(target/'episode.json',row);folders.append(target)
            equivalence.append({'seed':row['seed'],'decisions':len(features),'max_logit_error':maximum_logit,'max_value_error':maximum_value})
        save_json(folder/'on_policy_equivalence.json',{'checkpoint_sha256':sha256(start_checkpoint),'records':equivalence,'all_exact':True})
        model.cuda()
        optimizer=torch.optim.AdamW([{'params':list(model.context.parameters())+list(model.adjustment.parameters()),'lr':.0001},
                                    {'params':model.critic.parameters(),'lr':.0006}],weight_decay=.001)
        torch.manual_seed(1008);before=time.perf_counter()
        metrics=update(model,optimizer,folders,.1,.02,.05,gae_lambda=.9999);torch.cuda.synchronize()
        state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        assert all(torch.equal(initial_state[k],v) for k,v in state.items() if k.startswith('base.'))
        assert any(not torch.equal(initial_state[k],v) for k,v in state.items() if k.startswith('adjustment.'))
        cpu_model=PhasePolicy(foundation,use_phase);cpu_model.load_state_dict(state);checkpoint=folder/'policy.ts';export_phase(cpu_model,checkpoint)
        torch.save({'model':state,'optimizer':optimizer.state_dict(),'rng':torch.random.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
                    'plan_sha256':sha256(args.out/'plan.json')},folder/'optimizer.pt')
        record={'label':label,'use_phase_features':use_phase,'update':metrics,'update_seconds':time.perf_counter()-before,
                'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'base_equal':True,'actor_changed':True,'on_policy_equivalence_sha256':sha256(folder/'on_policy_equivalence.json')}
        save_json(folder/'update.json',record);records.append(record)
        print('phase PPO updated',label,metrics,flush=True)
        del model,optimizer,cpu_model;torch.cuda.empty_cache()
    recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)
    for record in records:
        folder=args.out/record['label'];rows=[]
        for start in range(0,len(development),args.batch):
            rows.extend(batch_campaigns(args.binary,args.game,folder/'development',development[start:start+args.batch],record['checkpoint'],recipe,env_class=PhaseLogicEnv))
            save_json(folder/'progress.json',{'summary':summary(rows)})
        record['development']=summary(rows);record['episodes']=rows;save_json(folder/'results.json',record)
        print('phase PPO development',record['label'],record['development'],flush=True)
    save_json(args.out/'results.json',{'plan':plan,'arms':records,'goal_complete':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','game','out'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--batch',type=int,default=8);main(parser.parse_args())
