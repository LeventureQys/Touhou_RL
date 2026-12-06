"""Train the unchanged initial binary actor after exact cohort and CUDA audits."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v1300_binary_campaign_policy import BinaryCampaignPolicy
from tools.rl.v942_stable_normal_ppo import update
from tools.rl.v1254_campaign_fast_rollouts import batch_campaigns
from tools.rl.v990_fast_rollout_audit import audit
from tools.rl.v1058_terminal_branch_teacher import BINARY,RECIPE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256

SOURCE=Path('.tmp_v1301_binary_campaign_ppo_20261201')
GROUP=Path('.tmp_v1312_grouped_binary_rollout_audit_20261201')
SEED=Path('.tmp_v1293_incremental_campaign_gate_20261201/candidate-1/policy.ts')


def one(job):
    path,checkpoint=job
    return audit(Path(path),Path(checkpoint),0)


def main(args):
    args.out.mkdir(exist_ok=False);torch.set_num_threads(1);torch.manual_seed(1313);torch.backends.cuda.matmul.allow_tf32=False
    for name in ('v1313_verified_binary_ppo_resume.py','v1300_binary_campaign_policy.py','v942_stable_normal_ppo.py'):
        shutil.copy2(ROOT/'tools/rl'/name,args.out/name)
    deadline=time.monotonic()+21600
    while not (GROUP/'verification.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('complete exact source cohort audit required')
        time.sleep(10)
    checked=json.loads((GROUP/'verification.json').read_text());checkpoint=SOURCE/'initial.ts'
    assert checked['checkpoint_sha256']==sha256(checkpoint)and checked['maximum_log_probability_error']<1e-4
    assert len(checked['episodes'])==16 and {r['seed']for r in checked['episodes']}==set(range(36700,36716))
    assert checked['sampling_draws']==sum(r['stochastic_probabilities_checked']for r in checked['episodes'])
    for record in checked['episodes']:
        assert sha256(Path(record['source'])/'episode.json')==record['record_sha256']
    initial=torch.jit.load(str(checkpoint)).eval();actor=BinaryCampaignPolicy(SEED).eval();actor.load_state_dict(initial.state_dict())
    assert all(torch.equal(v,initial.state_dict()[k])for k,v in actor.state_dict().items())
    shutil.copy2(checkpoint,args.out/'initial.ts');assert sha256(args.out/'initial.ts')==checked['checkpoint_sha256']
    save_json(args.out/'plan.json',{'training_roots':list(range(36700,36716)),'initial_checkpoint_sha256':sha256(checkpoint),
        'seed_checkpoint':str(SEED),'seed_checkpoint_sha256':sha256(SEED),'original_source':str(SOURCE),
        'exact_source_group_audit_sha256':sha256(GROUP/'verification.json'),'reward_objective':'full_clear_probability',
        'gamma':1.,'gae_lambda':1.,'native_clear_reward':1.,'otherwise':0.,'rollout_temperature':1.,
        'optimizer_restart':True,'prior_optimizer_steps':0,'actor_lr':.00001,'critic_lr':.0003,
        'scope':'unchangedfloat32actor and all16 original native trajectories, no metadata rewrite or new episode count; exact source cohort/RNG audit plus actual CUDA probability check before PPO; original batch512 failure retained'})
    before={k:v.detach().cpu().clone()for k,v in actor.state_dict().items()};actor.cuda()
    actual=sampled=0;maximum=0.;folders=[];rows=[]
    with torch.no_grad():
        for seed in range(36700,36716):
            folder=SOURCE/'sample'/f'campaign-{seed}';folders.append(folder);row=json.loads((folder/'episode.json').read_text());rows.append(row)
            assert sha256(folder/'trajectory.npz')==row['trajectory_sha256']
            with np.load(folder/'trajectory.npz',allow_pickle=False)as d:
                x=d['features'].copy();actions=d['action'].copy();mask=d['stochastic'].copy().astype(bool);old=d['log_prob'].copy()
            for start in range(0,len(x),512):
                end=start+512;values=torch.from_numpy(x[start:end]).cuda();logits,_=actor(values)
                active=torch.from_numpy(mask[start:end]).cuda();selected=torch.from_numpy(actions[start:end]).long().cuda()
                logp=logits.log_softmax(-1).gather(-1,selected[:,None]).squeeze(-1)
                if bool(active.any()):
                    error=(logp[active]-torch.from_numpy(old[start:end]).cuda()[active]).abs();maximum=max(maximum,float(error.max()));sampled+=int(active.sum())
                actual+=len(values)
    assert maximum<1e-4,maximum
    save_json(args.out/'onpolicy_gpu_verification.json',{'checkpoint_sha256':sha256(checkpoint),'actual_native_decisions':actual,
        'actual_stochastic_probabilities_checked':sampled,'maximum_cuda_log_probability_error':maximum,
        'all_checked_before_update':True,'source_cohort_audit_sha256':sha256(GROUP/'verification.json'),
        'scope':'actual PythonCUDA training actor matches unchanged recordedCPU2 behavior within original1e-4; no probability or native data rewritten'})
    anchor=torch.jit.load(str(checkpoint),map_location='cuda').eval()
    for p in anchor.parameters():p.requires_grad_(False)
    optimizer=torch.optim.AdamW([{'params':list(actor.context.parameters())+list(actor.classifier.parameters()),'lr':.00001},
        {'params':list(actor.value_context.parameters())+list(actor.critic.parameters()),'lr':.0003}],weight_decay=.001)
    metrics=update(actor,optimizer,folders,1.,gae_lambda=1.,anchor_policy=anchor,reward_objective='full_clear_probability')
    weights={k:v.detach().cpu().clone()for k,v in actor.state_dict().items()}
    assert all(torch.equal(v,before[k])for k,v in weights.items()if k.startswith(('base.','inner.')))
    changed=[k for k,v in weights.items()if not torch.equal(v,before[k])];assert any(k.startswith(('context.','classifier.'))for k in changed)
    assert {int(v['step'])for v in optimizer.state_dict()['state'].values()}=={metrics['optimizer_steps']}
    torch.save({'model':weights,'optimizer':optimizer.state_dict(),'steps':metrics['optimizer_steps'],'plan_sha256':sha256(args.out/'plan.json')},args.out/'optimizer.pt')
    cpu=BinaryCampaignPolicy(SEED).eval();cpu.load_state_dict(weights);trained=args.out/'policy.ts';torch.jit.script(cpu).save(str(trained))
    save_json(args.out/'update.json',{'checkpoint_sha256':sha256(trained),'metrics':metrics,'changed_tensors':changed,
        'all_frozen_expert_tensors_equal':True,'sampled_fullgame_summary':summary(rows),'goal_complete':False})
    print('real terminal binary PPO completed',metrics,flush=True)
    del actor,anchor,optimizer;torch.cuda.empty_cache()
    roots=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text())['training_roots'];records=[]
    for start in range(0,128,8):
        records.extend(batch_campaigns(BINARY,'/root/v400-data/game',args.out/'training',roots[start:start+8],trained,RECIPE,
            env_class=CampaignLogicEnv,inference_threads=2))
        save_json(args.out/'training-progress.json',{'summary':summary(records)})
        if start==8 and summary(records)['normal_clears']<13:
            save_json(args.out/'results.json',{'first16_gate_passed':False,'training_summary':summary(records),'goal_complete':False});return
    save_json(args.out/'training-results.json',{'episodes':records,'summary':summary(records)});development=None
    if summary(records)['normal_clears']>=86:
        seeds=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'];dev=[]
        for start in range(0,32,8):
            dev.extend(batch_campaigns(BINARY,'/root/v400-data/game',args.out/'development',seeds[start:start+8],trained,RECIPE,
                env_class=CampaignLogicEnv,inference_threads=2));save_json(args.out/'development-progress.json',{'summary':summary(dev)})
        development={'episodes':dev,'summary':summary(dev)};save_json(args.out/'development-results.json',development)
        with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn'))as pool:
            audits=list(pool.map(one,[(str(args.out/'development'/f'campaign-{s}'),str(trained))for s in seeds]))
        (args.out/'development-audit').mkdir();save_json(args.out/'development-audit/verification.json',{'checkpoint_sha256':sha256(trained),
            'episodes':audits,'decisions':sum(r['decisions']for r in audits),'rng_draws':0})
    save_json(args.out/'results.json',{'checkpoint':str(trained),'checkpoint_sha256':sha256(trained),
        'training_summary':summary(records),'development':development,'final_allocated':False,'goal_complete':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
