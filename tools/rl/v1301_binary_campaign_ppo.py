"""Probe real full-Normal terminal PPO on a differentiable two-expert gate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v1300_binary_campaign_policy import BinaryCampaignPolicy
from tools.rl.v1254_campaign_fast_rollouts import batch_campaigns
from tools.rl.v942_stable_normal_ppo import update
from tools.rl.v990_fast_rollout_audit import audit
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256

SEED = Path('.tmp_v1293_incremental_campaign_gate_20261201/candidate-1/policy.ts')


def one(job):
    source, checkpoint, draws = job
    return audit(Path(source),Path(checkpoint),draws)


def canonical(model, x):
    logits, value = model(x)
    top = logits.topk(2,dim=-1).values
    for i in torch.nonzero(top[:,0]-top[:,1]<1e-4).flatten().tolist():
        logits[i], value[i] = model(x[i])
    return logits, value


def main(args):
    args.out.mkdir(exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(1301)
    torch.backends.cuda.matmul.allow_tf32=False
    for name in ('v1300_binary_campaign_policy.py','v1301_binary_campaign_ppo.py','v942_stable_normal_ppo.py'):
        shutil.copy2(ROOT/'tools/rl'/name,args.out/name)
    actor = BinaryCampaignPolicy(SEED).eval()
    seed = torch.jit.load(str(SEED)).eval()
    with np.load('.tmp_v1276_incremental_campaign_teacher_data_20261130/teacher_actions.npz',allow_pickle=False)as d:
        positive = d['features'][d['changed']].copy()
    rows = [positive]
    for root in (36500,36502,36505,36507):
        path=Path(f'.tmp_v1293_incremental_campaign_gate_20261201/candidate-1/training/campaign-{root}/trajectory.npz')
        with np.load(path,allow_pickle=False)as d:
            indices=np.linspace(0,len(d['features'])-1,1024).astype(int)
            rows.append(d['features'][indices].copy())
    x=torch.from_numpy(np.concatenate(rows))
    jit=torch.jit.script(actor);mismatches=0
    with torch.no_grad():
        for values in x.split(128):
            original,_=canonical(seed,values)
            logits,value=canonical(jit,values)
            mismatches+=int((original.argmax(-1)!=logits.argmax(-1)).sum())
            assert bool((value==.5).all())
    assert mismatches==0,mismatches
    probe=torch.from_numpy(positive[:64])
    hard,_=seed(probe)
    logits,_=actor(probe)
    chosen=actor.inner(probe)[0].argmax(-1)
    loss=-logits.log_softmax(-1).gather(-1,chosen[:,None]).mean()
    actor.zero_grad(set_to_none=True);loss.backward()
    gradients={k:float(p.grad.norm())for k,p in actor.named_parameters()if p.grad is not None}
    assert sum(v for k,v in gradients.items()if k.startswith(('context.','classifier.')))>0
    assert all(p.grad is None for p in actor.inner.parameters())
    actor.zero_grad(set_to_none=True)
    initial=args.out/'initial.ts';torch.jit.script(actor).save(str(initial))
    save_json(args.out/'initial_verification.json',{'seed_checkpoint_sha256':sha256(SEED),'initial_checkpoint_sha256':sha256(initial),
        'actual_input_rows':len(x),'initial_canonical_greedy_action_mismatches':mismatches,
        'hard_gate_logits_require_grad':hard.requires_grad,'binary_logits_require_grad':logits.requires_grad,
        'actor_gradient_norms':gradients,'frozen_expert_gradients_absent':True,
        'scope':'actual current inputs, initial greedy equivalence and policy-gradient path; no claim of improved fullgame ability'})
    roots=list(range(36700,36716));dev=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
    assert max(roots)<38000 and not set(roots)&set(dev) and not set(roots)&set(range(36676,36692))
    save_json(args.out/'plan.json',{'training_roots':roots,'seed_checkpoint':str(SEED),'seed_checkpoint_sha256':sha256(SEED),
        'initial_checkpoint_sha256':sha256(initial),'binary_temperature':2.,'rollout_temperature':1.,
        'reward_objective':'full_clear_probability','gamma':1.,'gae_lambda':1.,'native_full_clear_reward':1.,'otherwise':0.,
        'actor_learning_rate':.00001,'critic_learning_rate':.0003,'action_body_frozen':True,
        'scope':'real on-policy natural full-campaign samples; change only current-state binary expert gate with actual final outcome; no internal-validation/dev/final gradient labels'})
    sampled=[]
    for start in range(0,16,8):
        sampled.extend(batch_campaigns(BINARY,'/root/v400-data/game',args.out/'sample',roots[start:start+8],initial,RECIPE,
            mode='sample',temperature=1.,rng_offset=130100003,env_class=CampaignLogicEnv,inference_threads=2))
        save_json(args.out/'sampling-progress.json',{'summary':summary(sampled)})
    assert all(r['end']!='frame_cap'and r['warm_prefix']is None for r in sampled)
    jobs=[(str(args.out/'sample'/f'campaign-{s}'),str(initial),1000000)for s in roots]
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn'))as pool:
        checks=list(pool.map(one,jobs))
    (args.out/'on-policy-audit').mkdir()
    save_json(args.out/'on-policy-audit/verification.json',{'checkpoint_sha256':sha256(initial),'episodes':checks,
        'decisions':sum(r['decisions']for r in checks),'sampling_draws':sum(r['sampling_draws_exact']for r in checks)})
    before={k:v.detach().clone()for k,v in actor.state_dict().items()}
    actor.cuda();anchor=torch.jit.load(str(initial),map_location='cuda').eval()
    for p in anchor.parameters():p.requires_grad_(False)
    optimizer=torch.optim.AdamW([{'params':list(actor.context.parameters())+list(actor.classifier.parameters()),'lr':.00001},
        {'params':list(actor.value_context.parameters())+list(actor.critic.parameters()),'lr':.0003}],weight_decay=.001)
    metrics=update(actor,optimizer,[args.out/'sample'/f'campaign-{s}'for s in roots],1.,gae_lambda=1.,
                   anchor_policy=anchor,reward_objective='full_clear_probability')
    weights={k:v.detach().cpu().clone()for k,v in actor.state_dict().items()}
    assert all(torch.equal(v,before[k])for k,v in weights.items()if k.startswith(('base.','inner.')))
    changed=[k for k,v in weights.items()if not torch.equal(v,before[k])]
    assert any(k.startswith(('context.','classifier.'))for k in changed)
    saved={'model':weights,'optimizer':optimizer.state_dict(),'steps':metrics['optimizer_steps'],'plan_sha256':sha256(args.out/'plan.json')}
    assert {int(v['step'])for v in saved['optimizer']['state'].values()}=={metrics['optimizer_steps']}
    torch.save(saved,args.out/'optimizer.pt')
    cpu=BinaryCampaignPolicy(SEED).eval();cpu.load_state_dict(weights)
    checkpoint=args.out/'policy.ts';torch.jit.script(cpu).save(str(checkpoint))
    save_json(args.out/'update.json',{'checkpoint_sha256':sha256(checkpoint),'metrics':metrics,'changed_tensors':changed,
        'all_frozen_expert_tensors_equal':True,'sampled_fullgame_summary':summary(sampled),'goal_complete':False})
    del actor,anchor,optimizer;torch.cuda.empty_cache()
    # Match the existing seed gate's13/16 train-side qualification before broader evaluation.
    reference=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text());training_roots=reference['training_roots']
    evaluated=batch_campaigns(BINARY,'/root/v400-data/game',args.out/'training',training_roots[:16],checkpoint,RECIPE,
                              env_class=CampaignLogicEnv,inference_threads=2)
    if summary(evaluated)['normal_clears']<13:
        save_json(args.out/'results.json',{'first16_gate_passed':False,'training_summary':summary(evaluated),'goal_complete':False})
        return
    for start in range(16,128,16):
        evaluated.extend(batch_campaigns(BINARY,'/root/v400-data/game',args.out/'training',training_roots[start:start+16],checkpoint,RECIPE,
                                        env_class=CampaignLogicEnv,inference_threads=2))
        save_json(args.out/'training-progress.json',{'summary':summary(evaluated)})
    development=None
    if summary(evaluated)['normal_clears']>=86:
        records=[]
        for start in range(0,32,16):
            records.extend(batch_campaigns(BINARY,'/root/v400-data/game',args.out/'development',dev[start:start+16],checkpoint,RECIPE,
                                          env_class=CampaignLogicEnv,inference_threads=2))
            save_json(args.out/'development-progress.json',{'summary':summary(records)})
        development={'episodes':records,'summary':summary(records)}
        save_json(args.out/'development-results.json',development)
        with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn'))as pool:
            checks=list(pool.map(one,[(str(args.out/'development'/f'campaign-{s}'),str(checkpoint),0)for s in dev]))
        (args.out/'development-audit').mkdir()
        save_json(args.out/'development-audit/verification.json',{'checkpoint_sha256':sha256(checkpoint),'episodes':checks,
            'decisions':sum(r['decisions']for r in checks),'rng_draws':0})
    save_json(args.out/'results.json',{'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
        'training_summary':summary(evaluated),'development':development,'goal_complete':False,'final_allocated':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
