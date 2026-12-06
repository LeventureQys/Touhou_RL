"""Continue an audited phase-policy optimizer on fresh natural campaigns."""

import argparse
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
from tools.rl.v913_normal_training import rank
from tools.rl.v942_stable_normal_ppo import update
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v1005_phase_policy import PhasePolicy,export_phase
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv


def collect(args,checkpoint,seeds,label,mode,recipe,number):
    rows=[]
    for start in range(0,len(seeds),args.batch):
        rows.extend(batch_campaigns(args.binary,args.game,args.out/label,seeds[start:start+args.batch],checkpoint,recipe,mode,.1,180000,number*1000003,env_class=PhaseLogicEnv))
        save_json(args.out/f'{label}-progress.json',{'summary':summary(rows),'episodes':rows})
    return rows


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    for relative in ('tools/rl/v1012_phase_continuation.py','tools/rl/v1005_phase_policy.py','tools/rl/v942_stable_normal_ppo.py',
                     'tools/rl/v985_fast_campaign.py','touhou_rl/training_arena/phase_logic.py','touhou_rl/training_arena/fast_logic.py','touhou_rl/training_arena/logic.py'):
        target=args.out/'sources'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    parent_plan=json.loads((args.parent.parent/'plan.json').read_text());parent=json.loads((args.parent/'results.json').read_text())
    assert parent_plan['binary_sha256']==sha256(args.binary) and parent['base_equal'] and parent['actor_changed']
    checkpoint_source=args.parent/'policy.ts';assert parent['checkpoint_sha256']==sha256(checkpoint_source)
    snapshot=torch.load(args.parent/'optimizer.pt',map_location='cpu',weights_only=True)
    assert snapshot['plan_sha256']==sha256(args.parent.parent/'plan.json')
    scripted=torch.jit.load(str(checkpoint_source),map_location='cpu');use_phase=bool(scripted.use_phase_features)
    assert all(torch.equal(scripted.state_dict()[key],value) for key,value in snapshot['model'].items())
    foundation=Path('.tmp_v989_diverse_normal_ppo_20261130/initial.ts');assert sha256(foundation)==parent_plan['foundation_sha256']
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=PhasePolicy(foundation,use_phase);model.load_state_dict(snapshot['model']);model.cuda()
    optimizer=torch.optim.AdamW([{'params':list(model.context.parameters())+list(model.adjustment.parameters()),'lr':.0001},
                                {'params':model.critic.parameters(),'lr':.0006}],weight_decay=.001)
    optimizer.load_state_dict(snapshot['optimizer']);torch.random.set_rng_state(snapshot['rng']);torch.cuda.set_rng_state(snapshot['cuda_rng'])
    initial_base={key:value.clone() for key,value in snapshot['model'].items() if key.startswith('base.')}
    protocol=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text());development=protocol['development_roots']
    assert len(parent['episodes'])==32 and {r['seed'] for r in parent['episodes']}==set(development)
    roots=list(range(args.seed_start,args.seed_start+args.rounds*args.episodes))
    assert not set(roots).intersection(development) and max(roots)<38000
    assert min(roots)>=34000 and not set(roots).intersection(range(35000,35124))
    plan={'parent':str(args.parent),'parent_checkpoint_sha256':sha256(checkpoint_source),'parent_optimizer_sha256':sha256(args.parent/'optimizer.pt'),
          'binary_sha256':sha256(args.binary),'foundation_sha256':sha256(foundation),'use_phase_features':use_phase,
          'training_roots':roots,'development':development,'rounds':args.rounds,'episodes':args.episodes,'batch':args.batch,
          'initial_development':parent['development'],'gae_lambda':args.gae_lambda,'temperature':.1,'optimizer_momentum_resumed':True,
          'semantics':'same522 architecture and frozen native backend; natural starts, no continues or prefixes; GPU optimizer, CPU inference',
          'final_acceptance':'requires separately frozen new64-root native evaluation; development is not final proof'}
    save_json(args.out/'plan.json',plan)
    checkpoint=args.out/'initial.ts';shutil.copy2(checkpoint_source,checkpoint);best=checkpoint;best_rows=parent['episodes']
    recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.);rounds=[]
    for number in range(1,args.rounds+1):
        seeds=roots[(number-1)*args.episodes:number*args.episodes]
        rows=collect(args,checkpoint,seeds,f'sample-{number}','sample',recipe,number+1)
        folders=[args.out/f'sample-{number}'/f'campaign-{seed}' for seed in seeds]
        before_steps=max(int(state['step']) for state in optimizer.state.values())
        before=time.perf_counter();metrics=update(model,optimizer,folders,.1,.02,.05,gae_lambda=args.gae_lambda);torch.cuda.synchronize()
        metrics['seconds_including_load']=time.perf_counter()-before
        after_steps=max(int(state['step']) for state in optimizer.state.values())
        assert after_steps==before_steps+metrics['optimizer_steps']
        state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        assert all(torch.equal(value,state[key]) for key,value in initial_base.items())
        cpu_model=PhasePolicy(foundation,use_phase);cpu_model.load_state_dict(state)
        checkpoint=args.out/f'policy-{number}.ts';export_phase(cpu_model,checkpoint);del cpu_model
        torch.save({'model':state,'optimizer':optimizer.state_dict(),'rng':torch.random.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
                    'round':number,'plan_sha256':sha256(args.out/'plan.json')},args.out/f'optimizer-{number}.pt')
        torch.cuda.empty_cache()
        record={'round':number,'training':summary(rows),'update':metrics,'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
                'base_equal':True,'optimizer_step_before':before_steps,'optimizer_step_after':after_steps}
        if number%args.dev_interval==0 or number==args.rounds:
            dev=collect(args,checkpoint,development,f'dev-{number}','student',recipe,number+1);record['development']=summary(dev)
            if rank(dev)>rank(best_rows):best,best_rows=checkpoint,dev
        rounds.append(record);save_json(args.out/f'round-{number}.json',record)
        save_json(args.out/'progress.json',{'status':'active','rounds':rounds,'selected':str(best),'selected_sha256':sha256(best),
                  'selected_development':summary(best_rows),'goal_complete':False})
        print('phase continuation round',record,'retained',best,flush=True)
    save_json(args.out/'results.json',{'plan':plan,'rounds':rounds,'selected':str(best),'development':best_rows,'goal_complete':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','game','parent','out'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--rounds',type=int,default=16);parser.add_argument('--episodes',type=int,default=32)
    parser.add_argument('--seed-start',type=int,default=34000);parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--dev-interval',type=int,default=2);parser.add_argument('--gae-lambda',type=float,default=.9999)
    main(parser.parse_args())
