"""Train resource-preserving4B/5 risk forecasts; measure natural cold full games."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v1165_resource_collision_policy import ResourceCollisionPolicy as CollisionForecastPolicy
from tools.rl.v1149_dual_collision_policy import phase_ids
from tools.rl.v1058_terminal_branch_teacher import REFERENCE,BINARY,RECIPE
from tools.rl.v904_logic_learning import save_json
def export_phase(model,path):
    scripted=torch.jit.script(model.eval())
    with torch.inference_mode():
        for shape in ((576,),(8,576)):
            value=torch.randn(shape)
            assert all(torch.allclose(a,b,atol=1e-5) for a,b in zip(model(value),scripted(value)))
    scripted.save(str(path))
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.dual_horizon import DualHorizonEnv as PhaseLogicEnv
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False);torch.set_num_threads(1);torch.manual_seed(1140)
    torch.backends.cuda.matmul.allow_tf32=False
    for rel in ('tools/rl/v1166_resource_collision_training.py','tools/rl/v1165_resource_collision_policy.py','tools/rl/v1149_dual_collision_policy.py','tools/rl/v985_fast_campaign.py','touhou_rl/training_arena/dual_horizon.py'):
        target=args.out/'sources'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,target)
    probe=CollisionForecastPolicy(REFERENCE,sha256(REFERENCE),[0,71])
    export_phase(probe,args.out/'initial_policy.ts')
    save_json(args.out/'preflight.json',{'script_compilation':True,'shape_only_check':576,'before_any_optimizer_step':True})
    deadline=time.monotonic()+1800
    while not (args.data/'manifest.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('actual collision labels missing')
        time.sleep(10)
    meta=json.loads((args.data/'manifest.json').read_text())
    assert meta['reference_sha256']==sha256(REFERENCE)
    assert sha256(args.data/'baseline.npz')==meta['baseline_sha256'] and sha256(args.data/'macros.npz')==meta['macros_sha256']
    with np.load(args.data/'baseline.npz',allow_pickle=False) as data:bx=torch.from_numpy(data['features'].copy());by=torch.from_numpy(data['unsafe32'].copy())
    with np.load(args.data/'macros.npz',allow_pickle=False) as data:qx=torch.from_numpy(data['features'].copy());qy=torch.from_numpy(data['unsafe32'].copy())
    phases=sorted(set(phase_ids(qx).tolist()))
    model=CollisionForecastPolicy(REFERENCE,sha256(REFERENCE),phases)
    initial=torch.load(args.initial,map_location='cpu',weights_only=False)
    assert initial['steps']==12000
    model.head.load_state_dict({k[5:]:v for k,v in initial['model'].items() if k.startswith('head.')})
    frozen={k:v.clone() for k,v in model.base.state_dict().items()}
    assert all(torch.equal(v,initial['model']['base.'+k]) for k,v in frozen.items())
    save_json(args.out/'plan.json',{'data_manifest_sha256':sha256(args.data/'manifest.json'),'reference_sha256':sha256(REFERENCE),
              'baseline_rows':len(bx),'baseline_positive':int(by.sum()),'macro_rows':len(qx),'macro_observed_actions':int((qy>=0).sum()),
              'allowed_phases':phases,'optimizer_steps':args.steps,'head_context_features':536,'observation_features':576,'reference_observation_features':522,
              'head_raw_time_indices_omitted':[6,7,18,19],'initial_head_sha256':sha256(args.initial),'allowed_stages':[4,5],'allowed_player_states':[0],'scope':'learn actual4B/5 native32 outcomes; cold full natural games only, unchanged reference before and after, no cached6B state; no future queries during inference'})
    model.cuda();bx,by,qx,qy=[v.cuda() for v in (bx,by,qx,qy)]
    positive=torch.nonzero(by>.5).flatten();negative=torch.nonzero(by<.5).flatten()
    optimizer=torch.optim.AdamW(model.head.parameters(),lr=.00015,weight_decay=.001);metrics=[]
    for step in range(args.steps):
        b=torch.cat((positive[torch.randint(len(positive),(256,),device='cuda')],negative[torch.randint(len(negative),(256,),device='cuda')]))
        q=torch.randint(len(qx),(128,),device='cuda')
        _,adaptive=model.risk_predictions(bx[b]);macro,_=model.risk_predictions(qx[q])
        baseline_loss=F.binary_cross_entropy_with_logits(adaptive,by[b])
        observed=qy[q]>=0
        macro_loss=F.binary_cross_entropy_with_logits(macro[observed],qy[q][observed])
        loss=baseline_loss+macro_loss
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.head.parameters(),1.);optimizer.step()
        if (step+1)%100==0:metrics.append({'step':step+1,'baseline_bce':float(baseline_loss.detach()),'macro_bce':float(macro_loss.detach())})
        if (step+1)%1000==0:print('native collision forecast optimizer',step+1,metrics[-1],flush=True)
    weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    assert all(torch.equal(v,weights['base.'+k]) for k,v in frozen.items())
    torch.save({'model':weights,'optimizer':optimizer.state_dict(),'steps':args.steps,'plan_sha256':sha256(args.out/'plan.json')},args.out/'optimizer.pt')
    cpu=CollisionForecastPolicy(REFERENCE,sha256(REFERENCE),phases);cpu.load_state_dict(weights)
    export_phase(cpu,args.out/'raw_policy.ts')
    with torch.inference_mode():
        ml,bl=cpu.risk_predictions(qx.cpu())
        valid=qy.cpu()>=0;macro_fit=float(((ml[valid]>0)==(qy.cpu()[valid]>.5)).float().mean())
        baseline_logits=torch.cat([cpu.risk_predictions(x)[1] for x in bx.cpu().split(512)])
        sensitivity=float((baseline_logits[by.cpu()>.5]>0).float().mean());specificity=float((baseline_logits[by.cpu()<.5]<0).float().mean())
    save_json(args.out/'update.json',{'optimizer_steps':args.steps,'macro_fit':macro_fit,'baseline_sensitivity':sensitivity,
              'baseline_specificity_on_sampled_negatives':specificity,'metrics':metrics,'frozen_base_equal':True,
              'checkpoint_sha256':sha256(args.out/'raw_policy.ts'),'scope':'forecast training diagnostics, not complete Normal performance'})
    manifest=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text());assert manifest['usable']
    seeds=manifest['training_roots'];prefixes={r['seed']:(Path(r['folder']),REFERENCE) for r in manifest['prefixes']}
    records=[]
    for i,(trigger,safe) in enumerate(((.8,.3),(.95,.3))):
        folder=args.out/f'candidate-{i}';folder.mkdir()
        actor=CollisionForecastPolicy(REFERENCE,sha256(REFERENCE),phases,trigger,safe);actor.load_state_dict(weights)
        checkpoint=folder/'policy.ts';export_phase(actor,checkpoint);rows=[]
        for start in range(0,16,8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',folder/'training',seeds[start:start+8],checkpoint,RECIPE,
                         env_class=PhaseLogicEnv))
            save_json(folder/'progress.json',{'summary':summary(rows)})
        record={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'trigger':trigger,'safe':safe,
                'episodes':rows,'summary':summary(rows),'purpose':'first16 exposed training roots for scope selection'}
        records.append(record);save_json(folder/'first16.json',record)
    selected=max(records,key=lambda r:(r['summary']['normal_clears'],-r['summary']['deaths']))
    save_json(args.out/'selection.json',{'selected':selected['checkpoint'],'candidates':records,'uses_training_only':True})
    folder=Path(selected['checkpoint']).parent;rows=list(selected['episodes'])
    for start in range(16,128,8):
        rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',folder/'training',seeds[start:start+8],selected['checkpoint'],RECIPE,
                     env_class=PhaseLogicEnv))
        save_json(folder/'progress.json',{'summary':summary(rows)})
    training={'episodes':rows,'summary':summary(rows)};save_json(folder/'results.json',training)
    development=None
    if training['summary']['normal_clears']>=manifest['reference_training_summary']['normal_clears']:
        roots=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'];rows=[]
        for start in range(0,16,8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',args.out/'development',roots[start:start+8],selected['checkpoint'],RECIPE,env_class=PhaseLogicEnv))
            save_json(args.out/'development-progress.json',{'summary':summary(rows)})
        development={'episodes':rows,'summary':summary(rows)}
    save_json(args.out/'results.json',{'selected':selected['checkpoint'],'selected_sha256':selected['checkpoint_sha256'],
              'training_summary':training['summary'],'development':development,'goal_complete':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('.tmp_v1160_resource_collision_data_20261130'))
    parser.add_argument('--out',type=Path,default=Path('.tmp_v1166_resource_collision_training_20261130'))
    parser.add_argument('--steps',type=int,default=6000)
    parser.add_argument('--initial',type=Path,default=Path('.tmp_v1150_dual_collision_training_20261130/optimizer.pt'))
    main(parser.parse_args())
