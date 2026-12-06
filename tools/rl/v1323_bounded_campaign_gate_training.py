"""Train a gate from cached frozen expert scores, then measure real native campaigns."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v1263_expert_aware_policy import ExpertAwareCampaignPolicy,ExpertAwareTerminalPolicy
from tools.rl.v1261_campaign_update_audit import main as audit_update
from tools.rl.v1254_campaign_fast_rollouts import batch_campaigns as native_batch_campaigns
from tools.rl.v990_fast_rollout_audit import audit
from tools.rl.v1058_terminal_branch_teacher import BINARY,RECIPE,REFERENCE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256

def batch_campaigns(binary,game,out,seeds,checkpoint,recipe,**kwargs):
    rows=[]
    for start in range(0,len(seeds),8):
        rows.extend(native_batch_campaigns(binary,game,out,seeds[start:start+8],checkpoint,recipe,**kwargs))
    return rows

def audit_episode(job):
    source,checkpoint=job
    return audit(Path(source),Path(checkpoint),0)

def proposal(actor,x,p,kind):
    return actor.proposed_logits(x,p)if kind=='terminal'else actor.inner.action_logits(x,p)

def main(args):
    args.out.mkdir(exist_ok=False);torch.set_num_threads(1);torch.manual_seed(1260);torch.backends.cuda.matmul.allow_tf32=False
    for source in (Path(__file__),ROOT/'tools/rl/v1263_expert_aware_policy.py',ROOT/'tools/rl/v1258_wide_campaign_policy.py'):
        shutil.copy2(source,args.out/source.name)
    deadline=time.monotonic()+2700
    while not (args.data/'manifest.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('actual fully replayed gate data required')
        time.sleep(5)
    meta=json.loads((args.data/'manifest.json').read_text());assert sha256(args.data/'gate.npz')==meta['gate_sha256']
    body_update=json.loads(args.body.with_name('update.json').read_text())
    assert body_update['teacher_action_correct']==body_update['teacher_action_rows']
    cls=ExpertAwareTerminalPolicy if args.kind=='terminal'else ExpertAwareCampaignPolicy
    actor=cls(args.body,sha256(args.body)).eval();torch.jit.script(actor).save(str(args.out/'initial.ts'))
    with np.load(args.data/'gate.npz',allow_pickle=False)as d:cpu_x=d['features'].copy();cpu_y=d['intervene'].copy()
    assert cpu_x.shape==(meta['rows'],576) and int(cpu_y.sum())==meta['positive']
    frozen={k:v.clone()for k,v in actor.inner.state_dict().items()}
    if args.kind=='terminal':
        indices=np.r_[np.flatnonzero(cpu_y>.5),np.linspace(0,len(cpu_x)-1,1024).astype(int)]
        maximum=0.
        with torch.no_grad():
            for x in torch.from_numpy(cpu_x[indices]).split(64):
                p=actor.base(x[:,:522])[0];actual=actor.proposed_logits(x,p);expected=actor.inner(x[:,:522])[0]
                assert torch.allclose(actual,expected,atol=1e-5) and torch.equal(actual.argmax(-1),expected.argmax(-1))
                maximum=max(maximum,float((actual-expected).abs().max()))
        save_json(args.out/'proposal_equivalence.json',{'actual_inputs':len(indices),'action_mismatches':0,'maximum_logit_difference':maximum,
            'body_sha256':sha256(args.body),'scope':'same frozen centered522 expert, shared prior computation only; actual observations, no game advance'})
    cpu_reference=torch.jit.load(str(REFERENCE)).eval();actor.cuda();x=torch.from_numpy(cpu_x).cuda();y=torch.from_numpy(cpu_y).cuda()
    pparts=[];proposed_parts=[];canonical=0;offset=0
    with torch.no_grad():
        for values in x.split(1024):
            p=actor.base(values[:,:522])[0];top=p.topk(2,dim=-1).values;near=torch.nonzero(top[:,0]-top[:,1]<1e-4).flatten().tolist()
            for i in near:p[i]=cpu_reference(values[i,:522].cpu())[0].cuda()
            canonical+=len(near);pparts.append(p);proposed_parts.append(proposal(actor,values,p,args.kind));offset+=len(values)
    p=torch.cat(pparts);proposed=torch.cat(proposed_parts);del pparts,proposed_parts,cpu_reference
    top=proposed.topk(2,dim=-1).values
    disagreement=(p.argmax(-1)!=proposed.argmax(-1))|(top[:,0]-top[:,1]<1e-3)
    assert bool(disagreement[y>.5].all())
    pos=torch.nonzero(y>.5).flatten();neg=torch.nonzero((y<.5)&disagreement).flatten();assert len(neg)>0
    np.savez_compressed(args.out/'arbitration.npz',reference_action=p.argmax(-1).cpu().numpy(),proposed_action=proposed.argmax(-1).cpu().numpy(),effective_disagreement=disagreement.cpu().numpy())
    save_json(args.out/'plan.json',{'kind':args.kind,'body_sha256':sha256(args.body),'reference_sha256':sha256(REFERENCE),
        'data_manifest_sha256':sha256(args.data/'manifest.json'),'optimizer_steps':20000,'optimizer_restart':True,
        'positive_rows':len(pos),'effective_negative_rows':len(neg),'cached_phi_cpu_near_tie_rows':canonical,
        'initial_lr':.0001,'refinement_lr':.00001,'refinement_after_steps':12000,'classifier_features':828,
        'body_weights_frozen':True,'native_maximum_batch':8,'release_training_buffers_before_native':True,'native_evaluation':'terminal real15 demonstrations then128 verified-prefix training; joint fullcold16 then128; cold32dev iftraining>=86',
        'scope':'current native16/32 geometry plus both frozen experts scores, actual supervised intervention labels; no native future query during policy inference'})
    parameters=[v for v in actor.parameters()if v.requires_grad];optimizer=torch.optim.AdamW(parameters,lr=.0001,weight_decay=.001)
    hard=neg;hard_pos=pos;metrics=[]
    for step in range(20000):
        if step==12000:
            for group in optimizer.param_groups:group['lr']=.00001
        ids=torch.cat((pos[torch.randint(len(pos),(64,),device='cuda')],hard_pos[torch.randint(len(hard_pos),(64,),device='cuda')],
                       neg[torch.randint(len(neg),(256,),device='cuda')],hard[torch.randint(len(hard),(256,),device='cuda')]))
        logits=actor.paired_score(x[ids],p[ids],proposed[ids])
        loss=F.binary_cross_entropy_with_logits(logits[:128],y[ids[:128]])+F.binary_cross_entropy_with_logits(logits[128:],y[ids[128:]])
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(parameters,1.);optimizer.step()
        interval=1000 if step<12000 else 200
        if(step+1)%interval==0:
            with torch.no_grad():
                scores=torch.cat([actor.paired_score(x[i:i+2048],p[i:i+2048],proposed[i:i+2048])for i in range(0,len(x),2048)])
                hard=neg[scores[neg].topk(min(2048,len(neg))).indices];hard_pos=pos[scores[pos].topk(min(64,len(pos)),largest=False).indices]
                record={'step':step+1,'bce':float(loss.detach()),'positive_above_point5':int((scores[pos]>0).sum()),
                    'positive_above_point95':int((scores[pos].sigmoid()>.95).sum()),'effective_negative_above_point5':int((scores[neg]>0).sum()),
                    'effective_negative_above_point95':int((scores[neg].sigmoid()>.95).sum()),'minimum_positive_logit':float(scores[pos].min()),'maximum_negative_logit':float(scores[neg].max())}
            metrics.append(record);print('paired expert gate',args.kind,record,flush=True)
            if(step+1)%1000==0:torch.save({'model':{k:v.detach().cpu().clone()for k,v in actor.state_dict().items()},'optimizer':optimizer.state_dict(),'steps':step+1},args.out/f'checkpoint-step-{step+1}.pt')
    weights={k:v.detach().cpu().clone()for k,v in actor.state_dict().items()};assert all(torch.equal(v,weights['inner.'+k])for k,v in frozen.items())
    torch.save({'model':weights,'optimizer':optimizer.state_dict(),'steps':20000,'plan_sha256':sha256(args.out/'plan.json')},args.out/'optimizer.pt')
    cpu=cls(args.body,sha256(args.body)).eval();cpu.load_state_dict(weights);torch.jit.script(cpu).save(str(args.out/'raw_policy.ts'))
    save_json(args.out/'update.json',{'optimizer_steps':20000,'all_frozen_action_body_tensors_equal':True,'checkpoint_sha256':sha256(args.out/'raw_policy.ts'),
        'metrics':metrics,'scope':'actual supervised gate update and GPU training metrics; complete NN capability decided only by native outcomes below'})
    audit_update(SimpleNamespace(source=args.out,data=args.data,out=args.out/'update-audit',kind=args.kind+'_gate',body=args.body))
    # Actual saved-update audit is complete; full training buffers are no longer needed for native inference.
    del actor,parameters,optimizer,x,y,p,proposed,scores,values,cpu_x,cpu_y,logits,loss,ids,hard,hard_pos,pos,neg
    torch.cuda.empty_cache()
    manifest=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text());roots=manifest['training_roots']
    prefixes={r['seed']:(Path(r['folder']),REFERENCE)for r in manifest['prefixes']}
    first=[36512,36505,36516,36518,36570,36540,36503,36564,36529,36513,36602,36507,36514,36510,36525]if args.kind=='terminal'else roots[:16]
    target=12 if args.kind=='terminal'else sum(r['normal_cleared']for r in manifest['reference_episodes']if r['seed']in first)
    records=[]
    for i,threshold in enumerate((.5,.95)):
        folder=args.out/f'candidate-{i}';folder.mkdir();cpu.threshold=threshold;checkpoint=folder/'policy.ts';torch.jit.script(cpu).save(str(checkpoint))
        rows=batch_campaigns(BINARY,'/root/v400-data/game',folder/'training',first,checkpoint,RECIPE,env_class=CampaignLogicEnv,
            warm_prefixes=prefixes if args.kind=='terminal'else None,inference_threads=2)
        record={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'threshold':threshold,'episodes':rows,'summary':summary(rows)}
        records.append(record);save_json(folder/'selection-panel.json',record)
    selected=max(records,key=lambda r:(r['summary']['normal_clears'],-r['summary']['deaths']));save_json(args.out/'selection.json',{'selected':selected['checkpoint'],'candidates':records})
    if selected['summary']['normal_clears']<target:
        save_json(args.out/'results.json',{'initial_gate_passed':False,'selected_summary':selected['summary'],'goal_complete':False});return
    folder=Path(selected['checkpoint']).parent;rows=list(selected['episodes']);remaining=[s for s in roots if s not in first]
    for start in range(0,len(remaining),8):
        rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',folder/'training',remaining[start:start+8],selected['checkpoint'],RECIPE,
            env_class=CampaignLogicEnv,warm_prefixes=prefixes if args.kind=='terminal'else None,inference_threads=2))
        save_json(args.out/'progress.json',{'training_summary':summary(rows)})
    assert len(rows)==len({r['seed']for r in rows})==128
    training={'episodes':rows,'summary':summary(rows)};save_json(args.out/'training-results.json',training);development=None
    if training['summary']['normal_clears']>=86:
        seeds=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'];rows=[]
        for start in range(0,32,8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',args.out/'development',seeds[start:start+8],selected['checkpoint'],RECIPE,env_class=CampaignLogicEnv,inference_threads=2))
            save_json(args.out/'development-progress.json',{'summary':summary(rows)})
        development={'episodes':rows,'summary':summary(rows)};save_json(args.out/'development-results.json',development)
        jobs=[(str(args.out/'development'/f'campaign-{s}'),selected['checkpoint'])for s in seeds]
        with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn'))as pool:checks=list(pool.map(audit_episode,jobs))
        dest=args.out/'development-audit';dest.mkdir();save_json(dest/'verification.json',{'checkpoint_sha256':selected['checkpoint_sha256'],
            'episodes':checks,'decisions':sum(r['decisions']for r in checks),'rng_draws':0,'scope':'all32 actual natural cold dev NN actions/native flags/rewards independently recomputed; no final panel allocated'})
    save_json(args.out/'results.json',{'selected':selected['checkpoint'],'selected_sha256':selected['checkpoint_sha256'],
        'training_summary':training['summary'],'development':development,'goal_complete':False})

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','body','out'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--kind',choices=('terminal','campaign'),required=True)
    main(parser.parse_args())
