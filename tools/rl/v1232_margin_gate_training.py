"""Learn intervention timing from every real teacher-path state; freeze the action body."""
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
from tools.rl.v1209_fullscope_terminal_policy import FullScopeTerminalPolicy as LearnedInterventionPolicy
from tools.rl.v1058_terminal_branch_teacher import BINARY,RECIPE,REFERENCE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v912_normal_campaign import summary
from tools.rl.v1178_resource_behavior_data import predictions
from touhou_rl.training_arena.dual_horizon import DualHorizonEnv as ResourceLogicEnv
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1232_margin_gate_training_20261130')
DATA=Path('.tmp_v1230_full_coverage_gate_data_20261130')
BODY=Path('.tmp_v1229_dagger_body_continuation_20261130/raw_policy.ts')

def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(1);torch.manual_seed(1192);torch.backends.cuda.matmul.allow_tf32=False
    for rel in ('tools/rl/v1232_margin_gate_training.py','tools/rl/v1209_fullscope_terminal_policy.py','tools/rl/v1204_normalized_terminal_policy.py','tools/rl/v1195_terminal_clock_policy.py','tools/rl/v1206_fullscope_terminal_body.py','tools/rl/v1224_centered_terminal_body.py',
                'tools/rl/v1149_dual_collision_policy.py','touhou_rl/training_arena/dual_horizon.py'):
        p=OUT/'sources'/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,p)
    deadline=time.monotonic()+1800
    while not BODY.with_name('update.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('actual centered body update required')
        time.sleep(3)
    actor=LearnedInterventionPolicy(BODY,sha256(BODY))
    prior_update=Path('.tmp_v1226_diverse_terminal_gate_training_20261130/optimizer.pt');previous=torch.load(prior_update,map_location='cpu',weights_only=False)
    assert previous['steps']==12000
    body_update=json.loads(BODY.with_name('update.json').read_text());assert body_update['teacher_action_correct']==body_update['teacher_action_rows']==2233
    initial=actor.state_dict()
    for key,value in previous['model'].items():
        if key.startswith('gate.') or key in ('clock_projection.weight','clock_periods'):
            assert key in initial and initial[key].shape==value.shape
            initial[key]=value
    actor.load_state_dict(initial);torch.jit.script(actor.eval()).save(str(OUT/'initial.ts'))
    save_json(OUT/'preflight.json',{'script_compilation':True,'before_optimizer_steps':True,'frozen_body_sha256':sha256(BODY)})
    deadline=time.monotonic()+2700
    while not (DATA/'manifest.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('all real teacher gate states with current576 geometry required')
        time.sleep(5)
    meta=json.loads((DATA/'manifest.json').read_text());assert meta['observation_features']==576 and meta['source_changed_total']==2233
    assert sha256(DATA/'gate.npz')==meta['gate_sha256']
    with np.load(DATA/'gate.npz',allow_pickle=False) as d:x=torch.from_numpy(d['features'].copy());y=torch.from_numpy(d['intervene'].copy())
    assert len(x)==meta['rows'] and int(y.sum())==meta['positive'] and int(y.sum())==2233
    frozen={k:v.clone() for k,v in actor.inner.state_dict().items()}
    reference_actions=predictions(actor.base,x[:,:522].numpy());body_actions=predictions(actor.inner,x[:,:522].numpy())
    disagreement=torch.from_numpy(reference_actions!=body_actions);assert bool(disagreement[y>.5].all())
    np.savez_compressed(OUT/'training_arbitration.npz',reference_action=reference_actions,body_action=body_actions,disagreement=disagreement.numpy())
    save_json(OUT/'plan.json',{'body_sha256':sha256(BODY),'data_manifest_sha256':sha256(DATA/'manifest.json'),
              'rows':len(x),'positive_rows':int(y.sum()),'optimizer_steps':24000,'prior_gate_steps':12000,'optimizer_restart':False,'additional_steps':12000,'activation_change':'adaptive Linear200x64 then LayerNorm64 and SiLU','prior_optimizer_sha256':sha256(prior_update),'effective_negative_rows':int(((y<.5)&disagreement).sum()),'clock_periods_frames':[4,16,64,256],'hard_negative_refresh_steps':200,'hard_negative_count':64,'positive_target_logit':4,'negative_target_logit':-2,
              'thresholds':[.5,.95],'training_demo_roots':[36512,36505,36516,36518,36570,36540,36503,36564,36529,36513,36602,36507,36514,36510,36525],
              'demo_gate_minimum':12,'scope':'margin training with top64 hard negatives refreshed200steps, complete6B scope including ordinary enemies; centered2233/2233 action body; normalized learned intervention gate, all fifteen expert/current-student paths plus dense original winning negatives, native96-safe anchors; no future inference; natural128 and cold32dev gates unchanged'})
    actor.cuda();x=x.cuda();y=y.cuda();pos=torch.nonzero(y>.5).flatten();neg=torch.nonzero((y<.5)&disagreement.cuda()).flatten();hard=neg;hard_positive=pos
    parameters=[p for p in list(actor.gate.parameters())+list(actor.clock_projection.parameters()) if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=.00005,weight_decay=.001)
    optimizer.load_state_dict(previous['optimizer'])
    for group in optimizer.param_groups:group['lr']=.00005
    metrics=[]
    for step in range(12000):
        indices=torch.cat((pos[torch.randint(len(pos),(64,),device='cuda')],hard_positive[torch.randint(len(hard_positive),(64,),device='cuda')],neg[torch.randint(len(neg),(256,),device='cuda')],hard[torch.randint(len(hard),(256,),device='cuda')]))
        logits=actor.gate_logits(x[indices]);loss=F.softplus(4-logits[:128]).mean()+F.softplus(2+logits[128:]).mean()
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(parameters,1.);optimizer.step()
        if (step+1)%200==0:
            with torch.inference_mode():
                scores=torch.cat([actor.gate_logits(v) for v in x.split(2048)])
                hard=neg[scores[neg].topk(min(64,len(neg))).indices]
                hard_positive=pos[scores[pos].topk(min(64,len(pos)),largest=False).indices]
                row={'step':12000+step+1,'margin_loss':float(loss.detach()),'positive_min_logit':float(scores[pos].min()),'effective_negative_max_logit':float(scores[neg].max()),'positive_above_point5':int((scores[pos].sigmoid()>.5).sum()),
                     'positive_above_point95':int((scores[pos].sigmoid()>.95).sum()),'negative_above_point5':int((scores[neg].sigmoid()>.5).sum()),
                     'negative_above_point95':int((scores[neg].sigmoid()>.95).sum())}
            metrics.append(row);print('margin intervention optimizer',row,flush=True)
            if (step+1)%2000==0:
                torch.save({'model':{k:v.detach().cpu().clone() for k,v in actor.state_dict().items()},'optimizer':optimizer.state_dict(),'steps':12000+step+1},OUT/f'checkpoint-step-{12000+step+1}.pt')
    weights={k:v.detach().cpu().clone() for k,v in actor.state_dict().items()}
    assert all(torch.equal(v,weights['inner.'+k]) for k,v in frozen.items())
    torch.save({'model':weights,'optimizer':optimizer.state_dict(),'steps':24000,'prior_gate_steps':12000,'optimizer_restart':False,'plan_sha256':sha256(OUT/'plan.json')},OUT/'optimizer.pt')
    cpu=LearnedInterventionPolicy(BODY,sha256(BODY));cpu.load_state_dict(weights);cpu.eval()
    torch.jit.script(cpu).save(str(OUT/'raw_policy.ts'))
    with torch.inference_mode():scores=torch.cat([cpu.gate_logits(v) for v in x.cpu().split(512)]).sigmoid()
    save_json(OUT/'update.json',{'optimizer_steps':24000,'prior_gate_steps':12000,'optimizer_restart':False,'all_frozen_action_body_tensors_equal':True,'metrics':metrics,
              'positive_above_point5':int((scores[y.cpu()>.5]>.5).sum()),'positive_above_point95':int((scores[y.cpu()>.5]>.95).sum()),
              'negative_above_point5':int((scores[y.cpu()<.5]>.5).sum()),'negative_above_point95':int((scores[y.cpu()<.5]>.95).sum()),
              'checkpoint_sha256':sha256(OUT/'raw_policy.ts'),'scope':'all actual source training states only; training focused on policy disagreements, CPU negative counts below still include all raw negative states; not held-out or native full-game performance'})
    manifest=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text());roots=manifest['training_roots']
    prefixes={r['seed']:(Path(r['folder']),REFERENCE) for r in manifest['prefixes']}
    demo=[36512,36505,36516,36518,36570,36540,36503,36564,36529,36513,36602,36507,36514,36510,36525];records=[]
    for i,threshold in enumerate((.5,.95)):
        folder=OUT/f'candidate-{i}';folder.mkdir();cpu.threshold=threshold;checkpoint=folder/'policy.ts';torch.jit.script(cpu).save(str(checkpoint))
        rows=batch_campaigns(BINARY,'/root/v400-data/game',folder/'training',demo,checkpoint,RECIPE,env_class=ResourceLogicEnv,warm_prefixes=prefixes)
        record={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'threshold':threshold,'episodes':rows,'summary':summary(rows)}
        records.append(record);save_json(folder/'demo15.json',record)
    selected=max(records,key=lambda r:(r['summary']['normal_clears'],-r['summary']['deaths']))
    save_json(OUT/'selection.json',{'selected':selected['checkpoint'],'candidates':records,'all_roots_training_demonstrations':True})
    if selected['summary']['normal_clears']<12:
        save_json(OUT/'results.json',{'demonstration_gate_passed':False,'selected_summary':selected['summary'],'goal_complete':False});return
    folder=Path(selected['checkpoint']).parent;rows=list(selected['episodes']);remaining=[seed for seed in roots if seed not in demo]
    for start in range(0,len(remaining),8):
        rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',folder/'training',remaining[start:start+8],selected['checkpoint'],RECIPE,env_class=ResourceLogicEnv,warm_prefixes=prefixes))
        save_json(folder/'progress.json',{'summary':summary(rows)})
    assert len(rows)==len({r['seed'] for r in rows})==128
    training={'episodes':rows,'summary':summary(rows)};save_json(folder/'results.json',training);development=None
    if training['summary']['normal_clears']>=manifest['reference_training_summary']['normal_clears']:
        seeds=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'];rows=[]
        for start in range(0,32,8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',OUT/'development',seeds[start:start+8],selected['checkpoint'],RECIPE,env_class=ResourceLogicEnv))
            save_json(OUT/'development-progress.json',{'summary':summary(rows)})
        development={'episodes':rows,'summary':summary(rows)}
    save_json(OUT/'results.json',{'selected':selected['checkpoint'],'selected_sha256':selected['checkpoint_sha256'],
              'training_summary':training['summary'],'development':development,'goal_complete':False})

if __name__=='__main__':main()
