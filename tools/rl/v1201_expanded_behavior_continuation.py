"""Distill every real committed correction, then test whole natural Normal games."""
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
from tools.rl.v1179_dense_resource_policy import DenseResourcePolicy
from tools.rl.v1058_terminal_branch_teacher import REFERENCE,BINARY,RECIPE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.resource_logic import ResourceLogicEnv
from touhou_rl.training_arena.logic import sha256

def export(actor,path):
    script=torch.jit.script(actor.eval())
    script.save(str(path))

def main(args):
    args.out.mkdir(exist_ok=False);torch.set_num_threads(1);torch.manual_seed(1180);torch.backends.cuda.matmul.allow_tf32=False
    for rel in ('tools/rl/v1201_expanded_behavior_continuation.py','tools/rl/v1179_dense_resource_policy.py',
                'tools/rl/v1149_dual_collision_policy.py','touhou_rl/training_arena/resource_logic.py'):
        p=args.out/'sources'/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,p)
    probe=DenseResourcePolicy(REFERENCE,sha256(REFERENCE),torch.zeros((2,576)));export(probe,args.out/'shape_preflight.ts')
    deadline=time.monotonic()+1800
    while not (args.data/'manifest.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('genuine dense behavior dataset required')
        time.sleep(5)
    meta=json.loads((args.data/'manifest.json').read_text());assert meta['reference_sha256']==sha256(REFERENCE)
    assert sha256(args.data/'behavior.npz')==meta['behavior_sha256'] and sha256(args.data/'anchors.npz')==meta['anchors_sha256']
    with np.load(args.data/'behavior.npz',allow_pickle=False) as d:
        x=torch.from_numpy(d['features'].copy());y=torch.from_numpy(d['action'].copy()).long();changed=torch.from_numpy(d['changed'].copy())
    with np.load(args.data/'anchors.npz',allow_pickle=False) as d:anchors=torch.from_numpy(d['features'].copy())
    tx=x[changed];ty=y[changed];ax=torch.cat((anchors,x[~changed]));assert len(tx)>100 and len(ax)>1000
    actor=DenseResourcePolicy(REFERENCE,sha256(REFERENCE),tx)
    initial=Path('.tmp_v1180_dense_resource_training_20261130/optimizer.pt');saved=torch.load(initial,map_location='cpu',weights_only=False)
    actor.head.load_state_dict({k[5:]:v for k,v in saved['model'].items() if k.startswith('head.')})
    assert saved['steps']==6000
    frozen={k:v.clone() for k,v in actor.base.state_dict().items()}
    assert all(torch.equal(v,saved['model']['base.'+k]) for k,v in frozen.items())
    export(actor,args.out/'initial.ts')
    save_json(args.out/'plan.json',{'reference_sha256':sha256(REFERENCE),'data_manifest_sha256':sha256(args.data/'manifest.json'),
              'initial_geometry_head_sha256':sha256(initial),'optimizer_steps':6000+args.steps,'initial_optimizer_steps':6000,'additional_optimizer_steps':args.steps,'actual_changed_rows':len(tx),'retention_anchors':len(ax),
              'allowed_stages':[4,5],'allowed_player_states':[0],'allowed_bombs':[0],'radii':[0.,1.],
              'scope':'learn every real2-frame committed teacher action; current576 only; no future query, no prior-stage cache; first16 training gate >=reference before full128'})
    actor.cuda();tx,ty,ax=tx.cuda(),ty.cuda(),ax.cuda();optimizer=torch.optim.AdamW([p for p in actor.head.parameters() if p.requires_grad],lr=.0001,weight_decay=.001)
    optimizer.load_state_dict(saved['optimizer'])
    for group in optimizer.param_groups:group['lr']=.0001
    metrics=[]
    for step in range(args.steps):
        at=torch.randint(len(tx),(128,),device='cuda');anchor=ax[torch.randint(len(ax),(256,),device='cuda')]
        logits,_=actor(tx[at]);current,_=actor(anchor)
        with torch.no_grad():prior,_=actor.base(anchor[...,:522])
        ce=F.cross_entropy(logits,ty[at]);retention=F.kl_div(current.log_softmax(-1),prior.softmax(-1),reduction='batchmean')
        loss=ce+2.5*retention;optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(actor.head.parameters(),1.);optimizer.step()
        if (step+1)%500==0:
            row={'step':6000+step+1,'teacher_ce':float(ce.detach()),'retention_kl':float(retention.detach())};metrics.append(row);print('dense resource optimizer',row,flush=True)
    weights={k:v.detach().cpu().clone() for k,v in actor.state_dict().items()};assert all(torch.equal(v,weights['base.'+k]) for k,v in frozen.items())
    torch.save({'model':weights,'optimizer':optimizer.state_dict(),'steps':6000+args.steps,'additional_steps':args.steps,'plan_sha256':sha256(args.out/'plan.json')},args.out/'optimizer.pt')
    cpu=DenseResourcePolicy(REFERENCE,sha256(REFERENCE),tx.cpu());cpu.load_state_dict(weights);export(cpu,args.out/'raw_policy.ts')
    with torch.inference_mode():fit=float((cpu(tx.cpu())[0].argmax(-1)==ty.cpu()).float().mean())
    save_json(args.out/'update.json',{'optimizer_steps':6000+args.steps,'additional_steps':args.steps,'teacher_action_fit':fit,'metrics':metrics,'frozen_base_equal':True,
              'checkpoint_sha256':sha256(args.out/'raw_policy.ts'),'scope':'training fit only; complete natural native outcomes still required'})
    manifest=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text());seeds=manifest['training_roots']
    reference_first16=sum(r['normal_cleared'] for r in manifest['reference_episodes'] if r['seed'] in seeds[:16]);records=[]
    for i,radius in enumerate((0.,1.)):
        folder=args.out/f'candidate-{i}';folder.mkdir();cpu.radius=radius;checkpoint=folder/'policy.ts';export(cpu,checkpoint);rows=[]
        for start in range(0,16,8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',folder/'training',seeds[start:start+8],checkpoint,RECIPE,env_class=ResourceLogicEnv))
            save_json(folder/'progress.json',{'summary':summary(rows)})
        row={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'radius':radius,'episodes':rows,'summary':summary(rows)}
        records.append(row);save_json(folder/'first16.json',row)
    selected=max(records,key=lambda r:(r['summary']['normal_clears'],-r['summary']['deaths']))
    save_json(args.out/'selection.json',{'selected':selected['checkpoint'],'candidates':records,'reference_first16':reference_first16,'training_only':True})
    if selected['summary']['normal_clears']<reference_first16:
        save_json(args.out/'results.json',{'early_training_gate_passed':False,'first16_reference':reference_first16,'selected_summary':selected['summary'],'goal_complete':False});return
    folder=Path(selected['checkpoint']).parent;rows=list(selected['episodes'])
    for start in range(16,128,8):
        rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',folder/'training',seeds[start:start+8],selected['checkpoint'],RECIPE,env_class=ResourceLogicEnv))
        save_json(folder/'progress.json',{'summary':summary(rows)})
    train={'episodes':rows,'summary':summary(rows)};save_json(folder/'results.json',train);development=None
    if train['summary']['normal_clears']>=manifest['reference_training_summary']['normal_clears']:
        roots=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'];rows=[]
        for start in range(0,32,8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',args.out/'development',roots[start:start+8],selected['checkpoint'],RECIPE,env_class=ResourceLogicEnv))
            save_json(args.out/'development-progress.json',{'summary':summary(rows)})
        development={'episodes':rows,'summary':summary(rows)}
    save_json(args.out/'results.json',{'selected':selected['checkpoint'],'selected_sha256':selected['checkpoint_sha256'],
              'training_summary':train['summary'],'development':development,'goal_complete':False})

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('.tmp_v1187_expanded_dense_behavior_20261130'))
    parser.add_argument('--out',type=Path,default=Path('.tmp_v1201_expanded_behavior_continuation_20261130'))
    parser.add_argument('--steps',type=int,default=10000)
    main(parser.parse_args())
