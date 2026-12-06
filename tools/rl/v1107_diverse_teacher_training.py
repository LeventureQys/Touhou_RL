"""Train from verified diverse fork outcomes and test current-state transfer."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v1005_phase_policy import export_phase
from tools.rl.v1068_supported_teacher import descriptors
from tools.rl.v1087_shared_action_teacher import SharedFullInputPolicy
from tools.rl.v1058_terminal_branch_teacher import REFERENCE,BINARY,RECIPE
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv

ONLY_SUCCESSFUL_ANCHORS=False
EXTRA_SOURCES=()
CANDIDATE_SCOPES=((1,.5),(1,1.),(2,1.))
INITIAL_HEAD=None

class GeometryTeacherPolicy(SharedFullInputPolicy):
    scope_mode:int
    clearance_limit:float

    def __init__(self,phases,examples,radius=1.,scope_mode=0):
        super().__init__(REFERENCE,sha256(REFERENCE),phases,examples,radius,False)
        self.scope_mode=int(scope_mode)
        self.clearance_limit=16.
        # Ignore exact Boss-clock matching in this experiment. Gate by current
        # phase, physical position and candidate risk instead of timestamp boxes.
        self.radii[-1]=1e6

    def active(self,features):
        contexts=features[...,394:490].unflatten(-1,(4,24))
        bosses=(contexts[...,0]>.5)&(contexts[...,1]>.5)
        slot=bosses.to(torch.long).argmax(-1)
        phase=torch.round(contexts[...,8]*512).long().gather(-1,slot.unsqueeze(-1)).squeeze(-1)
        return (features[...,167]>.5)&((features[...,8]>.5)|(features[...,11]>.5))&bosses.any(-1)&(phase.unsqueeze(-1)==self.allowed_phases).any(-1)

    @torch.jit.export
    def delta(self,features,prior):
        gate=self.active(features)
        if not bool(gate.any()):return torch.zeros_like(prior)
        if self.scope_mode==1:
            gate=gate&self.supported(features)
        elif self.scope_mode==2:
            movement=prior.argmax(-1)//4
            risks=features[...,339:393].unflatten(-1,(18,3))[...,0]
            clearance=risks.gather(-1,movement.unsqueeze(-1)).squeeze(-1)*16+4
            gate=gate&(clearance<=self.clearance_limit)
        normalized=features.clone()
        normalized[...,7]*=.01
        normalized=normalized.clamp(-4,4)
        return 16*torch.tanh(self.head(normalized,prior))*gate.to(features.dtype).unsqueeze(-1)*self.gain


def teacher_dataset(manifest_path):
    manifest=json.loads(manifest_path.read_text());assert manifest['usable_for_training']
    old=Path('.tmp_v1085_full_input_teacher_training_20261130/dataset.npz')
    with np.load(old,allow_pickle=False) as data:
        examples={x.tobytes():(x.copy(),mask.copy()) for x,mask in zip(data['features'],data['winning_full_inputs'])}
    scorer=torch.jit.load(str(REFERENCE)).eval();segments=[];continuations=[]
    for item in manifest['states']:
        options=[]
        for record in item['records']:
            row=record['episode']
            if not row['normal_cleared'] or record['choice']%2:continue
            folder=Path(record['folder']);assert sha256(folder/'episode.json')==record['record_sha256']
            assert sha256(folder/'trajectory.npz')==row['trajectory_sha256']
            n=row['forced_action_steps']
            with np.load(folder/'trajectory.npz',allow_pickle=False) as data:
                x=torch.from_numpy(data['features'][:n+32].copy())
                action=torch.from_numpy(data['action'][:n].copy())
            with torch.inference_mode():
                logits,_=scorer(x[:n]);cost=-logits.log_softmax(-1).gather(-1,action[:,None]).mean()
            options.append((float(cost),folder,x,action,n,row['trajectory_sha256']))
        for cost,folder,x,action,n,identity in sorted(options,key=lambda r:r[0])[:2]:
            for vector,a in zip(x[:n].numpy(),action.numpy()):
                contexts=vector[394:490].reshape(4,24)
                if not ((vector[8]>.5 or vector[11]>.5) and np.any((contexts[:,0]>.5)&(contexts[:,1]>.5))):continue
                key=vector.tobytes()
                if key not in examples:examples[key]=(vector,np.zeros(72,np.bool_))
                examples[key][1][int(a)]=True
            continuations.append(x[n:])
            segments.append({'folder':str(folder),'trajectory_sha256':identity,'forced_steps':n,'prior_cost':cost})
    assert len(segments)>=4
    x=torch.from_numpy(np.stack([v[0] for v in examples.values()]))
    mask=torch.from_numpy(np.stack([v[1] for v in examples.values()]))
    _,phases=descriptors(x)
    return x,mask,sorted(set(phases.long().tolist())),segments,continuations


def main(args):
    args.out.mkdir(exist_ok=False);torch.set_num_threads(1);torch.manual_seed(1107)
    torch.backends.cuda.matmul.allow_tf32=False
    for rel in ('tools/rl/v1107_diverse_teacher_training.py','tools/rl/v1087_shared_action_teacher.py',
                'tools/rl/v1085_full_input_teacher_training.py','tools/rl/v985_fast_campaign.py')+EXTRA_SOURCES:
        target=args.out/'sources'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,target)
    save_json(args.out/'waiting.json',{'teacher_manifest':str(args.teachers),'scope':'waiting does not count as training; no final seeds'})
    deadline=time.monotonic()+1800
    while not args.teachers.exists():
        if time.monotonic()>deadline:raise TimeoutError('verified actual teacher manifest missing')
        time.sleep(10)
    tx,tm,phases,segments,continuations=teacher_dataset(args.teachers)
    model=GeometryTeacherPolicy(phases,tx)
    if INITIAL_HEAD is not None:
        previous=torch.jit.load(str(INITIAL_HEAD)).eval()
        assert previous.prefix_policy_sha256==sha256(REFERENCE)
        initial={k[5:]:v for k,v in previous.state_dict().items() if k.startswith('head.')}
        assert initial.keys()==model.head.state_dict().keys()
        model.head.load_state_dict(initial)
    teacher_keys={x.numpy().tobytes() for x in tx}
    anchors=[];sources=[]
    for root in (Path('.tmp_v1057_diverse_prefix_collection_20261130'),Path('.tmp_v1089_diverse_training_reference_20261130')):
        manifest=json.loads((root/'manifest.json').read_text());assert manifest['usable']
        for seed in manifest['training_roots']:
            path=root/'reference'/f'campaign-{seed}'/'episode.json'
            row=json.loads(path.read_text());assert row['seed']<38000 and row['end']!='frame_cap'
            if ONLY_SUCCESSFUL_ANCHORS and not row['normal_cleared']:continue
            assert sha256(path.with_name('trajectory.npz'))==row['trajectory_sha256']
            with np.load(path.with_name('trajectory.npz'),allow_pickle=False) as data:x=torch.from_numpy(data['features'].copy())
            x=x[model.active(x)][::8]
            keep=[i for i,v in enumerate(x) if v.numpy().tobytes() not in teacher_keys]
            x=x[keep];anchors.append(x)
            sources.append({'seed':seed,'rows':len(x),'record_sha256':sha256(path),'reference_cleared':row['normal_cleared']})
    anchors.extend(x[model.active(x)] for x in continuations)
    safe=torch.cat(anchors)
    with torch.inference_mode():
        prior=torch.cat([model.base(chunk)[0] for chunk in safe.split(512)])
        target=prior.argmax(-1);chosen=prior.gather(-1,target[:,None]).squeeze(-1)
        gap=(chosen-prior.scatter(-1,target[:,None],-1e9).amax(-1)).clamp(0,.05)
        if INITIAL_HEAD is None:assert torch.equal(model(tx)[0],model.base(tx)[0])
    np.savez_compressed(args.out/'dataset.npz',features=tx.numpy(),winning_inputs=tm.numpy(),phase_ids=np.asarray(phases))
    np.savez_compressed(args.out/'anchors.npz',features=safe.numpy(),prior_logits=prior.numpy(),target=target.numpy(),required_gap=gap.numpy())
    save_json(args.out/'plan.json',{'teacher_manifest_sha256':sha256(args.teachers),'teacher_rows':len(tx),
              'anchor_rows':len(safe),'segments':segments,'anchors':sources,'allowed_phases':phases,
              'optimizer_steps':args.steps,'reference_sha256':sha256(REFERENCE),'binary_sha256':sha256(BINARY),
              'architecture':type(model).__name__,'head_type':type(model.head).__name__,
              'only_successful_anchors':ONLY_SUCCESSFUL_ANCHORS,
              'initial_head_checkpoint':str(INITIAL_HEAD) if INITIAL_HEAD is not None else None,
              'initial_head_checkpoint_sha256':sha256(INITIAL_HEAD) if INITIAL_HEAD is not None else None,
              'geometry_clock_gate':False,'state_scope':[0,3],'scope':'state-only student gradients; native teachers supply labels; all192 roots are training; no final panel'})
    frozen={k:v.clone() for k,v in model.base.state_dict().items()}
    model.cuda();device_tensors=[v.cuda() for v in (tx,tm,safe,prior,target,gap)]
    dx,dm,ds,dp,dt,dg=device_tensors
    optimizer=torch.optim.AdamW(model.head.parameters(),lr=.00015,weight_decay=.001)
    metrics=[]
    for step in range(args.steps):
        i=torch.randint(len(tx),(min(256,len(tx)),),device='cuda');j=torch.randint(len(safe),(512,),device='cuda')
        logits,_=model(dx[i]);mask=dm[i]
        teacher_loss=(logits.masked_fill(mask,-1e9).amax(-1)-logits.masked_fill(~mask,-1e9).amax(-1)+.25).clamp_min(0).mean()
        logits,_=model(ds[j]);best=logits.gather(-1,dt[j,None]).squeeze(-1)
        anchor_loss=(logits.scatter(-1,dt[j,None],-1e9).amax(-1)-best+dg[j]).clamp_min(0).mean()
        kl=(dp[j].softmax(-1)*(dp[j].log_softmax(-1)-logits.log_softmax(-1))).sum(-1).mean()
        penalty=model.correction(ds[j]).square().mean()
        loss=4*teacher_loss+3*anchor_loss+.1*kl+.08*penalty
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.head.parameters(),1.);optimizer.step()
        if (step+1)%100==0:
            metrics.append({'step':step+1,'teacher_margin':float(teacher_loss.detach()),'anchor_margin':float(anchor_loss.detach()),'kl':float(kl.detach())})
        if (step+1)%1000==0:print('diverse teacher optimizer',step+1,metrics[-1],flush=True)
    weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    assert all(torch.equal(v,weights['base.'+k]) for k,v in frozen.items())
    torch.save({'model':weights,'optimizer':optimizer.state_dict(),'steps':args.steps,'plan_sha256':sha256(args.out/'plan.json')},args.out/'optimizer.pt')
    cpu=GeometryTeacherPolicy(phases,tx);cpu.load_state_dict(weights)
    export_phase(cpu,args.out/'raw_policy.ts')
    with torch.inference_mode():
        prediction=cpu(tx)[0].argmax(-1);fit=tm.gather(-1,prediction[:,None]).float().mean()
    save_json(args.out/'update.json',{'optimizer_steps':args.steps,'teacher_fit':float(fit),'metrics':metrics,'frozen_base_equal':True,'checkpoint_sha256':sha256(args.out/'raw_policy.ts')})
    training_manifest=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text())
    prefixes={m['seed']:(Path(m['folder']),REFERENCE) for m in training_manifest['prefixes']}
    seeds=training_manifest['training_roots'];candidates=[]
    for index,(scope,radius) in enumerate(CANDIDATE_SCOPES):
        folder=args.out/f'candidate-{index}';folder.mkdir()
        actor=GeometryTeacherPolicy(phases,tx,radius,scope)
        current=actor.state_dict();current.update({k:v for k,v in weights.items() if k!='radii'});actor.load_state_dict(current)
        checkpoint=folder/'policy.ts';export_phase(actor,checkpoint)
        # This changed scope cannot alter the pre-6B actor. Check real inputs.
        with torch.inference_mode():
            probe=tx.clone();probe[:,167]=0
            assert torch.equal(actor(probe)[0],actor.base(probe)[0])
            assert torch.equal(actor(probe)[0],torch.jit.load(str(checkpoint))(probe)[0])
        rows=[]
        for start in range(0,len(seeds),8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',folder/'training',seeds[start:start+8],checkpoint,
                        RECIPE,env_class=PhaseLogicEnv,warm_prefixes=prefixes))
            save_json(folder/'progress.json',{'summary':summary(rows)})
        record={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'scope_mode':scope,'radius':radius,
                'episodes':rows,'summary':summary(rows),'purpose':'all128 exposed training roots; no final acceptance'}
        candidates.append(record);save_json(folder/'results.json',record)
        print('diverse teacher training panel',index,summary(rows),flush=True)
    selected=max(candidates,key=lambda r:r['summary']['normal_clears'])
    save_json(args.out/'selection.json',{'selected':selected['checkpoint'],'candidates':candidates,'training_only':True})
    development=None
    if selected['summary']['normal_clears']>=training_manifest['reference_training_summary']['normal_clears']:
        roots=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'];rows=[]
        for start in range(0,32,8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',args.out/'development',roots[start:start+8],selected['checkpoint'],RECIPE,env_class=PhaseLogicEnv))
            save_json(args.out/'development-progress.json',{'summary':summary(rows)})
        development={'episodes':rows,'summary':summary(rows)}
    save_json(args.out/'results.json',{'selected':selected['checkpoint'],'selected_sha256':selected['checkpoint_sha256'],
              'training_summary':selected['summary'],'development':development,'goal_complete':False,
              'next':'audit actual full online development before any fresh acceptance; keep incumbent until evidence improves'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teachers',type=Path,default=Path('.tmp_v1106_fork_teacher_manifest_20261130/manifest.json'))
    parser.add_argument('--out',type=Path,default=Path('.tmp_v1107_diverse_teacher_training_20261130'))
    parser.add_argument('--steps',type=int,default=6000)
    main(parser.parse_args())
