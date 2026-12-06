"""Fit paired Ending outcomes and an ablation with exact eight-frame auxiliary labels."""

import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL, REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1651_repeated_early_option_fit import checked_export
from tools.rl.v1680_late_terminal_veto_fit import LateOutcomeModel
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import EXPOSED_NON_FINAL_SEEDS

SCREEN = tuple(range(39100,39108))
STEPS = 800
FOLDS = 4
UPDATES = 2*(FOLDS+1)*STEPS


class Outcome(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = LateOutcomeModel().requires_grad_(False)
        self.net = nn.Sequential(nn.Linear(33, 16),nn.Tanh(),nn.Linear(16, 4))
        self.register_buffer('center', torch.zeros(33))
        self.register_buffer('scale', torch.ones(33))

    def context(self,x,base,action,margin):
        hold=(base==action).to(x.dtype).unsqueeze(-1)
        unclipped_range=(margin.clamp(-16.,16.)/8.).unsqueeze(-1)
        return torch.cat((self.features.context(x,base,action,margin),hold,unclipped_range),dim=-1)

    def forward(self,x,base,action,margin):
        observations=self.context(x,base,action,margin)
        return self.net(((observations-self.center)/self.scale).clamp(-4.,4.))


class FixedEndingPolicy(nn.Module):
    def __init__(self,parent,outcome):
        super().__init__()
        self.input_features=576
        self.option_count=37
        self.commitment_steps=4
        self.uses_custom_lasers=True
        self.motion_delay_frames=1
        self.parent=parent
        self.reference=parent.reference
        self.outcome=outcome
        self.register_buffer('moves',torch.arange(18))

    @torch.jit.export
    def option_logits(self,x,prior):
        zero=torch.zeros_like(prior[...,:1])
        defer=torch.cat((zero,torch.full_like(prior[...,1:37],-1.e4)),dim=-1)
        if not bool(((x[...,167]>.5) & ((x[...,8]>.5)|(x[...,11]>.5)) & (x[...,3]==0)).any()):
            return defer,zero.squeeze(-1)
        logits,_=self.parent.option_logits(x,prior)
        margin=logits[...,1::2]
        base=prior.argmax(-1)
        shot=(base//2)%2
        action=self.moves*4+shot.unsqueeze(-1)*2
        repeated=base.unsqueeze(-1)+torch.zeros_like(self.moves)
        features=x.unsqueeze(-2)+torch.zeros_like(margin).unsqueeze(-1)
        end=self.outcome(features,repeated,action,margin)[...,:3].softmax(-1)
        value=end[...,2]-1.5*end[...,0]
        good=(margin>-9999)&(value>.13)
        advantage,rank=value.masked_fill(~good,-1.e4).max(-1)
        choice=rank*2+1
        choice=torch.where(advantage>.13,choice,torch.full_like(choice,2))
        return defer.scatter(-1,choice.unsqueeze(-1),advantage.unsqueeze(-1)),zero.squeeze(-1)

    def forward(self,x):
        return self.option_logits(x,self.reference(x[...,:522])[0])


def verify_arm(run, evidence, checkpoint, seed,index, option,win, proof_sha):
    epi=read(run/'episode.json')
    proof=read(evidence/'verification.json')
    assert sha256(evidence/'verification.json')==proof_sha
    assert proof['all_replayed576_equal'] and proof['native_final_equal'] and proof['all_actual72_inputs_equal']
    assert epi['checkpoint_sha256']==checkpoint and epi['warm_prefix']['source_decisions']==index
    assert epi['seed']==seed and epi['forced_option']==option and epi['normal_cleared']==proof['normal_cleared']==win
    file=run/'trajectory.npz'
    assert sha256(file)==epi['trajectory_sha256']
    with np.load(file,allow_pickle=False) as trace:
        return trace['features'][0].copy()


def pairs(folder, checkpoint, primary=False, regression=False):
    plan=read(folder/'plan.json')
    result=read(folder/'verification.json')
    assert plan['training_only'] and result['training_only'] and plan['checkpoint_sha256']==checkpoint
    assert result['actual_complete_replays' if primary else 'actual_full_native_replays'] == sum(len(r['arms' if primary else 'variants']) for r in result['rows'])
    out=[]
    for row in result['rows']:
        seed=row['seed']; index=row['branch_index' if primary else 'source_index']
        root=(folder/'endings'/f'seed-{seed}-index-{index}' if primary else
              folder/(f'seed-{seed}-index-{index}' if regression else f'seed-{seed}'))
        arms=row['arms' if primary else 'variants']
        observed={}
        for arm in arms:
            option=arm['option']; win=arm['normal_cleared' if primary else 'native_clear']
            run=root/f'option-{option:02d}'/f'campaign-{seed}'
            if primary:
                assert sha256(run/'episode.json')==arm['episode_sha256']
            x=verify_arm(run, root/f'audit-{option:02d}',checkpoint,seed,index,option,win,arm['independent_replay_sha256'])
            observed[option]=(x,win)
        base,clear=observed[0]
        for option,(features,win) in observed.items():
            assert np.array_equal(features,base)
            if option:
                out.append((seed,index,option,features,int(win)-int(clear)+1))
    return out


def encode(parent,x,options):
    prior=canonical_prior(parent.reference,x)
    base=prior.argmax(-1)
    with torch.inference_mode():
        logits=parent.option_logits(torch.from_numpy(x),torch.from_numpy(prior))[0].numpy()
    assert (options%2==1).all()
    action=((options-1)//2)*4+(base//2%2)*2
    margin=logits[np.arange(len(x)),options]
    return prior,base,action,margin


def train(terminal,local,use,aux):
    torch.manual_seed(1716)
    net=Outcome().eval()
    end=[torch.from_numpy(terminal[k][use]) for k in ('x','base','action','margin')]
    y=torch.from_numpy(terminal['label'][use])
    roots=terminal['seed'][use].tolist()
    counts=Counter(roots)
    weights=torch.tensor([1./counts[s] for s in roots])*torch.where(y==1,.65,torch.where(y==0,1.5,1.))
    local_from_train=~np.isin(local['seed'],terminal['seed'][~use])
    samples=[torch.from_numpy(local[k][local_from_train]) for k in ('x','base','action','margin')]
    dy=torch.from_numpy(local['label'][local_from_train])
    with torch.no_grad():
        z=net.context(*end)
        net.center.copy_(z.mean(0)); net.scale.copy_(z.std(0,unbiased=False).clamp_min(.08))
    opt=torch.optim.AdamW(net.net.parameters(),lr=.002,weight_decay=.12)
    for _ in range(STEPS):
        loss=(F.cross_entropy(net(*end)[:,:3],y,reduction='none')*weights).sum()/weights.sum()
        if aux:
            predicted=net(*samples)[:,3]
            loss=loss+.42*F.binary_cross_entropy_with_logits(predicted,dy,pos_weight=torch.tensor(2.0))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    assert all(int(v['step'])==STEPS for v in opt.state.values())
    return net


def main(args):
    identity()
    torch.set_num_threads(1)
    path=args.base/'include_current.ts'
    checkpoint=sha256(path)
    base_plan=read(args.base/'plan.json')
    assert checkpoint==read(args.base/'verification.json')['models']['include_current']['checkpoint_sha256']
    assert read(args.holds/'verification.json')['training_only']
    registry={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    protected=set(base_plan['protected_never_gradient'])|set(SCREEN)|set(read(PROTOCOL)['development_roots'])
    protected.update(s for p in registry for s in read(REGISTRY/p)['seeds'])
    assert set(SCREEN).issubset(EXPOSED_NON_FINAL_SEEDS)
    parent=torch.jit.load(str(path)).eval()
    joined=pairs(args.branches,checkpoint,True)+pairs(args.first,checkpoint)+pairs(args.regressions,checkpoint,regression=True)+pairs(args.onset,checkpoint)
    assert len(joined)==len({r[:3] for r in joined})
    seed,index,option,x,y=map(np.asarray,zip(*joined))
    p,base,action,margin=encode(parent,x,option)
    assert (margin>-9999).all() and set(seed).isdisjoint(protected)
    terminal={'x':x,'base':base,'action':action,'margin':margin,'label':y,'seed':seed,'option':option,'index':index}
    with torch.inference_mode():
        top=(parent.option_logits(torch.from_numpy(x),torch.from_numpy(p))[0][:,1::2].topk(3).indices.numpy()*2+1)
    no_top3=~(top==option[:,None]).any(1)

    actual=read(args.holds/'verification.json'); data=args.holds/'hold_safety_targets.npz'
    assert sha256(data)==actual['data_sha256']
    with np.load(data,allow_pickle=False) as z:
        hx,hs,ho,hy=(z[k] for k in ('features','seed','fixed_option','preference32f'))
    _,b,a,m=encode(parent,hx,ho)
    use=m>-9999
    assert (a==b).all() and set(hs).isdisjoint(protected) and (hy[use]>0).any()
    local={'x':hx[use],'base':b[use],'action':a[use],'margin':m[use],'seed':hs[use],'label':(hy[use]>0).astype(np.float32)}
    roots=sorted(set(seed))
    splits=[np.isin(seed,roots[i::FOLDS]) for i in range(FOLDS)]
    assert all(test.any() for test in splits)
    fitted=set(base_plan['fitted_roots'])|set(seed)|set(hs)
    assert fitted.isdisjoint(protected)
    out=args.out
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    source=(args.branches,args.first,args.regressions,args.onset,args.holds)
    save_json(out/'plan.json',{'training_only':True,'fitted_roots':sorted(map(int,fitted)),'protected_never_gradient':sorted(protected),
              'locked_screen_seeds':SCREEN,'registered_final_panels':registry,'parent_sha256':checkpoint,'Phi_sha256':sha256(REFERENCE),
              'source_sha256':sha256(__file__),'sources':{str(p):sha256(p/'verification.json') for p in source},
              'whole_terminal_fold_roots':[sorted(set(seed[test].tolist())) for test in splits],
              'scope':'same terminal supervision and rerank all legal moves; short auxiliary predicts whether fixed eight frames with Phi continuation avoids fatal state by frame32'})
    changed=y!=1
    models={}
    for name,aux in (('terminal',False),('measured',True)):
        predictions=np.zeros((len(y),3),np.float32)
        for test in splits:
            net=train(terminal,local,~test,aux)
            with torch.inference_mode():
                predictions[test]=net(*(torch.from_numpy(terminal[k][test]) for k in ('x','base','action','margin')))[:,:3].softmax(-1).numpy()
        net=train(terminal,local,np.ones(len(y),bool),aux)
        policy=FixedEndingPolicy(parent,net).eval()
        export=checked_export(policy,out,name,x,p)
        sep=predictions[:,2]-1.5*predictions[:,0]
        stats={'checkpoint_sha256':sha256(export),'actual_gradient_updates':(FOLDS+1)*STEPS,
               'held_direction_correct':int((np.sign(sep[changed])==y[changed]-1).sum()),
               'held_harms_below_zero':int((sep[y==0]<0).sum()),'held_rescues_above_zero':int((sep[y==2]>0).sum())}
        models[name]=stats
        np.save(out/f'{name}_held.npy',predictions)
        print(name,stats,flush=True)
    assert registry=={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    np.savez_compressed(out/'terminal_targets.npz',**terminal)
    save_json(out/'verification.json',{'training_only':True,'frozen_Phi':True,'actual_gradient_updates':UPDATES,
        'actual_terminal_labels':len(y),'changed_terminal_labels':int(changed.sum()),'rescues':int((y==2).sum()),'harms':int((y==0).sum()),
        'rescues_outside_parent_top3':int((no_top3&(y==2)).sum()),
        'actual_fixed_terminal_labels':int((action==base).sum()),'short_auxiliary_labels':int(use.sum()),
        'short_auxiliary_positives':int((local['label']>0).sum()),'data_sha256':sha256(out/'terminal_targets.npz'),'models':models})


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','branches','first','regressions','onset','holds','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
