"""Share features between two measured continuations while keeping their targets distinct."""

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
from tools.rl.v1541_west8_trigger_endings import REFERENCE
from tools.rl.v1562_stage5_formal_development import REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import TerminalReturnGate, read
from tools.rl.v1651_repeated_early_option_fit import anchors, checked_export
from tools.rl.v1666_repeat_resource_gate_fit import ResourceVetoPolicy, measured, metrics
from touhou_rl.training_arena.logic import sha256

STEPS = 600


class ContinuationOutcome(nn.Module):
    def __init__(self):
        super().__init__()
        self.geometry = TerminalReturnGate(False).requires_grad_(False)
        self.register_buffer('center', torch.zeros(28))
        self.register_buffer('scale', torch.ones(28))
        self.net = nn.Sequential(nn.Linear(28, 16), nn.Tanh(), nn.Linear(16, 6))

    def all_continuations(self, x, prior, alternative):
        before = self.geometry.context(x, prior, prior)
        after = self.geometry.context(x, prior, alternative)
        baseline = self.net(((before-self.center)/self.scale).clamp(-4., 4.))
        prediction = self.net(((after-self.center)/self.scale).clamp(-4., 4.))
        return torch.tanh(prediction-baseline).unflatten(-1, (2,3))

    def forward(self, x, prior, alternative):
        return self.all_continuations(x, prior, alternative)[...,1,:]


def phi_labels(folder, phi, protection):
    file = folder/'phi_ending_targets.npz'
    row = read(folder/'verification.json')
    assert row['training_only'] and sha256(file) == row['dataset_sha256']
    with np.load(file, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    assert set(d['seed']).isdisjoint(protection)
    x, base, alt = d['features'], d['prior'], d['action']
    assert np.array_equal(canonical_prior(phi,x).argmax(-1),base)
    r, b = d['option_entry_6B'], d['phi_entry_6B']
    target = np.column_stack((d['ending']-d['phi'], (r[:,1:]-b[:,1:])/3.)).clip(-1.,1.).astype(np.float32)
    allow = (alt != base) & (alt % 2 == 0) & (alt // 2 % 2 == base // 2 % 2) & (x[:,3] == 0) & (x[:,8] > .5)
    return {key: val[allow] for key,val in {'x':x,'prior':base,'physical':alt,'root':d['seed'],
        'target':target,'resource_valid':(r[:,0] == 1)&(b[:,0] == 1)}.items()}


def train(legacy, student, mask_legacy, mask_student, resource):
    keys = ('x','prior','physical','target')
    x,b,a,y = [torch.from_numpy(np.concatenate((legacy[key][mask_legacy], student[key][mask_student]))) for key in keys]
    t = np.r_[np.zeros(mask_legacy.sum(), dtype=np.int64),np.ones(mask_student.sum(), dtype=np.int64)]
    roots = np.r_[legacy['root'][mask_legacy],student['root'][mask_student]]
    weights = Counter(zip(t,roots))
    weight = np.asarray([1./weights[key] for key in zip(t,roots)], dtype=np.float32)
    for regime in (0,1):
        weight[t==regime] /= weight[t==regime].sum()
    weight = torch.from_numpy(weight/2.)
    fitted_regime=torch.from_numpy(t)
    use_resources=torch.from_numpy(np.r_[legacy['resource_valid'][mask_legacy],np.ones(mask_student.sum(),dtype=bool)])
    torch.manual_seed(1670)
    net=ContinuationOutcome().eval()
    with torch.no_grad():
        z=torch.cat((net.geometry.context(x,b,a),net.geometry.context(x,b,b)))
        net.center.copy_(z.mean(0)); net.scale.copy_(z.std(0).clamp_min(.08))
    opt=torch.optim.AdamW(net.net.parameters(),lr=.002,weight_decay=.12)
    index=torch.arange(len(t))
    for _ in range(STEPS):
        raw=net.all_continuations(x,b,a)[index,fitted_regime]
        end=F.smooth_l1_loss(raw[:,0],y[:,0],beta=.4,reduction='none')
        end=end*torch.where(y[:,0]<0,1.6,1.)
        if resource:
            supply=F.smooth_l1_loss(raw[:,1:],y[:,1:],beta=.35,reduction='none')
            end=end+use_resources*(.55*supply[:,0]+.25*supply[:,1])
        loss=(weight*end).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert all(int(counter['step'])==STEPS for counter in opt.state.values())
    return net


def main(args):
    torch.set_num_threads(1)
    protected=set(read(args.prior/'plan.json')['protected_never_gradient']) | set(read(args.phi/'plan.json')['excluded_roots'])
    registry={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    protected.update(s for p in REGISTRY.glob('panel-*.json') for s in read(p)['seeds'])
    parent=args.parent/'terminal.ts'
    assert sha256(parent)==read(args.prior/'plan.json')['parent_sha256']==read(args.labels/'plan.json')['parent_sha256']
    phi=torch.jit.load(str(REFERENCE)).eval()
    legacy=phi_labels(args.phi,phi,protected)
    student,_=measured(args.labels,phi,protected)
    root_order=sorted(set(student['root']))
    splits=[root_order[i::4] for i in range(4)]
    fitted_roots=set(read(args.parent/'plan.json')['fitted_seeds'])|set(legacy['root'])|set(student['root'])
    assert protected.isdisjoint(fitted_roots)
    winner,anchor_roots,_,anchor_proofs=anchors(args.cohorts,protected)
    winner_priors=canonical_prior(phi,winner)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,args.out/Path(__file__).name)
    save_json(args.out/'plan.json',{'training_only':True,'fitted_roots':sorted(map(int,fitted_roots|set(anchor_roots))),
        'protected_never_gradient':sorted(protected),'matched_seed_splits':[[int(s) for s in fold] for fold in splits],
        'input_proofs':{str(d):sha256(d/'verification.json') for d in (args.phi,args.labels,args.prior)},
        'anchor_sources':anchor_proofs,'parent_sha256':sha256(parent),'Phi_sha256':sha256(REFERENCE),
        'deploy_continuation':'use parent continuation score; regimens share inputs and hidden features, but final/6B targets have separate outputs',
        'steps_per_fit':STEPS,'source_sha256':sha256(__file__)})
    outcomes={}
    for name,resource in (('ending',False),('resource',True)):
        target=student['target']
        prediction=np.zeros_like(target)
        for hold in splits:
            test=np.isin(student['root'],hold)
            eligible=~np.isin(legacy['root'],hold)
            prediction[test]=metrics(train(legacy,student,eligible,~test,resource),student,test)
        final=train(legacy,student,np.ones(len(legacy['root']),bool),np.ones(len(student['root']),bool),resource)
        candidate=ResourceVetoPolicy(parent,final,0.).eval()
        with torch.inference_mode():
            x,p=torch.from_numpy(winner),torch.from_numpy(winner_priors)
            base,physical,proposal=candidate.proposal(x,p)
            scores=final(x,base,physical)[:,0][proposal>0].numpy()
        candidate.veto_margin=float(max(.04,np.quantile(scores,.97))) if len(scores) else .04
        file=checked_export(candidate,args.out,name,winner,winner_priors)
        changed=target[:,0]!=0.
        row={'actual_updates':5*STEPS,'checkpoint_sha256':sha256(file),'veto_margin':candidate.veto_margin,
            'root_held_end_sign_matches':int((np.sign(prediction[changed,0])==np.sign(target[changed,0])).sum()),
            'root_held_mean_absolute_error':np.abs(prediction-target).mean(0).tolist(),
            'root_held_predictions':prediction.tolist()}
        outcomes[name]=row
        print(name,{k:v for k,v in row.items() if k!='root_held_predictions'},flush=True)
    assert registry=={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    save_json(args.out/'verification.json',{'training_only':True,'frozen_Phi':True,'actual_gradient_updates':2*5*STEPS,
        'legacy_measured_arms':len(legacy['root']),'repeated_measured_arms':len(student['root']),
        'repeated_changed_outcome_arms':int((student['target'][:,0]!=0.).sum()),'models':outcomes})


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('parent','prior','labels','phi','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--cohorts',nargs=2,type=Path,required=True)
    args=parser.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
