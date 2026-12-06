"""Fit the effect of each state-3 move with optional online progress and history."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1660_repeat_audio_registry_audit import EXPECTED_PANEL
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1738_stage5_state3_targets import outcome
from tools.rl.v1741_stage5_state3_capture import AGES
from tools.rl.v1743_stage5_state3_fit import evaluate_first
from tools.rl.v1754_state3_movement_sweep import SCREEN
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import EXPOSED_NON_FINAL_SEEDS
from touhou_rl.v400.teacher.motion import MOVES

HISTORY = 8
STEPS = 800
ACTIONS = (0,*range(1,37,2))
MARGINS = (.025,.075,.125,.20,.30,.45,.60)
PROBE_MARGIN = .125


class ContextPolicy(nn.Module):
    def __init__(self, use_context: bool):
        super().__init__()
        self.input_features = 576
        self.option_count = 37
        self.commitment_steps = 4
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.stage5_state3_ages = list(AGES)
        self.state3_history_steps = HISTORY
        self.use_context = use_context
        self.margin = .125
        self.reference = torch.jit.load(str(REFERENCE),map_location='cpu').eval()
        for p in self.reference.parameters():
            p.requires_grad_(False)
        self.register_buffer('movement',torch.tensor([[x,y,float(focus)] for focus in range(2) for x,y in MOVES],dtype=torch.float32))
        self.network = nn.Sequential(nn.Linear(27,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,3))

    def values(self,x,prior,age,elapsed,previous):
        n = len(x)
        geometry = x[:,339:393].reshape(-1,18,3)
        delta = (geometry-previous[:,339:393].reshape(-1,18,3)).clamp(-2.,2.)
        risk = (prior.reshape(-1,18,4).amax(-1)-prior.amax(-1,keepdim=True)).clamp(-8.,0.)/4.
        clock = ((age.to(x.dtype)-105.)/20.).clamp(-2.,2.)
        progress = (elapsed.to(x.dtype)/12000.).clamp(0.,2.)
        phase = x[:,394:490].reshape(-1,4,24)
        boss = ((phase[:,:,0]>.5)&(phase[:,:,1]>.5)).to(x.dtype)
        interpreter = (phase[:,:,5:9]*boss[:,:,None]).sum(1).clamp(-2.,2.)
        course = torch.cat((progress[:,None],(x[:,:2]-previous[:,:2]).clamp(-2.,2.),interpreter),dim=-1)
        if not self.use_context:
            course = torch.zeros_like(course)
            delta = torch.zeros_like(delta)
        tail = torch.cat((geometry,delta,self.movement[None,:,:].expand(n,-1,-1),risk[:,:,None]),dim=-1)
        chosen = (prior.argmax(-1)//4)[:,None,None].expand(-1,1,10)
        defer = tail.gather(1,chosen)
        features = torch.cat((defer,tail),dim=1)
        defer_flag = torch.zeros_like(features[:,:,:1])
        defer_flag[:,0,:] = 1.
        context = torch.cat((x[:,:8],clock[:,None],course),dim=-1)
        return self.network(torch.cat((context[:,None,:].expand(-1,19,-1),features,defer_flag),dim=-1))

    def ranking(self,x,prior,age,elapsed,previous):
        prob = self.values(x,prior,age,elapsed,previous)[:,:,0].sigmoid()
        advantages = prob[:,1:]-prob[:,:1]
        moves = torch.stack((advantages,torch.full_like(advantages,-1.e4)),dim=-1).flatten(1)
        return torch.cat((torch.zeros_like(prob[:,:1]),moves),dim=-1)

    @torch.jit.export
    def state3_context_logits(self,x,prior,age: int,elapsed: int,previous):
        scores = self.ranking(x.unsqueeze(0),prior.unsqueeze(0),x.new_full((1,),age),
                              x.new_full((1,),elapsed),previous.unsqueeze(0))[0]
        return torch.cat((scores[:1],scores[1:]-self.margin)),scores[0]

    @torch.jit.export
    def option_logits(self,x,prior):
        defer = torch.zeros_like(prior[..., :1])
        return torch.cat((defer,torch.full_like(prior[...,1:37],-1.e4)),dim=-1),defer.squeeze(-1)

    def forward(self,x):
        return self.option_logits(x,self.reference(x[..., :522])[0])


def read_table(path,hash_value):
    assert sha256(path)==hash_value
    with np.load(path,allow_pickle=False) as q:
        return {k:q[k].copy() for k in q.files}


def source_histories(cohorts,data,queries):
    tables = (data,queries)
    roots = set(data['seed'].tolist())
    visited = set()
    for table in tables:
        table['elapsed'] = np.full(len(table['seed']),-1,np.int64)
        table['previous'] = np.empty_like(table['features'])
    for cohort in cohorts:
        proof = read(cohort/'verification.json')
        assert proof['training_only'] and proof['all_actions_are_frozen_reference']
        for row in proof['rows']:
            seed=row['seed']
            if seed not in roots:
                continue
            assert seed not in visited
            visited.add(seed)
            source = Path(row['source'])
            assert sha256(source/'episode.json')==row['record_sha256']
            assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
            with np.load(source/'trajectory.npz',allow_pickle=False) as q:
                x,stage,actions = (q[k] for k in ('features','stage','action'))
                start = int(np.flatnonzero(stage==5)[0])
                for table in tables:
                    mask = table['seed']==seed
                    at = table['index'][mask]
                    assert np.array_equal(table['features'][mask],x[at]) and (stage[at]==5).all()
                    assert np.array_equal(table['prior'][mask].argmax(-1),actions[at])
                    table['elapsed'][mask] = at-start
                    table['previous'][mask] = x[np.maximum(at-HISTORY,start)]
    assert visited==roots and all((t['elapsed']>=0).all() for t in tables)


def complete_labels(args,data,queries):
    base = read(args.base/'plan.json')
    proofs = {}
    for name,checksum in base['raw_source_proofs'].items():
        folder = Path(name)
        assert sha256(folder/'verification.json')==checksum
        if (folder/'terminal_targets.npz').is_file():
            for source,h in read(folder/'plan.json')['evidence'].items():
                proofs[Path(source)] = h
        else:
            proofs[folder] = checksum
    if args.sweep:
        proofs[args.sweep] = sha256(args.sweep/'verification.json')
    stored = {(int(s),int(i)):j for j,(s,i) in enumerate(zip(data['seed'],data['index']))}
    qindex = {(int(s),int(i)):j for j,(s,i) in enumerate(zip(queries['seed'],queries['index']))}
    resources = np.full((*data['outcomes'].shape,2),np.nan,np.float32)
    shortened = []
    expanded = 0
    for folder,checksum in proofs.items():
        file = folder/'verification.json'
        assert sha256(file)==checksum
        label = read(file)
        assert label['training_only']
        groups = label['rows'] if 'rows' in label else [label]
        for group in groups:
            seed,index = group['seed'],group['source_index']
            j = stored[seed,index]
            prior = int(data['prior'][j].argmax())
            for arm in group['arms']:
                option,win,_ = outcome(arm,seed,index,prior)
                before = data['outcomes'][j,option]
                if before<0 and folder != args.sweep:
                    continue  # Previously excluded incomplete eight-frame holds.
                if before<0:
                    with np.load(Path(arm['source'])/'trajectory.npz',allow_pickle=False) as q:
                        x = q['features'][:4]
                        if len(x)!=4 or not ((x[:,3]==0)&(x[:,165]>.5)&(x[:,11]>.5)&(x[:,8]<.5)).all():
                            shortened.append((seed,index,option))
                            continue
                    data['outcomes'][j,option] = int(win)
                    queries['outcomes'][qindex[seed,index],option] = int(win)
                    expanded += 1
                else:
                    assert before==int(win)
                entry = arm['entry6B']
                if entry:
                    levels = [entry['lives_remaining'],entry['bombs_remaining']]
                    if np.isfinite(resources[j,option]).all():
                        assert np.array_equal(resources[j,option],levels)
                    resources[j,option] = levels
    data['resources'] = resources
    return expanded,shortened,proofs


def model_inputs(table,mask,device='cpu'):
    return tuple(torch.as_tensor(table[key][mask],device=device) for key in
                 ('features','prior','age_decisions','elapsed','previous'))


def fit(data,mask,context):
    torch.manual_seed(1755)
    model = ContextPolicy(context).eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    inputs = model_inputs(data,mask,device)
    y = torch.from_numpy(data['outcomes'][mask][:,ACTIONS]).to(device)
    levels = torch.from_numpy(data['resources'][mask][:,ACTIONS]).to(device)
    known = y>=0
    targets = y.clamp(min=0).float()
    finite = torch.isfinite(levels).all(-1)
    levels = torch.nan_to_num(levels)/4.
    pairs = (y[:,:,None]==1)&(y[:,None,:]==0)
    optimizer = torch.optim.AdamW(model.network.parameters(),lr=.0015,weight_decay=.04)
    gen = torch.Generator(device=device).manual_seed(1755)
    for _ in range(STEPS):
        i = torch.randint(len(y),(min(24,len(y)),),generator=gen,device=device)
        v = model.values(*(x[i] for x in inputs))
        logits = v[:,:,0]
        ce = F.binary_cross_entropy_with_logits(logits,targets[i],reduction='none')
        ordinal = F.softplus(1.-(logits[:,:,None]-logits[:,None,:]))
        auxiliary = (v[:,:,1:]-levels[i]).square().mean(-1)
        loss = ((ce*known[i]).sum()/known[i].sum()
                +.6*(ordinal*pairs[i]).sum()/pairs[i].sum().clamp(min=1)
                +.20*(auxiliary*finite[i]).sum()/finite[i].sum().clamp(min=1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.network.parameters(),2.)
        optimizer.step()
    assert optimizer.state and all(int(v['step'])==STEPS for v in optimizer.state.values())
    return model.cpu()


def chosen_probes(pred,queries,margin=PROBE_MARGIN):
    scores=pred.copy()
    scores[:,1:] -= margin
    option=scores.argmax(-1)
    active=np.flatnonzero(option>0)
    _,first=np.unique(queries['seed'][active],return_index=True)
    return [{'seed':int(queries['seed'][i]),'index':int(queries['index'][i]),'age':int(queries['age_decisions'][i]),
             'option':int(option[i]),'true_label':int(queries['outcomes'][i,option[i]]),
             'Phi_clear':bool(queries['outcomes'][i,0]),'predicted_delta':float(pred[i,option[i]])}
            for i in active[first]]


def main(args):
    identity()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    plan = read(args.base/'plan.json')
    proof = read(args.base/'verification.json')
    assert proof['training_only'] and proof['frozen_Phi'] and plan['Phi_sha256']==sha256(REFERENCE)
    panel=registry()
    assert panel==plan['registered_final_panels']=={'panel-000.json':EXPECTED_PANEL}
    protected=set(plan['protected_never_gradient'])|set(SCREEN)|set(read(PROTOCOL)['development_roots'])
    assert set(SCREEN).issubset(EXPOSED_NON_FINAL_SEEDS)
    data=read_table(args.base/'training_targets.npz',proof['training_targets_sha256'])
    queries=read_table(args.base/'clock_calibration.npz',proof['clock_calibration_sha256'])
    roots=sorted(set(data['seed'].tolist()))
    assert set(roots).isdisjoint(protected) and roots==plan['fitted_roots']
    expanded,shortened,branch_proofs=complete_labels(args,data,queries)
    source_histories(args.cohorts,data,queries)
    out=args.out
    out.mkdir(exist_ok=False)
    sources = (Path(__file__),ROOT/'tools/rl/v1352_temporal_option_campaigns.py',ROOT/'tools/rl/v1349_temporal_option_audit.py')
    for p in sources:
        shutil.copy2(p,out/p.name)
    save_json(out/'plan.json',{'training_only':True,'Phi_sha256':sha256(REFERENCE),'state3_ages':AGES,'history_steps':HISTORY,
        'all_18_same_shoot_movements':True,'fitted_roots':roots,'protected_never_gradient':sorted(protected),
        'locked_screen_seeds':SCREEN,'registered_final_panels':panel,'base_fit_sha256':sha256(args.base/'verification.json'),
        'branch_proofs':{str(p):h for p,h in branch_proofs.items()},
        'cohort_proofs':{str(p):sha256(p/'verification.json') for p in args.cohorts},
        'source_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for p in sources},
        'whole_seed_folds':[roots[i::3] for i in range(3)],'incomplete_new_holds_excluded':shortened,
        'screen_rule':'at least one held-seed known rescue with zero known regressions and at most one unmeasured first action'})
    np.savez_compressed(out/'training_targets.npz',**data)
    np.savez_compressed(out/'clock_calibration.npz',**queries)
    models={}
    for name,context in (('observed',False),('timed',True)):
        scores=np.empty_like(queries['outcomes'],dtype=np.float32)
        for i in range(3):
            train_mask=~np.isin(data['seed'],roots[i::3])
            test_mask=np.isin(queries['seed'],roots[i::3])
            fold=fit(data,train_mask,context)
            with torch.inference_mode():
                scores[test_mask]=fold.ranking(*model_inputs(queries,test_mask)).numpy()
        measures=[evaluate_first(scores,queries,m) for m in MARGINS]
        best=max(measures,key=lambda d:(d['rescues']-1.5*d['regressions']-.6*d['unmeasured'],d['rescues'],d['margin']))
        eligible=best['rescues']>0 and best['regressions']==0 and best['unmeasured']<=1
        model=fit(data,np.ones(len(data['seed']),bool),context)
        model.margin=best['margin']
        path=out/f'{name}.ts'
        torch.jit.script(model).save(str(path))
        restored=torch.jit.load(str(path)).eval()
        with torch.inference_mode():
            for i in range(len(data['seed'])):
                x,p,age,elapsed,previous=model_inputs(data,i)
                assert torch.equal(model.state3_context_logits(x,p,int(age),int(elapsed),previous)[0],
                                   restored.state3_context_logits(x,p,int(age),int(elapsed),previous)[0])
        score_path=out/f'{name}_out_of_fold.npy'
        np.save(score_path,scores)
        models[name]={'checkpoint_sha256':sha256(path),'actual_gradient_updates':4*STEPS,'uses_progress_and_history':context,
                      'chosen_margin':best,'all_margins':measures,'qualified_for_fresh_screen':eligible,
                      'out_of_fold_scores_sha256':sha256(score_path),'probes_at_fixed_margin':chosen_probes(scores,queries)}
        print('state-3 context fit',name,best,eligible,flush=True)
    assert registry()==panel
    result={'training_only':True,'frozen_Phi':True,'actual_gradient_updates':sum(r['actual_gradient_updates'] for r in models.values()),
        'actual_origins':len(data['seed']),'actual_ending_labels':int((data['outcomes']>=0).sum()),
        'actual_recovered_additional_action_labels':expanded,'actual_resource_labels':int(np.isfinite(data['resources']).all(-1).sum()),
        'actual_online_queries':len(queries['seed']),'models':models,
        'training_targets_sha256':sha256(out/'training_targets.npz'),'clock_calibration_sha256':sha256(out/'clock_calibration.npz')}
    save_json(out/'verification.json',result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--cohorts',type=Path,nargs=2,required=True)
    p.add_argument('--sweep',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
