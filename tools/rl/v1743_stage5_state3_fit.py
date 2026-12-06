"""Train and export matched stage-five state-3 timing and observation-only policies."""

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
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1660_repeat_audio_registry_audit import EXPECTED_PANEL
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1738_stage5_state3_targets import load_origin, outcome
from tools.rl.v1741_stage5_state3_capture import AGES, SCREEN
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import EXPOSED_NON_FINAL_SEEDS
from touhou_rl.v400.teacher.motion import MOVES

STEPS = 700
MARGINS = (.10,.22,.34,.50,.70)


class State3Policy(nn.Module):
    def __init__(self, use_age: bool):
        super().__init__()
        self.input_features = 576
        self.option_count = 37
        self.commitment_steps = 4
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.stage5_state3_ages = list(AGES)
        self.use_age = use_age
        self.margin = .22
        self.reference = torch.jit.load(str(REFERENCE),map_location='cpu').eval()
        for p in self.reference.parameters():
            p.requires_grad_(False)
        self.register_buffer('moves',torch.tensor([[x,y,float(focus)] for focus in range(2) for x,y in MOVES],dtype=torch.float32))
        self.register_buffer('move_ids',torch.arange(18))
        self.score = nn.Sequential(nn.Linear(17,24),nn.Tanh(),nn.Linear(24,12),nn.Tanh(),nn.Linear(12,1))

    def candidate_moves(self,x,prior):
        geometry = x[:,339:393].reshape(-1,18,3)[:,:,0]
        prior_move = prior.argmax(-1)//4
        keep = (self.move_ids[None,:] == prior_move[:,None])|(self.move_ids[None,:]==14)
        alternate = geometry.masked_fill(keep,-1.e6).argmax(-1)
        return keep|(self.move_ids[None,:]==alternate[:,None])

    def scores(self,x,prior,age):
        geometry = x[:,339:393].reshape(-1,18,3)
        prior_by_move = prior.reshape(-1,18,4).amax(-1)
        prior_distance = (prior_by_move-prior_by_move.amax(-1,keepdim=True)).clamp(-8.,0.)/4.
        actual = (self.move_ids[None,:]==prior.argmax(-1)[:,None]//4).to(x.dtype)
        clock = ((age.to(x.dtype)-105.)/20.).clamp(-2.,2.)
        if not self.use_age:
            clock = torch.zeros_like(clock)
        context = torch.cat((x[:,:8],clock[:,None]),dim=-1)
        context = context[:,None,:].expand(-1,18,-1)
        motion = self.moves[None,:,:].expand(len(x),-1,-1)
        features = torch.cat((context,motion,geometry,prior_distance[:,:,None],actual[:,:,None]),dim=-1)
        values = self.score(features).squeeze(-1)
        candidate = self.candidate_moves(x,prior)
        values = values.masked_fill(~candidate,-1.e4)
        both = torch.stack((values,torch.full_like(values,-1.e4)),dim=-1).flatten(1)
        return torch.cat((torch.zeros_like(values[:,:1]),both),dim=-1)

    @torch.jit.export
    def option_logits(self,x,prior):
        defer = torch.zeros_like(prior[..., :1])
        return torch.cat((defer,torch.full_like(prior[...,1:37],-1.e4)),dim=-1),defer.squeeze(-1)

    @torch.jit.export
    def state3_logits(self,x,prior,age: int):
        scores = self.scores(x.unsqueeze(0),prior.unsqueeze(0),x.new_full((1,),age))[0]
        logits = torch.cat((scores[:1],scores[1:]-self.margin))
        return logits,scores[0]

    def forward(self,x):
        return self.option_logits(x,self.reference(x[..., :522])[0])


def measured(base,captures):
    file = base/'terminal_targets.npz'
    proof = read(base/'verification.json')
    assert proof['training_only'] and sha256(file)==proof['dataset_sha256']
    assert read(base/'plan.json')['Phi_sha256']==sha256(REFERENCE)
    with np.load(file,allow_pickle=False) as d:
        block = {k:d[k].copy() for k in ('features','outcomes','seed','index','age_decisions')}
    captured = {k:[] for k in block}
    shortened = []
    for capture in captures or ():
        proof = read(capture/'verification.json')
        plan = read(capture/'plan.json')
        assert proof['training_only'] and plan['training_only'] and len(proof['rows'])==proof['actual_origins']
        assert plan['Phi_sha256']==sha256(REFERENCE)
        for row in proof['rows']:
            seed,index = row['seed'],row['source_index']
            x,prior,age,_ = load_origin(row['arms'],index,seed)
            assert age==row['age_decisions'] and age in AGES
            scores = np.full(37,-1,np.int8)
            for arm in row['arms']:
                option,clear,_ = outcome(arm,seed,index,prior)
                assert scores[option]<0
                if option:
                    folder = Path(arm['source'])
                    episode = read(folder/'episode.json')
                    with np.load(folder/'trajectory.npz',allow_pickle=False) as trace:
                        states = trace['features'][:4]
                        valid = (trace['stage'][:4]==5)&(states[:,11]>.5)&(states[:,8]<.5)&(states[:,3]==0)
                        if len(states)!=4 or not valid.all():
                            shortened.append((seed,index,option))
                            continue
                        assert (trace['action'][:4]==episode['forced_action']).all()
                scores[option] = int(clear)
            assert scores[0]==int(row['Phi_clear'])
            for key,value in zip(captured,(x,scores,seed,index,age)):
                captured[key].append(value)
    if not captured['seed']:
        return block,shortened
    return {k:np.concatenate((v,np.stack(captured[k]))) for k,v in block.items()},shortened


def train(data,mask,use_age):
    torch.manual_seed(1743)
    model = State3Policy(use_age).eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    chosen = np.flatnonzero(mask)
    rows,cols = np.where(data['outcomes'][chosen,1:]>=0)
    moves = torch.tensor(cols+1,dtype=torch.int64,device=device)
    obs,p,clock = (torch.from_numpy(data[k][chosen[rows]]).to(device) for k in ('features','prior','age_decisions'))
    baseline = data.get('wait_outcome',data['outcomes'][:,0])
    y = data['outcomes'][chosen[rows],cols+1]-baseline[chosen[rows]]
    target = torch.from_numpy(y.astype(np.float32)).to(device)
    importance = torch.where(target==0,1.,2.)
    opt = torch.optim.AdamW(model.score.parameters(),lr=.001,weight_decay=.025)
    gen = torch.Generator(device=device).manual_seed(1743)
    for _ in range(STEPS):
        i = torch.randint(len(obs),(min(96,len(obs)),),generator=gen,device=device)
        score = model.scores(obs[i],p[i],clock[i]).gather(1,moves[i,None]).flatten()
        # Only paired and measured terminal outcomes provide action labels.
        loss = (F.smooth_l1_loss(score,target[i],reduction='none',beta=.25)*importance[i]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.score.parameters(),2.)
        opt.step()
    assert opt.state and all(int(item['step'])==STEPS for item in opt.state.values())
    return model.cpu()


def predict(model,data,mask):
    with torch.inference_mode():
        return model.scores(*(torch.from_numpy(data[k][mask]) for k in ('features','prior','age_decisions'))).numpy()


def evaluate(scores, outcomes, margin):
    deployed = scores.copy()
    deployed[:,1:] -= margin
    choices = deployed.argmax(-1)
    known = outcomes[np.arange(len(choices)),choices]
    baseline = outcomes[:,0]
    return {'margin':margin,'interventions':int((choices>0).sum()),'unmeasured':int((known<0).sum()),
            'rescues':int(((known==1)&(baseline==0)).sum()),'regressions':int(((known==0)&(baseline==1)).sum())}


def chronological_queries(cohorts, data, phi):
    labels = {(int(seed),int(index)): outcome
              for seed,index,outcome in zip(data['seed'],data['index'],data['outcomes'])}
    roots = set(data['seed'].tolist())
    queries = {}
    files = {}
    for folder in cohorts:
        path = folder/'verification.json'
        proof = read(path)
        assert proof['training_only'] and proof['all_actions_are_frozen_reference']
        files[str(path)] = sha256(path)
        for row in proof['rows']:
            seed = row['seed']
            if seed not in roots:
                continue
            assert seed not in queries and row['all_physical_actions_equal_reference']
            source = Path(row['source'])
            assert sha256(source/'episode.json') == row['record_sha256']
            assert sha256(source/'trajectory.npz') == row['trajectory_sha256']
            with np.load(source/'trajectory.npz',allow_pickle=False) as q:
                x,stage = q['features'],q['stage']
                scope = (stage==5)&(x[:,11]>.5)&(x[:,8]<.5)&(x[:,3]==0)
                begins = np.flatnonzero(scope&~np.r_[False,scope[:-1]])
                ends = np.flatnonzero(scope&~np.r_[scope[1:],False])
                observed = []
                for clock in AGES:
                    eligible = begins[ends-begins>=clock]
                    if len(eligible):
                        index = int(eligible[0]+clock)
                        matched = labels.get((seed,index))
                        if matched is None:
                            matched = np.full(37,-1,np.int8)
                            matched[0] = int(row['normal_cleared'])
                        assert bool(matched[0])==row['normal_cleared']
                        observed.append((index,clock,x[index].copy(),matched))
                queries[seed] = sorted(observed,key=lambda r:r[0])
    assert set(queries)==roots
    values = [(seed,*row) for seed in sorted(queries) for row in queries[seed]]
    entries = {key:np.stack(series)
               for key,series in zip(('seed','index','age_decisions','features','outcomes'),zip(*values))}
    entries['prior'] = canonical_prior(phi,entries['features'])
    return entries,files


def evaluate_first(scores,queries,margin):
    deployed = scores.copy()
    deployed[:,1:] -= margin
    actions = deployed.argmax(-1)
    selected = np.flatnonzero(actions>0)
    _,first = np.unique(queries['seed'][selected],return_index=True)
    first = selected[first]
    outcomes = queries['outcomes']
    selected_outcomes = outcomes[first,actions[first]]
    baseline = outcomes[first,0]
    return {'margin':margin,'interventions':len(first),'unmeasured':int((selected_outcomes<0).sum()),
            'rescues':int(((selected_outcomes==1)&(baseline==0)).sum()),
            'regressions':int(((selected_outcomes==0)&(baseline==1)).sum())}


def wait_outcomes(data,queries):
    result = data['outcomes'][:,0].copy()
    matches = set(zip(queries['seed'].tolist(),queries['index'].tolist()))
    for i,(seed,index) in enumerate(zip(data['seed'],data['index'])):
        if (int(seed),int(index)) in matches:
            later = (queries['seed']==seed)&(queries['index']>index)
            # Deferring follows the original Phi prefix. A later measured
            # success is attainable after deferring at this earlier clock.
            if (queries['outcomes'][later,1:]==1).any():
                result[i] = 1
    return result


def main(args):
    identity()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    plan = read(args.protection/'plan.json')
    panel = registry()
    assert panel==plan['registered_final_panels']=={'panel-000.json':EXPECTED_PANEL}
    protected = set(plan['protected_never_gradient'])|set(SCREEN)|set(read(PROTOCOL)['development_roots'])
    assert set(SCREEN).issubset(EXPOSED_NON_FINAL_SEEDS)
    data,shortened = measured(args.base,args.capture)
    phi = torch.jit.load(str(REFERENCE)).eval()
    data['prior'] = canonical_prior(phi,data['features'])
    x = data['features']
    assert x.shape[1]==576 and (x[:,11]>.5).all() and (x[:,8]<.5).all() and (x[:,3]==0).all() and (x[:,165]>.5).all()
    assert not x[:,522:].any()
    roots = sorted(set(data['seed'].tolist()))
    assert set(roots).isdisjoint(protected) and len(roots)>=9
    assert len(set(zip(data['seed'],data['index'])))==len(x)
    assert set(data['age_decisions'].tolist()).issubset(AGES)
    support = predict(State3Policy(True),data,np.ones(len(x),dtype=bool))>-9999.
    assert not ((data['outcomes']>=0)&~support).any()
    query_data, query_sources = chronological_queries(args.cohorts,data,phi) if args.cohorts else (None,{})
    if args.wait_aware:
        assert query_data is not None and args.capture
        data['wait_outcome'] = wait_outcomes(data,query_data)
    out = args.out
    out.mkdir(exist_ok=False)
    files = (Path(__file__),ROOT/'tools/rl/v1352_temporal_option_campaigns.py',ROOT/'tools/rl/v1349_temporal_option_audit.py')
    for path in files:
        shutil.copy2(path,out/path.name)
    evidence = (args.base,*(args.capture or ()))
    save_json(out/'plan.json',{'training_only':True,'protected_never_gradient':sorted(protected),'fitted_roots':roots,
        'locked_screen_seeds':SCREEN,'registered_final_panels':panel,'Phi_sha256':sha256(REFERENCE),'state3_ages':AGES,
        'raw_source_proofs':{str(p):sha256(p/'verification.json') for p in evidence},
        'labels_with_early_end_of_hold_excluded':shortened,
        'clock_calibration_sources':query_sources,
        'uses_measured_later_options_as_defer_target':args.wait_aware,
        'margin_calibration_unit':'first online intervention per training seed' if args.cohorts else 'independent measured origin',
        'source_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for p in files},
        'three_whole_seed_folds':[roots[i::3] for i in range(3)],
        'scope':'one actual eight-frame state-3 movement per campaign, first observed occurrence at each allowed age'})
    np.savez_compressed(out/'training_targets.npz',**data)
    if query_data is not None:
        np.savez_compressed(out/'clock_calibration.npz',**query_data)
    models = {}
    arms = (('timed',True),) if args.wait_aware else (('observed',False),('timed',True))
    for name,use_age in arms:
        held_out = np.empty_like(data['outcomes'],dtype=np.float32)
        query_scores = np.empty_like(query_data['outcomes'],dtype=np.float32) if query_data is not None else None
        for i in range(3):
            hold = np.isin(data['seed'],roots[i::3])
            fold = train(data,~hold,use_age)
            held_out[hold] = predict(fold,data,hold)
            if query_data is not None:
                other = np.isin(query_data['seed'],roots[i::3])
                query_scores[other] = predict(fold,query_data,other)
        by_origin = [evaluate(held_out,data['outcomes'],margin) for margin in MARGINS]
        measures = ([evaluate_first(query_scores,query_data,margin) for margin in MARGINS]
                    if query_data is not None else by_origin)
        best = max(measures,key=lambda r:(r['rescues']-1.5*r['regressions']-.4*r['unmeasured'],r['rescues'],r['margin']))
        model = train(data,np.ones(len(x),dtype=bool),use_age)
        model.margin = best['margin']
        exported = torch.jit.script(model)
        file = out/f'{name}.ts'
        exported.save(str(file))
        loaded = torch.jit.load(str(file)).eval()
        assert all(torch.equal(t,loaded.reference.state_dict()[k]) for k,t in phi.state_dict().items())
        with torch.inference_mode():
            for row,prior,clock in zip(data['features'],data['prior'],data['age_decisions']):
                t,p = torch.from_numpy(row),torch.from_numpy(prior)
                assert torch.equal(model.state3_logits(t,p,int(clock))[0],loaded.state3_logits(t,p,int(clock))[0])
        models[name] = {'checkpoint_sha256':sha256(file),'actual_gradient_updates':4*STEPS,
                        'uses_elapsed_clock_input':use_age,'calibrated_holdout':best,'held_out_margins':measures,
                        'held_out_independent_origins':by_origin}
        print('state-3 outcomes fit',name,models[name],flush=True)
    assert registry()==panel
    result = {'training_only':True,'frozen_Phi':True,'actual_gradient_updates':sum(m['actual_gradient_updates'] for m in models.values()),
              'actual_origins':len(x),'actual_ending_labels':int((data['outcomes']>=0).sum()),'actual_roots':len(roots),
              'training_targets_sha256':sha256(out/'training_targets.npz'),'models':models}
    if query_data is not None:
        result.update(actual_online_clock_rows=len(query_data['seed']),
                      known_online_arm_outcomes=int((query_data['outcomes']>=0).sum()),
                      clock_calibration_sha256=sha256(out/'clock_calibration.npz'))
    if args.wait_aware:
        result['origins_with_better_measured_wait']=int((data['wait_outcome']>data['outcomes'][:,0]).sum())
    save_json(out/'verification.json',result)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','protection','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--capture',type=Path,nargs='+')
    parser.add_argument('--cohorts',type=Path,nargs=2)
    parser.add_argument('--wait-aware',action='store_true')
    args = parser.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
