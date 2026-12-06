"""Fit stage-five choices from matched endings on the student's own visited states."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1651_repeated_early_option_fit import anchors, checked_export
from tools.rl.v1660_repeat_audio_registry_audit import EXPECTED_PANEL
from tools.rl.v1723_stage5_handoff_fit import StageFiveStudent, labels, legal_states
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1732_stage5_timed_endings import ROOTS, SCREEN
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import EXPOSED_NON_FINAL_SEEDS

FOLDS = (38906,38908,38909,38911)
STEPS = 800


def rows_to_data(rows,phi):
    assert rows
    result = {key:np.stack(values) for key,values in zip(('x','s','y'),zip(*rows))}
    result['p'] = canonical_prior(phi,result['x'])
    return result


def actual_endings(student, folders, parent_sha, protected, phi):
    student_proof = read(student/'verification.json')
    assert student_proof['training_only'] and student_proof['actual_native_full_replays']==len(ROOTS)
    per_seed = {r['seed']:r for r in student_proof['rows']}
    origins = {}
    for folder in folders:
        proof = read(folder/'verification.json')
        plan = read(folder/'plan.json')
        assert proof['training_only'] and plan['training_only'] and plan['stage']==5
        assert plan['checkpoint_sha256']==parent_sha and plan['Phi_sha256']==sha256(REFERENCE)
        assert (plan.get('student_proof_sha256') or plan['source_proof_sha256'])==sha256(student/'verification.json')
        assert len(proof['rows'])==proof['actual_origins']
        for r in proof['rows']:
            seed,index = r['seed'],r['branch_index']
            assert seed in per_seed and seed not in protected and (seed,index) not in origins and r['stage']==5
            source = Path(per_seed[seed]['source'])
            assert sha256(source/'trajectory.npz')==per_seed[seed]['trajectory_sha256']
            assert sha256(source/'episode.json')==per_seed[seed]['episode_sha256']
            with np.load(source/'trajectory.npz',allow_pickle=False) as trace:
                x = trace['features'][index]
                assert bool(trace['option_decision'][index]) and legal_states(x[None]).item()
                assert int(trace['option'][index])==r['actual_student_option']
            outcomes = {}
            for arm in r['arms']:
                path = Path(arm['source'])
                replay = path.parents[1]/f"audit-{arm['option']:02d}"/'verification.json'
                assert sha256(path/'episode.json')==arm['episode_sha256'] and sha256(replay)==arm['independent_replay_sha256']
                native,ep = read(replay),read(path/'episode.json')
                assert native['all_replayed576_equal'] and native['native_final_equal'] and native['all_actual72_inputs_equal']
                assert sha256(path/'trajectory.npz')==ep['trajectory_sha256']
                assert native['forced_option']==ep['forced_option']==arm['option'] and ep['checkpoint_sha256']==parent_sha
                assert ep['normal_cleared']==native['normal_cleared']==arm['normal_cleared'] and ep['final_native_status']['practice']==ep['final_native_status']['retries']==0
                option = arm['option']
                assert option not in outcomes and (option==0 or 0<option<37 and option%2)
                outcomes[option] = bool(ep['normal_cleared'])
            assert outcomes[r['actual_student_option']]==r['source_student_clear'] and 0 in outcomes
            origins[(seed,index)] = (x,outcomes)
    data = rows_to_data([(x,seed,0) for (seed,_),(x,_) in origins.items()],phi)
    outcomes = np.full((len(origins),37),-1,np.int8)
    for i,(_,values) in enumerate(origins.values()):
        for action,outcome in values.items():
            outcomes[i,action] = int(outcome)
    data['outcomes'] = outcomes
    data['index'] = np.array([index for _,index in origins])
    return data


def retained_acts(student, protected, phi):
    positives = []
    for row in read(student/'verification.json')['rows']:
        if not row['normal_cleared']:
            continue
        seed = row['seed']
        assert seed not in protected and row['complete_independent_native_replay']
        file = Path(row['source'])/'trajectory.npz'
        assert sha256(file)==row['trajectory_sha256']
        with np.load(file,allow_pickle=False) as q:
            x,choice,decision = (q[k] for k in ('features','option','option_decision'))
            safe = legal_states(x)&decision.astype(bool)&(choice>0)
            assert (choice[safe]%2==1).all()
            positives.extend(zip(x[safe],np.full(int(safe.sum()),seed),choice[safe]))
    return rows_to_data(positives,phi)


def pairs(data):
    idx,good,bad = np.where((data['outcomes'][:,:,None]==1)&(data['outcomes'][:,None,:]==0))
    return {'x':data['x'][idx],'p':data['p'][idx],'s':data['s'][idx],'good':good,'bad':bad}


def native_short(teacher, labels_folders, duration_folders):
    checked = {}
    for label,duration in zip(labels_folders,duration_folders):
        summary = read(duration/'verification.json')
        assert summary['training_only'] and read(duration/'plan.json')['stage']==5
        assert sha256(label/'local_actions.npz')==read(duration/'plan.json')['source_label_sha256']
        assert len(summary['rows'])==summary['actual_origins']
        for row in summary['rows']:
            key = row['seed'],row['source_index']
            assert key not in checked
            checked[key] = int(row['hold8_first_fatal_decision']>=16)-int(row['defer_first_fatal_decision']>=16)
    has_measurement = np.array([(int(seed),int(index)) in checked for seed,index in zip(teacher['s'],teacher['index'])])
    result = {key:array[has_measurement] for key,array in teacher.items()}
    result['d'] = np.array([checked[(int(s),int(i))] for s,i in zip(result['s'],result['index'])])
    return result


def train(weights, teacher, measured, ranked, safe, kept, held, retain):
    torch.manual_seed(1733)
    model = StageFiveStudent().eval()
    model.head.load_state_dict(weights,strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    def block(data,*keys):
        mask = data['s']!=held
        assert mask.any()
        return tuple(torch.from_numpy(data[k][mask]).to(device) for k in keys)

    def pick(data,size):
        i = torch.randint(len(data[0]),(size,),device=device,generator=rng)
        return tuple(t[i] for t in data)

    t = block(teacher,'x','p','y')
    m = block(measured,'x','p','y','d')
    a = block(safe,'x','p')
    c = block(ranked,'x','p','good','bad')
    owner = kept['s']!=held
    k = block(kept,'x','p','y') if owner.any() else None
    opt = torch.optim.AdamW(model.head.parameters(),lr=.00011,weight_decay=.007)
    rng = torch.Generator(device=device).manual_seed(1733)
    for _ in range(STEPS):
        x,p,y = pick(t,64)
        loss = .7*F.cross_entropy(model.options(x,p),y)
        x,p,y,change = pick(m,48)
        score = model.options(x,p).gather(-1,y[:,None]).flatten()
        w = torch.where(change==0,.25,1.)
        loss = loss+.35*(F.binary_cross_entropy_with_logits(score,(change>0).float(),reduction='none')*w).mean()
        x,p,better,worse = pick(c,48)
        score = model.options(x,p)
        margin = score.gather(-1,better[:,None])-score.gather(-1,worse[:,None])
        loss = loss+1.3*F.softplus(1.-margin).mean()
        x,p = pick(a,96)
        danger = model.options(x,p)[:,1:].max(-1).values
        loss = loss+(1.25 if retain else .65)*F.softplus(danger).mean()
        if retain and k is not None:
            x,p,y = pick(k,32)
            loss = loss+.4*F.cross_entropy(model.options(x,p),y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(),2.)
        opt.step()
    assert opt.state and all(int(item['step'])==STEPS for item in opt.state.values())
    model = model.cpu()
    with torch.inference_mode():
        x,p = (torch.from_numpy(safe[key][safe['s']!=held]) for key in ('x','p'))
        maxima = model.options(x,p)[:,1:].max(-1).values.numpy()
    model.intervention_margin = float(max(0.,np.quantile(maxima,.997 if retain else .995)))
    return model


def diagnostic(model,endings,seed):
    mask = endings['s']==seed
    data = endings['outcomes'][mask]
    with torch.inference_mode():
        x,p = (torch.from_numpy(endings[k][mask]) for k in ('x','p'))
        logits = model.option_logits(x,p)[0].numpy()
    actual = data[np.arange(len(data)),logits.argmax(-1)]
    measured_choice = np.where(data>=0,logits,-np.inf).argmax(-1)
    conditional = data[np.arange(len(data)),measured_choice]
    useful = ((data==1).any(-1)&(data==0).any(-1))
    return {'seed':seed,'origins':len(data),'mixed_origins':int(useful.sum()),
            'conditional_measured_choice_wins':int(conditional.sum()),
            'measured_choice_wins_on_mixed_origins':int(conditional[useful].sum()),
            'online_argmax_known_win':int((actual==1).sum()),'online_argmax_unmeasured':int((actual<0).sum())}


def main(args):
    identity()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    panel = registry()
    parent = read(args.parent/'plan.json')
    assert panel==parent['registered_final_panels']=={'panel-000.json':EXPECTED_PANEL}
    protected = set(parent['protected_never_gradient'])|set(SCREEN)|set(read(PROTOCOL)['development_roots'])
    assert set(SCREEN).issubset(EXPOSED_NON_FINAL_SEEDS) and set(ROOTS).isdisjoint(protected)
    phi = torch.jit.load(str(REFERENCE)).eval()
    historical = args.initial/'head-historical.pt'
    initial_plan = read(args.initial/'plan.json')
    assert sha256(historical)==parent['initial_head_sha256']
    weights = torch.load(historical,map_location='cpu',weights_only=True)
    assert weights['plan_sha256']==sha256(args.initial/'plan.json')
    initial_roots = set(initial_plan['historical_training_roots'])
    assert initial_roots.isdisjoint(protected|set(ROOTS))
    sources = {Path(p):h for p,h in parent['previous_teachers'].items()}
    for folder in args.labels:
        path = folder/'local_actions.npz'
        proof = read(folder/'verification.json')
        assert proof['training_only'] and path not in sources
        sources[path] = proof['data_sha256']
    assert all(sha256(p)==h for p,h in sources.items())
    teacher_files = tuple(sources)
    teacher = labels(teacher_files[:-1],teacher_files[-1],protected,phi)
    measured = native_short(teacher,args.labels,args.durations)
    for item in parent['anchor_sources']:
        assert sha256(Path(item['path']))==item['sha256']
    x,s,_,anchors_proof = anchors([Path(r['path']).parent for r in parent['anchor_sources']],protected|set(ROOTS))
    keep = legal_states(x)
    safe = {'x':x[keep],'s':s[keep],'p':canonical_prior(phi,x[keep])}
    parent_sha = sha256(args.parent/'handoff.ts')
    assert parent_sha==read(args.parent/'verification.json')['models']['handoff']['checkpoint_sha256']
    endings = actual_endings(args.student,args.branches,parent_sha,protected,phi)
    ranked = pairs(endings)
    kept = retained_acts(args.student,protected,phi)
    fitted = initial_roots|set().union(*(set(d['s'].tolist()) for d in (teacher,measured,safe,endings,kept)))
    assert fitted.isdisjoint(protected) and len(endings['s'])==11
    assert set(FOLDS).issubset(endings['s']) and len(ranked['s'])>=4
    out = args.out
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    files = (args.student,*args.labels,*args.durations,*args.branches)
    save_json(out/'plan.json',{'training_only':True,'protected_never_gradient':sorted(protected),'fitted_roots':sorted(fitted),
        'Phi_sha256':sha256(REFERENCE),'registered_final_panels':panel,'locked_screen_seeds':SCREEN,
        'source_sha256':sha256(__file__),'historical_head_sha256':sha256(historical),'branch_actor_sha256':parent_sha,
        'whole_seed_folds':FOLDS,'optimizer_steps_per_fit':STEPS,'anchor_sources':anchors_proof,
        'teacher_datasets':{str(p):h for p,h in sources.items()},
        'source_proof_sha256':{str(p):sha256(p/'verification.json') for p in files},
        'scope':'live stage5 zero Bomb, paired terminal differences under one frozen student; no state3 interventions'})
    np.savez_compressed(out/'matched_endings.npz',**endings)
    models = {}
    for name,retain in (('terminal',False),('retained',True)):
        held = [diagnostic(train(weights['head'],teacher,measured,ranked,safe,kept,seed,retain),endings,seed) for seed in FOLDS]
        model = train(weights['head'],teacher,measured,ranked,safe,kept,None,retain)
        assert all(torch.equal(v,phi.state_dict()[k]) for k,v in model.reference.state_dict().items())
        path = checked_export(model,out,name,teacher['x'],teacher['p'])
        models[name] = {'checkpoint_sha256':sha256(path),'actual_gradient_updates':STEPS*(len(FOLDS)+1),
                        'held':held,'margin':model.intervention_margin}
        print('matched terminal fit',name,models[name],flush=True)
    assert registry()==panel
    save_json(out/'verification.json',{'training_only':True,'frozen_Phi':True,
        'actual_gradient_updates':sum(m['actual_gradient_updates'] for m in models.values()),
        'teacher_rows':len(teacher['s']),'matched_short_rows':len(measured['s']),'winner_anchors':len(safe['s']),
        'retained_student_options':len(kept['s']),'actual_terminal_origins':len(endings['s']),
        'actual_ending_labels':int((endings['outcomes']>=0).sum()),'matched_preference_pairs':len(ranked['s']),
        'mixed_terminal_origins':int(((endings['outcomes']==0).any(-1)&(endings['outcomes']==1).any(-1)).sum()),
        'matched_endings_sha256':sha256(out/'matched_endings.npz'),'models':models})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent','initial','student','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('labels','durations','branches'):
        parser.add_argument('--'+name,type=Path,nargs=2,required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
