"""Label two action alternatives before actual early fatal hits on new training histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1149_dual_collision_policy import DualCollisionHead
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1565_stage5_mixed_action_evaluation import physical_choice
from tools.rl.v1626_early_forecast_natural_audit import read
from tools.rl.v1627_early_forecast_first_proposal_endings import trial
from touhou_rl.training_arena.logic import sha256

SEEDS=tuple(range(37708,37724))
LEAD=6


def candidate(source,ep,phi,models):
    with np.load(source/'trajectory.npz',allow_pickle=False) as f:
        x,action,stage,frame=(f[k] for k in ('features','action','stage','frame'))
        assert np.array_equal(f['reference_action'],action) and not f['option'].any()
    death=np.r_[x[1:,10]>.5,ep['final_state']['player_state']==2]
    stock=np.r_[x[1:,3]==0,ep['final_state']['bombs_remaining']==0]
    hit=(x[:,8]>.5)&death&stock
    by_stage={}
    for s in (4,5):
        i=np.flatnonzero(hit & (stage==s))-LEAD
        i=i[(i>=2)&(stage[i]==s)&(stage[i+4]==s)&(x[i,3]==0)&(x[i,8]>.5)&(action[i]%2==0)]
        if not len(i):
            continue
        j=int(i[0]); ref=int(action[j]); obs=torch.from_numpy(x[j])
        prior=phi(obs[:522])[0]
        assert int(prior.argmax())==ref
        geo=physical_choice(5,ref,x[j])
        forecast=torch.stack([m(obs,prior)[0].sigmoid() for m in models]).mean(0)
        legal=[a for a in range(0,72,2) if a//2%2==ref//2%2 and a not in (geo,ref)]
        other=min(legal,key=lambda a:(float(forecast[a]),-float(prior[a]),a))
        assert ref!=geo and geo!=other and geo%2==0 and geo//2%2==ref//2%2
        common={'index':j,'stage':s,'native_frame':int(frame[j-1]),'prior_action':ref,'observed_Phi_fatal32':True,
            'actual_natural_hit_index':j+LEAD,'actual_natural_hit_frame':int(frame[j+LEAD])}
        by_stage[s]={'geometry8':{**common,'action':geo},'measured_risk8':{**common,'action':other}}
    return by_stage


def main(a):
    identity()
    torch.set_num_threads(2)
    cohort=read(a.cohort/'plan.json')
    assert cohort['disjoint_from_development_validation_and_final'] and set(SEEDS).issubset(cohort['seeds'])
    assert set(SEEDS).isdisjoint(cohort['known_seeds_excluded_from_allocation'])
    archive=read(a.fit/'verification.json'); plan=read(a.fit/'plan.json')
    assert archive['training_only'] and set(SEEDS).isdisjoint(plan['local_training_roots']+plan['protected_never_gradient'])
    phi=torch.jit.load(str(REFERENCE),map_location='cpu').eval()
    nets=[]; sha={}
    for r in archive['rows']:
        if r['training_label']!='eight_then_Phi':
            continue
        name=f"head-{r['held_seed']}-eight_then_Phi.pt"; p=a.fit/name
        assert sha256(p)==r['head_sha256']
        state=torch.load(p,map_location='cpu',weights_only=True)
        assert state['held']==r['held_seed'] and state['label']=='eight_then_Phi' and state['steps']==300
        m=DualCollisionHead(phi.directions.detach().clone()); m.load_state_dict(state['weights'],strict=True)
        nets.append(m.eval()); sha[name]=r['head_sha256']
    assert len(nets)==4
    seen=[]
    with torch.inference_mode():
        for seed in SEEDS:
            src=a.cohort/'natural'/f'campaign-{seed}'
            ep=read(src/'episode.json'); audit=a.cohort/'audit'/src.name/'verification.json'; q=read(audit)
            assert ep['seed']==seed and ep['natural_start'] and ep['warm_prefix'] is None and not ep['continues']
            assert q['source_record_sha256']==sha256(src/'episode.json') and ep['normal_cleared']==q['normal_cleared']
            assert ep['trajectory_sha256']==sha256(src/'trajectory.npz') and ep['reference_sha256']==sha256(REFERENCE)
            assert q['all_actual72_inputs_equal'] and q['all_option_memory_equal'] and q['native_events_and_terminal_reward_equal']
            seen.append({'seed':seed,'source':str(src),'source_record_sha256':q['source_record_sha256'],
                'trajectory_sha256':ep['trajectory_sha256'],'Phi_clear':ep['normal_cleared'],'by_stage':candidate(src,ep,phi,nets)})
    chosen=[]; selected=set()
    for s in (4,5):
        for fate in (True,False):
            options=[r for r in seen if r['seed'] not in selected and r['Phi_clear']==fate and s in r['by_stage']][:2]
            assert len(options)==2
            for r in options:
                chosen.append({**{k:v for k,v in r.items() if k!='by_stage'},'proposals':r['by_stage'][s]})
                selected.add(r['seed'])
    assert len(selected)==len(chosen)==8
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    save_json(a.out/'plan.json',{'training_only':True,'seed_candidates':SEEDS,'selected':chosen,'risk_heads_sha256':sha,
        'source_sha256':sha256(__file__),'cohort_plan_sha256':sha256(a.cohort/'plan.json'),'binary_sha256':sha256(BINARY),
        'Phi_sha256':sha256(REFERENCE),'SDL_AUDIODRIVER':'dummy','lead_native_decisions':LEAD,
        'scope':'future fatal event is for training-origin sampling; options use current observation only; all native endings retained'})
    rows=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        for f in as_completed([pool.submit(trial,a.out,row,list(row['proposals'].items())) for row in chosen]):
            rows.append(f.result())
            save_json(a.out/'progress.json',{'measured_roots':len(rows),'rows':rows})
    rows.sort(key=lambda r:r['seed'])
    assert sum(len(r['actual_arms']) for r in rows)==16
    return_arms=('geometry8','measured_risk8')
    ending={'training_only':True,'actual_roots':len(rows),'Phi_clears':sum(r['Phi_clear'] for r in rows),'native_replayed_endings':16,
        'candidate_clears':{n:sum(r['policies'][n]['normal_cleared'] for r in rows) for n in return_arms},
        'rescues':{n:[r['seed'] for r in rows if not r['Phi_clear'] and r['policies'][n]['normal_cleared']] for n in return_arms},
        'regressions':{n:[r['seed'] for r in rows if r['Phi_clear'] and not r['policies'][n]['normal_cleared']] for n in return_arms},
        'actual_controls':sum(a['controls'] for r in rows for a in r['actual_arms']),'gradient_updates':0,'rows':rows}
    save_json(a.out/'verification.json',ending)
    print('early hit-origin terminal comparisons',{k:v for k,v in ending.items() if k!='rows'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('cohort','fit','out'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a)
    except Exception as e:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(e)})
        raise
