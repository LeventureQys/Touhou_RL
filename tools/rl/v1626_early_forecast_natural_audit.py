"""Audit the new forecast gates on untouched natural training-side histories."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1149_dual_collision_policy import DualCollisionHead
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1623_early_resource_forecast_ablation import early
from touhou_rl.training_arena.logic import sha256

FIT_TRAINING_SIDE_WINS=(37404,37407,37416,37420)
FIT_TRAINING_SIDE_LOSSES=(37414,37415,37425,37426)


def read(p):
    return json.loads(p.read_text())


def forward(model,heads,x,expected,device):
    current=torch.from_numpy(x).to(device)
    p=model(current[:,:522])[0]
    disagreement=torch.nonzero(p.argmax(-1)!=torch.from_numpy(expected).to(device)).flatten()
    for i in disagreement.tolist():
        # Saved inputs and actor outputs come from the authoritative CPU rollout.
        cpu=model(current[i,:522])[0]
        assert int(cpu.argmax())==expected[i], ('Phi action parity',int(cpu.argmax()),int(expected[i]))
        p[i]=cpu
    candidates=torch.arange(72,device=device)
    same_shot=(candidates//2%2)==(p.argmax(-1)//2%2)[:,None]
    permitted=same_shot&(candidates%2==0)
    rows=[]
    for head in heads:
        macro,adaptive=head(current,p)
        allowed=permitted&(macro.sigmoid()<.3)
        phys=p.masked_fill(~allowed,-torch.inf).argmax(-1)
        invoke=(adaptive.sigmoid()>.8)&allowed.any(-1)&(phys!=p.argmax(-1))
        rows.append((invoke.cpu().numpy(),phys.cpu().numpy(),adaptive.sigmoid().cpu().numpy(),
            macro.gather(-1,phys[:,None]).sigmoid().flatten().cpu().numpy()))
    return rows


def audit(item, model,heads,device):
    src=Path(item['source']); seed=item['seed']
    ep=read(src/'episode.json')
    assert sha256(src/'episode.json')==item['record_sha256'] and sha256(src/'trajectory.npz')==item['trajectory_sha256']
    assert ep['seed']==seed and ep['natural_start'] and ep['warm_prefix'] is None and not ep['continues']
    assert ep['reference_sha256']==sha256(REFERENCE)
    with np.load(src/'trajectory.npz',allow_pickle=False) as d:
        x=d['features']; stage=d['stage']; actions=d['action']; frames=d['frame']
        assert np.array_equal(actions,d['reference_action']) and not d['option'].any()
        dead=d['native_deaths_delta']
        mobile=(x[:,8]>.5)|(x[:,11]>.5)
        dying=np.r_[x[1:,10]>.5,ep['final_state']['player_state']==2]
        bombs=np.r_[x[1:,3]*8,ep['final_state']['bombs_remaining']]
        risk=(mobile&dying&(bombs<=0))|(dead>0)
        obs=np.flatnonzero(early(x)&np.isin(stage,[4,5])&(actions%2==0))
        obs=obs[(obs>=2)&(obs+16<len(x))]
        obs=obs[stage[obs]==stage[obs+16]]
        cumulative=np.r_[0,np.cumsum(risk)]
        near_loss=(cumulative[obs+16]-cumulative[obs])>0
        groups=[forward(model,heads,x[ix],actions[ix],device) for ix in np.array_split(obs,max(1,len(obs)//512))]
    rows=[]
    for model_index in range(len(heads)):
        proposal, action,risk,arm_risk=(np.concatenate([batch[model_index][i] for batch in groups]) for i in range(4))
        def first(mask):
            pos=np.flatnonzero(proposal&mask)
            if not len(pos):
                return None
            j=int(pos[0]); i=int(obs[j]); a=int(action[j]); current=int(actions[i])
            assert a!=current and a%2==0 and (a//2%2)==(current//2%2)
            return {'index':i,'stage':int(stage[i]),'native_frame':int(frames[i-1]),'action':a,'prior_action':current,
                'observed_Phi_fatal32':bool(near_loss[j]),'predicted_Phi_fatal32':float(risk[j]),
                'predicted_alt_fatal32':float(arm_risk[j])}
        rows.append({'decisions_with_change_proposed':int(proposal.sum()),'proposed_on_actual_Phi_fatal32':int(np.sum(proposal&near_loss)),
            'proposed_outside_actual_Phi_fatal32':int(np.sum(proposal&~near_loss)),
            'first_proposal':first(np.ones(len(obs),dtype=bool)),
            'first_by_stage':{str(s):first(stage[obs]==s) for s in (4,5)}})
    return {'seed':seed,'source':str(src),'source_record_sha256':item['record_sha256'],'trajectory_sha256':item['trajectory_sha256'],
        'Phi_clear':ep['normal_cleared'],'actual_eligible_origins':len(obs),'actual_Phi_fatal32_origins':int(near_loss.sum()),'gates':rows}


def main(a):
    identity()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    cohort=read(a.cohort/'plan.json'); actual=read(a.cohort/'verification.json')
    assert cohort['disjoint_from_development_validation_and_final'] and actual['actual_audited_games']==32
    seeds=FIT_TRAINING_SIDE_WINS+FIT_TRAINING_SIDE_LOSSES
    assert set(seeds).issubset(cohort['seeds']) and set(seeds).isdisjoint(cohort['known_seeds_excluded_from_allocation'])
    fit=read(a.fit/'verification.json'); allocation=read(a.fit/'plan.json')
    assert fit['actual_gradient_updates']==1800 and fit['frozen_Phi_unchanged']
    assert set(seeds).isdisjoint(allocation['historical_training_roots']+list(map(int,allocation['new_in_scope_origin_counts'])))
    reference=torch.jit.load(str(REFERENCE),map_location='cpu').eval()
    device=torch.device('cpu')
    heads=[]
    artifacts={}
    for run in fit['runs']:
        name=f"head-{run['train_new_seed'] or 'historical'}.pt"
        p=a.fit/name
        assert sha256(p)==run['head_sha256']
        state=torch.load(p,map_location='cpu',weights_only=True)
        assert state['plan_sha256']==sha256(a.fit/'plan.json') and state['steps']==600
        head=DualCollisionHead(reference.directions.detach().clone())
        head.load_state_dict(state['head'],strict=True)
        heads.append(head.eval())
        artifacts[name]=run['head_sha256']
    selected=sorted((r for r in actual['rows'] if r['seed'] in seeds),key=lambda r:r['seed'])
    assert len(selected)==len(seeds) and all(r['all_physical_actions_equal_reference'] for r in selected)
    assert {r['seed'] for r in selected if r['normal_cleared']}==set(FIT_TRAINING_SIDE_WINS)
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    save_json(a.out/'plan.json',{'seeds':seeds,'training_only':True,'head_order':list(artifacts),'head_sha256':artifacts,
        'archive_sha256':sha256(a.cohort/'verification.json'),'fit_plan_sha256':sha256(a.fit/'plan.json'),
        'gate':'fixed .8 dynamic-risk and .3 arm-risk, same shoot, zero Bomb, current observation only',
        'scope':'causal suggestions on natural histories; future read only when labeling the existing Phi actions'})
    rows=[]
    with torch.inference_mode():
        for r in selected:
            rows.append(audit(r,reference,heads,device))
            save_json(a.out/'progress.json',{'actual_roots':len(rows),'rows':rows})
            print('early forecast natural trajectory audited',r['seed'],flush=True)
    keys=('decisions_with_change_proposed','proposed_on_actual_Phi_fatal32','proposed_outside_actual_Phi_fatal32')
    gates={label:{k:sum(r['gates'][i][k] for r in rows) for k in keys} for i,label in enumerate(artifacts)}
    save_json(a.out/'verification.json',{'training_only':True,'actual_unseen_training_roots':len(rows),
        'actual_eligible_origins':sum(r['actual_eligible_origins'] for r in rows),'actual_Phi_fatal32_origins':sum(r['actual_Phi_fatal32_origins'] for r in rows),
        'gate_totals':gates,'rows':rows,'new_native_outcomes':0,'gradient_updates':0})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('fit','cohort','out'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    assert not a.out.exists()
    try:
        main(a)
    except Exception as e:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(e)})
        raise
