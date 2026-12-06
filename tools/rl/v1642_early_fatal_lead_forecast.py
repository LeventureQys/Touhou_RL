"""Learn the native lead window at which a short early movement may help."""

import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL, REGISTRY
from tools.rl.v1565_stage5_mixed_action_evaluation import physical_choice
from tools.rl.v1588_stage5_native_hit_forecast import HitForecast
from tools.rl.v1636_early_terminal_credit_fit import read
from touhou_rl.training_arena.logic import sha256

EVAL_SEEDS=tuple(range(37708,37724))
BUDGETS=(.001,.002,.005,.01)
STEPS=1600


def extract(item, cohort, encoder):
    source=Path(item['source']); seed=item['seed']; ep=read(source/'episode.json')
    assert sha256(source/'episode.json')==item['record_sha256'] and sha256(source/'trajectory.npz')==item['trajectory_sha256']
    assert ep['seed']==seed and ep['natural_start'] and ep['warm_prefix'] is None and not ep['continues']
    assert ep['reference_sha256']==sha256(REFERENCE) and ep['normal_cleared']==item['normal_cleared']
    proof=cohort/'audit'/source.name/'verification.json'
    assert sha256(proof)==item['all_action_audit_sha256']
    status=read(proof)
    assert status['all_actual72_inputs_equal'] and status['all_option_memory_equal'] and status['native_events_and_terminal_reward_equal']
    with np.load(source/'trajectory.npz',allow_pickle=False) as f:
        x,st,act,frames=(f[k] for k in ('features','stage','action','frame'))
        assert np.array_equal(act,f['reference_action']) and not f['option'].any()
    hit=(x[:,8]>.5)&np.r_[x[1:,10]>.5,ep['final_state']['player_state']==2]
    hit &= np.r_[x[1:,3]==0,ep['final_state']['bombs_remaining']==0]
    valid=np.flatnonzero(np.isin(st,[4,5])&(x[:,8]>.5)&(x[:,3]==0)&(act%2==0))
    valid=valid[(valid>=2)&(valid+16<len(st))]
    valid=valid[st[valid]==st[valid+16]]
    fatal_rows=np.flatnonzero(hit&np.isin(st,[4,5]))
    later=np.searchsorted(fatal_rows,valid)
    hit_indices=np.full(len(valid),-1,np.int64)
    has=later<len(fatal_rows)
    hit_indices[has]=fatal_rows[later[has]]
    distance=hit_indices-valid
    distance[(distance<0)|(distance>=16)]=99
    raw=x[valid]
    orders=act[valid].astype(np.int64)
    with torch.no_grad():
        feature=encoder.context(torch.from_numpy(raw),torch.from_numpy(orders)).numpy()
    geometry=-raw[np.arange(len(raw)),339+(orders//4)*3]
    metrics={'seed':seed,'source':str(source),'source_record_sha256':item['record_sha256'],
        'trajectory_sha256':item['trajectory_sha256'],'all_action_audit_sha256':item['all_action_audit_sha256'],
        'Phi_clear':item['normal_cleared'],'eligible':len(valid),'actual_4_to_8_decisions':int(((distance>=4)&(distance<=8)).sum())}
    return (feature,np.full(len(raw),seed,np.int32),valid,distance,hit_indices,geometry),metrics


def run_train(net,encoded,truth,learn,distance,device):
    sampled=torch.from_numpy(encoded[learn]).to(device)
    net.mean.copy_(sampled.mean(0)); net.scale.copy_(sampled.std(0).clamp_min(.02))
    sources=torch.from_numpy(((encoded-net.mean.cpu().numpy())/net.scale.cpu().numpy()).clip(-8,8)).to(device)
    del sampled
    y=torch.from_numpy(truth).float().to(device)
    tight=torch.from_numpy(np.flatnonzero(learn & (distance<16))).to(device)
    wide=torch.from_numpy(np.flatnonzero(learn & (distance>=16))).to(device)
    proportion=len(tight)/(len(tight)+len(wide))
    weights=torch.cat((torch.full((192,),proportion/192),torch.full((384,),(1-proportion)/384))).to(device)
    optimizer=torch.optim.AdamW(net.network.parameters(),lr=.001,weight_decay=.004)
    generator=torch.Generator(device=device).manual_seed(1642)
    history=[]
    for i in range(1,STEPS+1):
        subset=torch.cat((tight[torch.randint(len(tight),(192,),device=device,generator=generator)],
            wide[torch.randint(len(wide),(384,),device=device,generator=generator)]))
        pred=net.network(sources[subset])
        loss=(F.binary_cross_entropy_with_logits(pred,y[subset],reduction='none').mean(-1)*weights).sum()
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        if i%400==0:
            history.append(float(loss.detach()))
            print('native early lead update',i,history[-1],flush=True)
    assert all(int(r['step'])==STEPS for r in optimizer.state.values())
    with torch.inference_mode():
        score=torch.cat([net.network(x).sigmoid()[:,1].cpu() for x in sources.split(4096)]).numpy()
    return score,history


def evaluate(score,threshold,roots,idx,dist,hit,mask):
    selects=mask&(score>=threshold)
    wanted=mask&(dist>=4)&(dist<=8)
    true=selects&wanted
    eligible_hits={(int(r),int(h)) for r,h in zip(roots[wanted],hit[wanted])}
    warned={(int(r),int(h)) for r,h in zip(roots[true],hit[true])}
    first=[]
    for seed in set(roots[mask].tolist()):
        i=np.flatnonzero(selects&(roots==seed))
        if len(i):
            j=int(i[np.argmin(idx[i])]); first.append({'seed':seed,'index':int(idx[j]),'dist':int(dist[j]),'score':float(score[j])})
    first.sort(key=lambda r:r['seed'])
    return {'threshold':float(threshold),'observations':int(mask.sum()),'alerts':int(selects.sum()),'correct_lead_alerts':int(true.sum()),
        'native_events':len(eligible_hits),'matched_events':len(warned),'first_actions':first,
        'first_actions_with_correct_lead':sum(4<=r['dist']<=8 for r in first),'first_actions_with_explicit_lead6':sum(r['dist']==6 for r in first)}


def main(a):
    identity(); torch.set_num_threads(2); torch.manual_seed(1642); torch.backends.cuda.matmul.allow_tf32=False
    net=HitForecast(); records=[]; shards=[]; proofs={}; allowed=set()
    protected=set(read(PROTOCOL)['development_roots'])|set(range(37112,37128))|set(range(37200,37232))|set(range(37500,37532))|set(range(37600,37632))
    protected|={s for p in REGISTRY.glob('panel-*.json') for s in read(p)['seeds']}
    for group in a.cohorts:
        plan=read(group/'plan.json'); file=group/'verification.json'; proof=read(file)
        assert plan['disjoint_from_development_validation_and_final'] and proof['actual_audited_games']==32
        seeds=set(plan['seeds']); assert not seeds&(allowed|protected)
        allowed|=seeds; proofs[str(file)]=sha256(file)
        for item in proof['rows']:
            tensor,meta=extract(item,group,net)
            shards.append(tensor); records.append(meta)
    assert len(allowed)==64 and set(EVAL_SEEDS).issubset(allowed)
    features,roots,idx,dist,hit,geometry=[np.concatenate(x) for x in zip(*shards)]
    del shards
    held=np.isin(roots,EVAL_SEEDS); train=~held
    assert set(roots[held]).isdisjoint(roots[train])
    targets=np.stack((dist<=3,(dist>=4)&(dist<=8),(dist>=9)&(dist<16)),axis=-1)
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    save_json(a.out/'plan.json',{'training_only':True,'train_roots':sorted(set(roots[train].tolist())),
        'held_training_diagnostic_roots':EVAL_SEEDS,'protected_never_gradient':sorted(protected),'source_audits':proofs,
        'Phi_sha256':sha256(REFERENCE),'source_sha256':sha256(__file__),'optimizer_steps':STEPS,'fixed_deployment_budget':.002,
        'other_predeclared_alert_budgets':BUDGETS,'targets':'distance in two-frame actions to a same-stage no-Bomb transition into hit, bands 0-3 / 4-8 / 9-15',
        'native_sources':records,'all_future_labels_used_only_in_training_and_reporting':True})
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    score,history=run_train(net.to(device),features,targets,train,dist,device)
    net=net.cpu().eval()
    file=a.out/'forecast.ts'; actor=torch.jit.script(net); actor.save(str(file))
    with torch.no_grad():
        np.testing.assert_allclose(net.network(torch.from_numpy(((features[:64]-net.mean.numpy())/net.scale.numpy()).clip(-8,8))).numpy(),
            actor.network(torch.from_numpy(((features[:64]-net.mean.numpy())/net.scale.numpy()).clip(-8,8))).numpy(),rtol=0,atol=1e-7)
    measures={}
    for name,values in (('learned',score),('geometry',geometry)):
        measures[name]={}
        for budget in BUDGETS:
            threshold=np.quantile(values[train],1-budget)
            measures[name][str(budget)]={'train':evaluate(values,threshold,roots,idx,dist,hit,train),
                'held':evaluate(values,threshold,roots,idx,dist,hit,held)}
    record_by_seed={r['seed']:r for r in records}
    proposals=[]
    for r in measures['learned']['0.002']['held']['first_actions']:
        meta=record_by_seed[r['seed']]; source=Path(meta['source'])
        with np.load(source/'trajectory.npz',allow_pickle=False) as f:
            i=r['index']; ref=int(f['action'][i]); x=f['features'][i]; s=int(f['stage'][i]); frame=int(f['frame'][i-1])
        proposal={'index':i,'stage':s,'native_frame':frame,'prior_action':ref,'action':physical_choice(5,ref,x),
            'actual_distance_when_audited':r['dist'],'predicted_lead_probability':r['score']}
        proposals.append({**meta,'first_proposal':proposal})
    save_json(a.out/'first_proposals.json',{'not_in_fit':True,'threshold_frozen_from_train':.002,'rows':proposals})
    save_json(a.out/'verification.json',{'training_only':True,'actual_gradient_updates':STEPS,'checkpoint_sha256':sha256(file),
        'actual_eligible_observations':len(roots),'training_rows':int(train.sum()),'held_rows':int(held.sum()),'held_lead_rows':int((targets[:,1]&held).sum()),
        'device':str(device),'loss_history':history,'native_forecast':measures,'first_proposals_sha256':sha256(a.out/'first_proposals.json')})
    print('native lead forecast held', {n:{k:(g['held']['correct_lead_alerts'],g['held']['first_actions_with_correct_lead']) for k,g in m.items()} for n,m in measures.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohorts',type=Path,nargs=2,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    assert not a.out.exists()
    try:
        main(a)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
