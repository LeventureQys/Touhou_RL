"""Fit on timing and action terminal labels, evaluate only causal proposal groups."""

import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import STEPS, TerminalReturnGate, perform, proposal_scores, read, summarize
from tools.rl.v1638_early_terminal_credit_new_root_audit import measured_rows
from touhou_rl.training_arena.logic import sha256


def append(datasets):
    merged={}; duplicates=0
    for d in datasets:
        for i,key in enumerate(zip(d['seed'].tolist(),d['origin'].tolist(),d['action'].tolist())):
            row=tuple(d[k][i] for k in ('features','prior','phi','ending'))
            if key in merged:
                first=merged[key]
                assert np.array_equal(row[0],first[0]) and row[1:]==first[1:]
                duplicates+=1
            merged[key]=row
    keys=sorted(merged)
    data={n:np.array([k[i] for k in keys]) for i,n in enumerate(('seed','origin','action'))}
    data.update({n:np.stack([merged[k][i] for k in keys]) for i,n in enumerate(('features','prior','phi','ending'))})
    return data,duplicates


def main(a):
    identity(); torch.set_num_threads(1)
    old=read(a.prior/'verification.json'); old_plan=read(a.prior/'plan.json')
    plan=read(a.cohort/'plan.json'); proof=read(a.cohort/'verification.json')
    assert old['training_only'] and old['actual_action_labels']==103 and old_plan['Phi_sha256']==sha256(REFERENCE)
    assert proof['training_only'] and proof['actual_audited_games']==32 and plan['disjoint_from_development_validation_and_final']
    seeds=set(plan['seeds']); protected=set(old_plan['protected_never_gradient'])|set(plan['known_seeds_excluded_from_allocation'])
    # The prior training cohort appears in the new allocation exclusion list.
    # Its history is copied only by the already sealed, separately checked dataset.
    assert seeds.isdisjoint(protected|set(old_plan['training_roots'])) and seeds==set(range(37700,37732))
    targets=a.prior/'targets.npz'; assert sha256(targets)==old['dataset_sha256']
    with np.load(targets,allow_pickle=False) as archive:
        old_data={k:archive[k] for k in archive.files}
    assert set(old_data['seed']).isdisjoint(old_plan['protected_never_gradient'])
    groups=[]; causal={}; bound={}
    for run in (*a.causal,*a.diagnostic):
        source=run/'verification.json'; d=read(source); spec=read(run/'plan.json')
        assert spec['training_only'] and d['training_only'] and spec['Phi_sha256']==sha256(REFERENCE)
        assert {r['seed'] for r in d['rows']}.issubset(seeds)
        groups.append(measured_rows(d,proof))
        bound[str(source)]={'sha256':sha256(source),'actual_arms':len(groups[-1]['seed']),'causal_proposal_group':run in a.causal}
        if run in a.causal:
            for r in d['rows']:
                assert r['seed'] not in causal and not r.get('exact_reused_arm',False)
                causal[r['seed']]=r
    assert set(causal)==seeds and sum(len(d['seed']) for d in groups)==75
    data,duplicates=append([old_data,*groups])
    assert np.isin(data['ending']-data['phi'],[-1,0,1]).all()
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    path=a.out/'targets.npz'; np.savez_compressed(path,**data)
    save_json(a.out/'plan.json',{'training_only':True,'old_dataset_sha256':sha256(targets),'new_measurement_sources':bound,
        'source_sha256':sha256(__file__),'Phi_sha256':sha256(REFERENCE),'new_roots':sorted(seeds),'causal_evaluation_roots':sorted(causal),
        'protected_never_gradient':old_plan['protected_never_gradient'],'dataset_sha256':sha256(path),'duplicate_physical_arms':duplicates,
        'fold':'new 377xx seed mod 4; prior 370xx and 374xx rows allowed in each fit','fixed_penalties':[1.,2.,3.],
        'fixed_minimum_gain':.05,'scope':'train on all measured physical actions; report first causal proposal outcomes, excluding hindsight-sampled alternatives from evaluation choices'})
    new=np.isin(data['seed'],list(seeds)); eval_scores=np.full((len(new),2),np.nan,np.float32)
    summaries={}; updates=0
    for name,conditional in (('categorical',False),('conditional',True)):
        scores=eval_scores.copy(); losses=[]
        for fold in range(4):
            held=new&(data['seed']%4==fold)
            assert set(data['seed'][held]).isdisjoint(data['seed'][~held])
            net=TerminalReturnGate(conditional)
            losses.append(perform(net,data,~held)); updates+=STEPS
            scores[held]=proposal_scores(net,{k:v[held] for k,v in data.items()})
        assert np.isfinite(scores[new]).all()
        actual=summarize(data,scores,causal,2.)
        assert actual['actual_measured_seed_groups']==32
        results={str(cost):summarize(data,scores,causal,cost) for cost in (1.,2.,3.)}
        net=TerminalReturnGate(conditional); perform(net,data,np.ones(len(new),bool)); updates+=STEPS
        f=a.out/f'{name}.ts'; torch.jit.script(net.eval()).save(str(f))
        np.testing.assert_allclose(proposal_scores(net,data),proposal_scores(torch.jit.load(str(f)).eval(),data),rtol=0,atol=1.e-7)
        summaries[name]={'checkpoint_sha256':sha256(f),'loss_by_fold':losses,'causal_out_of_fold':results}
        np.save(a.out/f'{name}_held_scores.npy',scores[new])
        print('joint terminal fit',name,{k:{m:v[m] for m in ('gated_clears','Phi_clears','accepted','rescues','regressions')} for k,v in results.items()},flush=True)
    labels=Counter((data['ending']-data['phi']).tolist())
    save_json(a.out/'verification.json',{'training_only':True,'actual_gradient_updates':updates,'actual_paired_action_labels':len(new),
        'new_known_action_labels':int(new.sum()),'new_label_rows_before_deduplication':75,'root_groups':len(set(data['seed'])),
        'winner_change_count':labels[-1]+labels[1],'branch_changed_labels':dict(labels),'dataset_sha256':sha256(path),'models':summaries})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('prior','cohort','out'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--causal',type=Path,nargs=3,required=True)
    p.add_argument('--diagnostic',type=Path,nargs=2,required=True)
    a=p.parse_args()
    assert not a.out.exists()
    try:
        main(a)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
