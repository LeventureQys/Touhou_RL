"""Recompute exact original CPU2 cohort inference and every sampling draw."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import action_mask,save_json
from tools.rl.v912_normal_campaign import cleared
from touhou_rl.training_arena.logic import sha256


def native_checks(folder,checkpoint):
    row=json.loads((folder/'episode.json').read_text())
    assert row['checkpoint_sha256']==sha256(checkpoint)and row['mode']=='sample'
    assert row['warm_prefix']is None and row['start_stage']==row['reset_state']['stage']==0
    assert row['final_native_status']['retries']==row['final_native_status']['practice']==0
    assert row['normal_cleared']==cleared(row['final_native_status'],row['visited_stages'])
    assert row['end']!='frame_cap'and row['bootstrap']==0.
    assert all(all(c[k]==0 for k in('musicMode','playSounds','musicVolume','sfxVolume'))for c in row['audio'])
    assert sha256(folder/'trajectory.npz')==row['trajectory_sha256']
    with np.load(folder/'trajectory.npz',allow_pickle=False)as d:part={key:d[key].copy()for key in d.files}
    x=part['features'];n=len(x);final=row['final_state']
    mask=part['stochastic'].astype(bool)
    assert row['sample_from_stage']==3 and row['sampling_temperature']==1.
    assert np.array_equal(mask,(part['stage']>=3)&(x[:,8]>.5))
    assert np.array_equal(part['mask'],np.asarray([action_mask(a)for a in part['action']]))
    died=np.maximum(0,np.r_[x[1:,5]*4,final['deaths']]-x[:,5]*4)
    spent=np.maximum(0,x[:,3]*8-np.r_[x[1:,3]*8,final['bombs_remaining']])
    changed=np.r_[part['stage'][1:],final['stage']]!=part['stage']
    assert np.allclose(part['native_deaths_delta'],died,atol=1e-6,rtol=0)
    assert np.allclose(part['native_bombs_spent'],spent,atol=1e-6,rtol=0)
    assert np.array_equal(part['native_stage_change'],changed)
    reward=.00001*np.diff(np.r_[0,part['frame']])-3*died-.03*spent+10*changed
    reward[-1]+=100 if row['normal_cleared']else -8
    assert np.allclose(part['reward'],reward,atol=2e-5,rtol=0)
    assert np.isclose(part['reward'].sum(),row['return'],atol=1e-5)
    result={'source':str(folder),'record_sha256':sha256(folder/'episode.json'),'seed':row['seed'],'decisions':n,
        'deterministic_actions_checked':int((~mask).sum()),'stochastic_probabilities_checked':int(mask.sum()),
        'sampling_draws_exact':0,'max_log_probability_error':0.,'deaths':float(died.sum()),'bombs_spent':float(spent.sum()),
        'reward_recomputed':True,'native_flags_valid':True,'normal_cleared':row['normal_cleared']}
    return row,part,result


def main(args):
    args.out.mkdir(exist_ok=False);shutil.copy2(__file__,args.out/Path(__file__).name)
    deadline=time.monotonic()+21600
    while not(args.source/'sampling-results.json').exists():
        if(args.source/'execution_failure.json').exists():raise RuntimeError('source sampling failed; no fabricated on-policy evidence')
        if time.monotonic()>deadline:raise TimeoutError('actual complete preserved-policy sampling required')
        time.sleep(10)
    plan=json.loads((args.source/'plan.json').read_text());roots=plan['training_roots']
    assert roots==list(range(36716,36732)) and plan['inference_threads']==2 and plan['native_batch']==8
    torch.set_num_threads(2);model=torch.jit.load(str(args.source/'initial.ts')).eval();all_results=[]
    for panel,start in enumerate(range(0,len(roots),8)):
        group=[native_checks(args.source/'sample'/f'campaign-{s}',args.source/'initial.ts')for s in roots[start:start+8]]
        generators=[torch.Generator().manual_seed(row['sampling_rng_seed'])for row,_,_ in group]
        longest=max(len(part['features'])for _,part,_ in group)
        with torch.inference_mode():
            for index in range(longest):
                active=[i for i,(_,part,_)in enumerate(group)if index<len(part['features'])]
                vectors=torch.from_numpy(np.stack([group[i][1]['features'][index]for i in active]))
                logits,values=model(vectors);top=logits.topk(2,dim=-1).values
                for j in torch.nonzero(top[:,0]-top[:,1]<1e-4).flatten().tolist():logits[j],values[j]=model(vectors[j])
                probabilities=logits.softmax(-1);logps=logits.log_softmax(-1)
                for j,i in enumerate(active):
                    row,part,result=group[i];action=int(part['action'][index])
                    assert abs(float(values[j])-float(part['value'][index]))<1e-5
                    if part['stochastic'][index]:
                        selected=int(torch.multinomial(probabilities[j],1,generator=generators[i]))
                        assert selected==action,(row['seed'],index,'sampling RNG mismatch')
                        error=abs(float(logps[j,action])-float(part['log_prob'][index]))
                        result['max_log_probability_error']=max(result['max_log_probability_error'],error)
                        result['sampling_draws_exact']+=1
                        assert error<1e-4,(row['seed'],index,error)
                    else:assert int(logits[j].argmax())==action,(row['seed'],index,'greedy mismatch')
        results=[result for _,_,result in group]
        assert all(r['sampling_draws_exact']==r['stochastic_probabilities_checked']for r in results)
        save_json(args.out/f'panel-{panel}.json',{'checkpoint_sha256':sha256(args.source/'initial.ts'),'episodes':results,
            'scope':'all natural native events and rewards checked; exact original8episode cohort order,CPU2,shrink as recorded episodes end; every original RNG draw replayed; unchanged1e-4 probability gate'})
        all_results.extend(results)
        print('original cohort fully reaudited',panel,sum(r['decisions']for r in results),
              'maxlogp',max(r['max_log_probability_error']for r in results),flush=True)
    save_json(args.out/'verification.json',{'checkpoint_sha256':sha256(args.source/'initial.ts'),'episodes':all_results,
        'decisions':sum(r['decisions']for r in all_results),'sampling_draws':sum(r['sampling_draws_exact']for r in all_results),
        'maximum_log_probability_error':max(r['max_log_probability_error']for r in all_results),
        'probability_threshold_unchanged':1e-4,'arithmetic_audit':'.tmp_v1321_sparse_binary_audit_v2_20261201/verification.json',
        'scope':'reconstruct actual floating-point inference cohorts rather than compare to a different GEMM shape; original CPU1batch512 failure retained; no change to final greedy audit or game data'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('.tmp_v1325_preserved_binary_sampling_20261201'))
    p.add_argument('--out',type=Path,required=True);main(p.parse_args())
