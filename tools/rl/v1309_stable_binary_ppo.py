"""Use stable gate arithmetic and verify adoption of the16 real source rollouts."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v1301_binary_campaign_ppo as pipeline
from tools.rl.v1308_stable_binary_policy import StableBinaryCampaignPolicy
from touhou_rl.training_arena.logic import sha256

ORIGINAL=Path('.tmp_v1301_binary_campaign_ppo_20261201')
native_batch=pipeline.batch_campaigns
native_update=pipeline.update
native_save=pipeline.save_json
RUN=None


def save(path,value):
    if path.name=='plan.json':
        value={**value,'gate_precision':'float64 trainable context/classifier/critic; frozen experts and output remainfloat32',
               'rollout_adoption':'same16 actual original rollouts, byte-identical trajectories; original_behavior retained; require original strict CPU1/RNG and actualCUDA probability gates before update',
               'original_sampling_source':str(ORIGINAL),'wrapper_sha256':sha256(Path(__file__))}
    native_save(path,value)
    if RUN is not None and not(RUN/'v1309_stable_binary_ppo.py').exists():
        shutil.copy2(__file__,RUN/'v1309_stable_binary_ppo.py')
        shutil.copy2(ROOT/'tools/rl/v1308_stable_binary_policy.py',RUN/'v1308_stable_binary_policy.py')


def batch(binary,game,out,seeds,checkpoint,recipe,*args,**kwargs):
    if kwargs.get('mode')!='sample':
        return native_batch(binary,game,out,seeds,checkpoint,recipe,*args,**kwargs)
    rows=[]
    for seed in seeds:
        source=ORIGINAL/'sample'/f'campaign-{seed}'
        row=json.loads((source/'episode.json').read_text())
        assert row['mode']=='sample'and row['warm_prefix']is None and row['sampling_temperature']==1.
        assert row['checkpoint_sha256']==sha256(ORIGINAL/'initial.ts')
        assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
        folder=Path(out)/f'campaign-{seed}';folder.mkdir(parents=True,exist_ok=False)
        shutil.copy2(source/'trajectory.npz',folder/'trajectory.npz')
        row['original_behavior']={'source':str(source),'source_record_sha256':sha256(source/'episode.json'),
            'checkpoint_sha256':row['checkpoint_sha256'],'trajectory_sha256':row['trajectory_sha256'],
            'status':'real native source unchanged; adopted precision variant must pass all probability and RNG checks before PPO'}
        row['checkpoint_sha256']=sha256(checkpoint)
        if 'checkpoint'in row:row['checkpoint']=str(checkpoint)
        row['actor_probability_equivalence_tolerance']=1e-4
        native_save(folder/'episode.json',row);rows.append(row)
    return rows


def update(actor,optimizer,folders,temperature,*args,**kwargs):
    assert temperature==1. and kwargs['reward_objective']=='full_clear_probability'
    actual=sampled=mismatches=0;maximum=0.;sources=[]
    with torch.no_grad():
        for folder in folders:
            row=json.loads((folder/'episode.json').read_text())
            original=Path(row['original_behavior']['source'])
            assert sha256(original/'episode.json')==row['original_behavior']['source_record_sha256']
            assert sha256(folder/'trajectory.npz')==row['original_behavior']['trajectory_sha256']
            with np.load(folder/'trajectory.npz',allow_pickle=False)as d:
                x=d['features'].copy();actions=d['action'].copy();mask=d['stochastic'].copy().astype(bool);old=d['log_prob'].copy()
            for start in range(0,len(x),512):
                end=start+512;values=torch.from_numpy(x[start:end]).cuda();logits,_=actor(values)
                selected=torch.from_numpy(actions[start:end]).long().cuda();active=torch.from_numpy(mask[start:end]).cuda()
                logp=logits.log_softmax(-1).gather(-1,selected[:,None]).squeeze(-1)
                if bool(active.any()):
                    error=(logp[active]-torch.from_numpy(old[start:end]).cuda()[active]).abs()
                    maximum=max(maximum,float(error.max()));mismatches+=int((error>1e-4).sum());sampled+=int(active.sum())
                actual+=len(values)
            sources.append({'path':str(folder),'episode_sha256':sha256(folder/'episode.json'),
                            'original_behavior':row['original_behavior']})
    assert mismatches==0 and maximum<1e-4,(mismatches,maximum)
    native_save(RUN/'onpolicy_gpu_verification.json',{'checkpoint_sha256':sha256(RUN/'initial.ts'),'actual_native_decisions':actual,
        'actual_stochastic_probabilities_checked':sampled,'maximum_cuda_log_probability_error':maximum,'mismatches':mismatches,
        'all_checked_before_update':True,'sources':sources,
        'scope':'original16 real source trajectories adopted only after unchanged1e-4 CPU1/RNG audit and actualCUDA probability equivalence; no new native episodes or exact-logit claim'})
    return native_update(actor,optimizer,folders,temperature,*args,**kwargs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();RUN=args.out
    pipeline.BinaryCampaignPolicy=StableBinaryCampaignPolicy
    pipeline.batch_campaigns=batch;pipeline.update=update;pipeline.save_json=save
    try:pipeline.main(args)
    except Exception as error:
        if RUN.is_dir():native_save(RUN/'execution_failure.json',{'error':repr(error),'goal_complete':False,
            'scope':'strict numerical or execution failure retained; no threshold relaxation, source trajectories unchanged'})
        raise
