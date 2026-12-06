"""Resume verified real source PPO with autograd-safe numerical canonicalization."""
import argparse
from pathlib import Path
import shutil
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v1313_verified_binary_ppo_resume as pipeline
from tools.rl.v1315_trainable_binary_policy import TrainableBinaryCampaignPolicy
from tools.rl.v1300_binary_campaign_policy import BinaryCampaignPolicy
from touhou_rl.training_arena.logic import sha256

native_save=pipeline.save_json
RUN=None


def save(path,value):
    if path.name=='plan.json':
        value={**value,'model_source':'tools/rl/v1315_trainable_binary_policy.py',
               'model_source_sha256':sha256(ROOT/'tools/rl/v1315_trainable_binary_policy.py'),
               'autograd_fix':'clone logits/value before canonical row writes; no numerical policy change',
               'original1313_status':'first backward failed before optimizer.step; no prior SGD or checkpoint reused'}
    native_save(path,value)
    if RUN is not None and not(RUN/'v1316_trainable_binary_ppo.py').exists():
        shutil.copy2(__file__,RUN/'v1316_trainable_binary_ppo.py')
        shutil.copy2(ROOT/'tools/rl/v1315_trainable_binary_policy.py',RUN/'v1315_trainable_binary_policy.py')


def regression(out):
    out.mkdir(exist_ok=False);torch.set_num_threads(1);torch.manual_seed(1316)
    seed=pipeline.SEED;initial=torch.jit.load(str(pipeline.SOURCE/'initial.ts')).eval()
    old=BinaryCampaignPolicy(seed).eval();old.load_state_dict(initial.state_dict())
    fixed=TrainableBinaryCampaignPolicy(seed).eval();fixed.load_state_dict(initial.state_dict())
    source=pipeline.SOURCE/'sample/campaign-36702/trajectory.npz'
    with np.load(source,allow_pickle=False)as d:
        x=d['features'][np.linspace(0,len(d['features'])-1,8192).astype(int)].copy()
    with np.load('.tmp_v1276_incremental_campaign_teacher_data_20261130/teacher_actions.npz',allow_pickle=False)as d:
        positive=d['features'][d['changed']][:64].copy()
    first=None
    with torch.no_grad():
        for begin in range(0,len(x),512):
            values=torch.from_numpy(x[begin:begin+512]);p,q,relative,score=old.components(values)
            a=p.topk(2,dim=-1).values;b=q.topk(2,dim=-1).values
            boundary=(a[:,0]-a[:,1]<1e-4)|(b[:,0]-b[:,1]<1e-4)|((score.sigmoid()-old.seed_threshold).abs()<1e-4)
            if bool(boundary.any()):
                # Cover both a real canonicalization boundary and active choices;
                # early-stage frozen Phi states correctly have no actor gradient.
                first=torch.cat((values[boundary][:1],values[:447],torch.from_numpy(positive)))
                break
    assert first is not None,'real canonicalization branch required for regression'
    old.cuda();fixed.cuda();first=first.cuda()
    with torch.no_grad():
        a,av=old(first);b,bv=fixed(first)
        assert torch.equal(a,b)and torch.equal(av,bv)
    failed=False
    try:
        logits,value=old(first);loss=-logits.log_softmax(-1).amax(-1).mean()+value.mean();loss.backward()
    except RuntimeError as error:
        assert 'inplace'in str(error);failed=True
    assert failed,'must reproduce original saved-sigmoid backward failure'
    logits,value=fixed(first);loss=-logits.log_softmax(-1).amax(-1).mean()+value.mean()
    fixed.zero_grad(set_to_none=True);loss.backward()
    norms={name:float(p.grad.norm())for name,p in fixed.named_parameters()if p.grad is not None}
    assert sum(v for k,v in norms.items()if k.startswith(('context.','classifier.')))>0
    assert sum(v for k,v in norms.items()if k.startswith('critic.'))>0
    assert all(p.grad is None for p in fixed.inner.parameters())
    native_save(out/'verification.json',{'real_input_rows':len(first),'source_trajectory_sha256':sha256(source),
        'original_inplace_failure_reproduced':failed,'fixed_backward_passed':True,'outputs_bitwise_equal_before_update':True,
        'gradient_norms':norms,'frozen_expert_gradients_absent':True,
        'scope':'real CUDA512-or-smaller batch with canonicalization boundary, reproduce old failure and verify fix without policy change'})
    del old,fixed,first;torch.cuda.empty_cache()
    print('real boundary backward regression passed, identical policy outputs',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--regression-out',type=Path,required=True)
    args=p.parse_args();regression(args.regression_out);RUN=args.out
    pipeline.BinaryCampaignPolicy=TrainableBinaryCampaignPolicy;pipeline.save_json=save
    try:pipeline.main(args)
    except Exception as error:
        if RUN.is_dir():native_save(RUN/'execution_failure.json',{'error':repr(error),'goal_complete':False})
        raise
