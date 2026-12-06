"""Independently audit real terminal-outcome PPO weights and saved Adam state."""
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
from tools.rl.v1308_stable_binary_policy import StableBinaryCampaignPolicy as BinaryCampaignPolicy
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False);shutil.copy2(__file__,args.out/Path(__file__).name);torch.set_num_threads(1)
    deadline=time.monotonic()+21600
    while not (args.source/'update.json').exists():
        if (args.source/'execution_failure.json').exists():
            print('source execution stopped before update; no optimizer audit claimed',flush=True);return 2
        if time.monotonic()>deadline:raise TimeoutError('actual completed PPO update required')
        time.sleep(10)
    plan=json.loads((args.source/'plan.json').read_text());update=json.loads((args.source/'update.json').read_text())
    saved=torch.load(args.source/'optimizer.pt',map_location='cpu',weights_only=False)
    assert saved['plan_sha256']==sha256(args.source/'plan.json')
    assert saved['steps']==update['metrics']['optimizer_steps']
    assert plan['reward_objective']=='full_clear_probability'and plan['gamma']==plan['gae_lambda']==1.
    assert set(plan['training_roots'])==set(range(36700,36716))
    seed=Path(plan['seed_checkpoint']);assert sha256(seed)==plan['seed_checkpoint_sha256']
    initial=torch.jit.load(str(args.source/'initial.ts')).eval()
    exported=torch.jit.load(str(args.source/'policy.ts')).eval()
    assert sha256(args.source/'policy.ts')==update['checkpoint_sha256']
    assert exported.state_dict().keys()==saved['model'].keys()
    assert all(torch.equal(v,saved['model'][k])for k,v in exported.state_dict().items())
    frozen=[k for k in saved['model']if k.startswith(('base.','inner.'))]
    assert frozen and all(torch.equal(saved['model'][k],initial.state_dict()[k])for k in frozen)
    changed=[k for k,v in saved['model'].items()if not torch.equal(v,initial.state_dict()[k])]
    assert any(k.startswith(('context.','classifier.'))for k in changed)
    assert any(k.startswith(('value_context.','critic.'))for k in changed)
    states=saved['optimizer']['state'];assert states and {int(v['step'])for v in states.values()}=={saved['steps']}
    assert all(torch.isfinite(v['exp_avg']).all()and torch.isfinite(v['exp_avg_sq']).all()for v in states.values())
    onpolicy=json.loads((args.source/'on-policy-audit/verification.json').read_text())
    assert onpolicy['checkpoint_sha256']==sha256(args.source/'initial.ts')and len(onpolicy['episodes'])==16
    assert {r['seed']for r in onpolicy['episodes']}==set(plan['training_roots'])
    for row in onpolicy['episodes']:
        folder=Path(row['source']);assert sha256(folder/'episode.json')==row['record_sha256']
    guard=args.source/'onpolicy_gpu_verification.json'
    check=json.loads(guard.read_text());assert check['all_checked_before_update'] and check['mismatches']==0 and check['maximum_cuda_log_probability_error']<1e-4
    assert check['checkpoint_sha256']==onpolicy['checkpoint_sha256']
    actor=BinaryCampaignPolicy(seed).eval();actor.load_state_dict(saved['model'])
    with np.load('.tmp_v1276_incremental_campaign_teacher_data_20261130/teacher_actions.npz',allow_pickle=False)as d:
        chunks=[d['features'][d['changed']].copy()]
    for root in plan['training_roots']:
        with np.load(args.source/'sample'/f'campaign-{root}'/'trajectory.npz',allow_pickle=False)as d:
            indices=np.linspace(0,len(d['features'])-1,512).astype(int)
            chunks.append(d['features'][indices].copy())
    x=torch.from_numpy(np.concatenate(chunks));different=0;maximum=0.;greedy_changes=0
    with torch.no_grad():
        for values in x.split(64):
            py,pv=actor(values);ts,tv=exported(values);old=initial(values)[0]
            assert torch.allclose(py,ts,atol=1e-5)and torch.allclose(pv,tv,atol=1e-5)
            assert bool(((tv>=0)&(tv<=1)).all())
            different+=int((py.argmax(-1)!=ts.argmax(-1)).sum())
            maximum=max(maximum,float((py-ts).abs().max()))
            greedy_changes+=int((old.argmax(-1)!=ts.argmax(-1)).sum())
    assert different==0
    save_json(args.out/'verification.json',{'actual_optimizer_steps':saved['steps'],'optimizer_parameter_states':len(states),
        'all_adam_step_counters_equal':True,'all_frozen_expert_tensors_equal':True,'all_exported_tensors_equal':True,
        'checkpoint_sha256':sha256(args.source/'policy.ts'),'source_optimizer_sha256':sha256(args.source/'optimizer.pt'),
        'changed_parameter_tensors':changed,'real_training_input_rows':len(x),'python_jit_action_mismatches':different,
        'maximum_logit_difference':maximum,'observed_greedy_action_changes_after_PPO':greedy_changes,
        'onpolicy_full_native_decisions_audited':onpolicy['decisions'],'onpolicy_sampling_draws_recomputed':onpolicy['sampling_draws'],
        'all_actual_cuda_probabilities_prechecked':True,'scope':'actual saved terminal1/0 PPO, native CPU stochastic behavior and CUDA on-policy probabilities, frozen experts and export; not a native development score or final acceptance'})
    print('binary terminal PPO independently audited',saved['steps'],len(x),'realinputs,greedychanges',greedy_changes,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('.tmp_v1309_stable_binary_ppo_20261201'))
    p.add_argument('--out',type=Path,required=True)
    sys.exit(main(p.parse_args()))
