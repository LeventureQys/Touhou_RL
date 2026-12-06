"""Independently check saved forecast optimizer, frozen reference and real-input exports."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False);torch.set_num_threads(1)
    if args.resource:
        from tools.rl.v1165_resource_collision_policy import ResourceCollisionPolicy as Policy
    elif args.dual:
        from tools.rl.v1149_dual_collision_policy import DualCollisionForecastPolicy as Policy
    else:
        from tools.rl.v1139_collision_policy import CollisionForecastPolicy as Policy
    plan=json.loads((args.source/'plan.json').read_text());update=json.loads((args.source/'update.json').read_text())
    saved=torch.load(args.source/'optimizer.pt',map_location='cpu',weights_only=False)
    assert saved['plan_sha256']==sha256(args.source/'plan.json')
    assert saved['steps']==plan['optimizer_steps']==update['optimizer_steps']
    states=saved['optimizer']['state'];steps=[int(v['step']) for v in states.values()]
    assert states and set(steps)=={saved['steps']}
    assert all(torch.isfinite(v['exp_avg']).all() and torch.isfinite(v['exp_avg_sq']).all() for v in states.values())
    assert any(torch.count_nonzero(v['exp_avg']) for v in states.values())
    reference=torch.jit.load(str(REFERENCE),map_location='cpu').eval()
    assert plan['reference_sha256']==sha256(REFERENCE)
    assert all(torch.equal(v,saved['model']['base.'+k]) for k,v in reference.state_dict().items())
    actor=Policy(REFERENCE,sha256(REFERENCE),plan['allowed_phases']);actor.load_state_dict(saved['model']);actor.eval()
    jit=torch.jit.load(str(args.source/'raw_policy.ts'),map_location='cpu').eval()
    assert jit.state_dict().keys()==saved['model'].keys()
    assert all(torch.equal(v,saved['model'][k]) for k,v in jit.state_dict().items())
    meta=json.loads((args.data/'manifest.json').read_text())
    assert sha256(args.data/'manifest.json')==plan['data_manifest_sha256']
    arrays=[]
    for name in ('baseline','macros'):
        path=args.data/(name+'.npz');assert sha256(path)==meta[name+'_sha256']
        with np.load(path,allow_pickle=False) as data:arrays.append(data['features'].copy()[:2048 if name=='baseline' else None])
    inputs=torch.from_numpy(np.concatenate(arrays));differences=0;maximum=0.
    with torch.inference_mode():
        for batch in inputs.split(64):
            py,pyv=actor(batch);ts,tsv=jit(batch)
            assert torch.allclose(py,ts,atol=1e-5) and torch.allclose(pyv,tsv,atol=1e-5)
            differences+=int((py.argmax(-1)!=ts.argmax(-1)).sum());maximum=max(maximum,float((py-ts).abs().max()))
    assert differences==0
    save_json(args.out/'verification.json',{'source':str(args.source),'source_plan_sha256':sha256(args.source/'plan.json'),
              'optimizer_sha256':sha256(args.source/'optimizer.pt'),'checkpoint_sha256':sha256(args.source/'raw_policy.ts'),
              'actual_optimizer_steps':saved['steps'],'optimizer_parameter_states':len(states),'all_adam_step_counters_equal':True,
              'frozen_reference_all_tensors_equal':True,'all_exported_tensors_equal':True,'real_input_rows':len(inputs),
              'python_jit_action_mismatches':differences,'maximum_logit_difference':maximum,
              'scope':'saved update and actual-input export verification only, not held-out accuracy or fullgame acceptance'})
    print('forecast saved update audit passed',args.source,saved['steps'],len(inputs),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--dual',action='store_true')
    parser.add_argument('--resource',action='store_true')
    main(parser.parse_args())
