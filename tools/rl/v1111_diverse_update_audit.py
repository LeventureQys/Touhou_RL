"""Recheck the diverse optimizer, frozen prior and exported real inputs."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v1107_diverse_teacher_training import GeometryTeacherPolicy,REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    torch.set_num_threads(1)
    source=args.source
    out=args.out;out.mkdir(exist_ok=False)
    while not (source/'update.json').exists():time.sleep(5)
    plan=json.loads((source/'plan.json').read_text());update=json.loads((source/'update.json').read_text())
    saved=torch.load(source/'optimizer.pt',map_location='cpu',weights_only=False)
    assert saved['steps']==plan['optimizer_steps']==update['optimizer_steps']==args.steps
    assert saved['plan_sha256']==sha256(source/'plan.json')
    steps=[int(state['step']) for state in saved['optimizer']['state'].values()]
    assert steps and all(step==args.steps for step in steps)
    with np.load(source/'dataset.npz',allow_pickle=False) as data:
        tx=torch.from_numpy(data['features'].copy());phases=data['phase_ids'].tolist()
    factory=GeometryTeacherPolicy
    if args.policy=='mpc':
        from tools.rl.v1120_mpc_distillation import MPCDistilledPolicy
        factory=MPCDistilledPolicy
    model=factory(phases,tx);model.load_state_dict(saved['model']);model.eval()
    actor=torch.jit.load(str(source/'raw_policy.ts')).eval()
    assert sha256(source/'raw_policy.ts')==update['checkpoint_sha256']
    exported=actor.state_dict()
    assert saved['model'].keys()==exported.keys() and all(torch.equal(v,exported[k]) for k,v in saved['model'].items())
    prior=torch.jit.load(str(REFERENCE)).eval().state_dict()
    assert all(torch.equal(v,saved['model']['base.'+k]) for k,v in prior.items())
    with torch.inference_mode():
        maximum=max(float((model(chunk)[0]-actor(chunk)[0]).abs().max()) for chunk in tx.split(128))
        assert maximum<=1e-5
    natural=Path('.tmp_v1089_diverse_training_reference_20261130/reference/campaign-36500')
    row=json.loads((natural/'episode.json').read_text());assert sha256(natural/'trajectory.npz')==row['trajectory_sha256']
    with np.load(natural/'trajectory.npz',allow_pickle=False) as data:
        early=torch.from_numpy(data['features'][:4096:2].copy())
    with torch.inference_mode():
        assert not bool(model.active(early).any())
        assert torch.equal(actor(early)[0],model.base(early)[0])
    save_json(out/'verification.json',{'optimizer_steps':args.steps,'optimizer_parameter_states':len(steps),
              'all_saved_exported_tensors_equal':True,'full_frozen_base_equal':True,'teacher_inputs':len(tx),
              'python_script_max_logit_difference':maximum,'actual_early_unchanged_inputs':len(early),
              'checkpoint_sha256':sha256(source/'raw_policy.ts'),'teacher_manifest_sha256':plan['teacher_manifest_sha256'],
              'scope':'real optimizer/export/current-state checks only; not held-out gameplay or final acceptance'})
    print('diverse update verified',len(tx),len(early),maximum,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('.tmp_v1107_diverse_teacher_training_20261130'))
    parser.add_argument('--out',type=Path,default=Path('.tmp_v1111_diverse_update_audit_20261130'))
    parser.add_argument('--steps',type=int,default=6000)
    parser.add_argument('--policy',choices=('geometry','mpc'),default='geometry')
    main(parser.parse_args())
