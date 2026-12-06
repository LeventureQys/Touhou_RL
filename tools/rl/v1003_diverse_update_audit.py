"""Audit the full first diverse PPO batch and its actual optimizer checkpoint."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v990_fast_rollout_audit import audit
from touhou_rl.training_arena.logic import sha256


def main(args):
    source=args.source;out=args.out
    out.mkdir(exist_ok=False);shutil.copy2(__file__,out/'runner_source.py')
    shutil.copy2(Path(__file__).with_name('v990_fast_rollout_audit.py'),out/'rollout_audit_source.py')
    record=json.loads((source/'round-1.json').read_text())
    initial=torch.jit.load(str(source/'initial.ts'),map_location='cpu').state_dict()
    snapshot=torch.load(source/'optimizer-1.pt',map_location='cpu',weights_only=True)
    exported=torch.jit.load(str(source/'policy-1.ts'),map_location='cpu').state_dict()
    assert snapshot['round']==1 and snapshot['plan_sha256']==sha256(source/'plan.json')
    assert record.get('sha256',record.get('checkpoint_sha256'))==sha256(source/'policy-1.ts')
    assert set(initial)==set(snapshot['model'])==set(exported)
    assert all(torch.equal(exported[k],value) for k,value in snapshot['model'].items())
    assert all(torch.equal(initial[k],value) for k,value in snapshot['model'].items() if k.startswith('base.'))
    changed={prefix:sum(float((value-initial[key]).square().sum()) for key,value in snapshot['model'].items() if key.startswith(prefix)) for prefix in ['context.','adjustment.','critic.']}
    assert changed['adjustment.']>0 and changed['critic.']>0
    steps={int(value['step']) for value in snapshot['optimizer']['state'].values()}
    assert steps=={record['update']['optimizer_steps']}
    plan=json.loads((source/'plan.json').read_text())
    seeds=plan['training_roots'][:32]
    rows=[audit(source/'sample-1'/f'campaign-{seed}',source/'initial.ts',1024) for seed in seeds]
    assert sum(r['decisions'] for r in rows)==record['update']['native_decisions']
    assert sum(r['stochastic_probabilities_checked'] for r in rows)==record['update']['stochastic_on_policy_decisions']
    result={'source':str(source),'round_record_sha256':sha256(source/'round-1.json'),'checkpoint_sha256':sha256(source/'policy-1.ts'),
            'optimizer_sha256':sha256(source/'optimizer-1.pt'),'optimizer_steps':sorted(steps),'frozen_base_equal':True,'export_parameters_equal':True,
            'squared_parameter_changes':changed,'episodes':rows,'decisions':sum(r['decisions'] for r in rows),'rng_draws':sum(r['sampling_draws_exact'] for r in rows),
            'scope':'full actual training batch, event rewards, on-policy probabilities and optimizer/export identity; not independent clear-rate acceptance'}
    save_json(out/'verification.json',result)
    print('diverse first update audited',result['decisions'],result['rng_draws'],steps,changed,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('.tmp_v989_diverse_normal_ppo_20261130'))
    parser.add_argument('--out',type=Path,default=Path('.tmp_v1003_diverse_update_audit_20261130'))
    main(parser.parse_args())
