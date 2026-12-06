"""Recover only missing candidate evaluations using immutable Python sources."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
FROZEN=ROOT/'.tmp_v1129_frozen_python_runtime_20261130'
sys.path.insert(0,str(FROZEN))

import numpy as np
import torch
from tools.rl.v1107_diverse_teacher_training import GeometryTeacherPolicy,REFERENCE,BINARY,RECIPE
from tools.rl.v1120_mpc_distillation import MPCDistilledPolicy
from tools.rl.v1005_phase_policy import export_phase
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v912_normal_campaign import summary
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv
from touhou_rl.training_arena.logic import sha256


def wait_json(path,deadline):
    while not path.exists():
        if time.monotonic()>deadline:raise TimeoutError(f'actual prerequisite not finished: {path}')
        time.sleep(10)
    return json.loads(path.read_text())


def main(args):
    args.out.mkdir(exist_ok=False);torch.set_num_threads(1)
    shutil.copy2(__file__,args.out/'runner_source.py')
    frozen_manifest=json.loads((FROZEN/'manifest.json').read_text())
    for item in frozen_manifest['files']:
        assert sha256(FROZEN/item['path'])==item['sha256']
    deadline=time.monotonic()+3600
    for path in args.wait_for:wait_json(path,deadline)
    update=wait_json(args.source/'update.json',deadline)
    saved=torch.load(args.source/'optimizer.pt',map_location='cpu',weights_only=False)
    plan=json.loads((args.source/'plan.json').read_text())
    assert saved['steps']==update['optimizer_steps']==plan['optimizer_steps']
    assert saved['plan_sha256']==sha256(args.source/'plan.json')
    with np.load(args.source/'dataset.npz',allow_pickle=False) as data:
        tx=torch.from_numpy(data['features'].copy());phases=data['phase_ids'].tolist()
    base=torch.jit.load(str(REFERENCE)).state_dict()
    assert all(torch.equal(v,saved['model']['base.'+k]) for k,v in base.items())
    factory=MPCDistilledPolicy if args.policy=='mpc' else GeometryTeacherPolicy
    manifest=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text())
    assert manifest['usable'];seeds=manifest['training_roots']
    prefixes={r['seed']:(Path(r['folder']),REFERENCE) for r in manifest['prefixes']}
    records=[wait_json(path,deadline) for path in args.existing_records]
    for record in records:
        assert record['checkpoint_sha256']==sha256(record['checkpoint'])
        assert len(record['episodes'])==128 and {r['seed'] for r in record['episodes']}==set(seeds)
    save_json(args.out/'plan.json',{'source':str(args.source),'optimizer_sha256':sha256(args.source/'optimizer.pt'),
              'optimizer_steps':saved['steps'],'frozen_runtime_manifest_sha256':sha256(FROZEN/'manifest.json'),
              'policy':args.policy,'scope_modes':args.scopes,'radius':args.radius,'existing_records':[str(p) for p in args.existing_records],
              'scope':'same actual saved learned weights; export/evaluate missing scope in new paths; no repeated training or final seeds'})
    for index,scope in enumerate(args.scopes):
        folder=args.out/f'candidate-{index}';folder.mkdir()
        actor=factory(phases,tx,args.radius,scope)
        state=actor.state_dict();state.update({k:v for k,v in saved['model'].items() if k!='radii'});actor.load_state_dict(state)
        checkpoint=folder/'policy.ts';export_phase(actor,checkpoint)
        exported=torch.jit.load(str(checkpoint)).state_dict()
        assert all(torch.equal(value,exported[key]) for key,value in saved['model'].items() if key!='radii')
        rows=[]
        for start in range(0,len(seeds),8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',folder/'training',seeds[start:start+8],checkpoint,
                        RECIPE,env_class=PhaseLogicEnv,warm_prefixes=prefixes))
            save_json(folder/'progress.json',{'summary':summary(rows)})
        record={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'scope_mode':scope,'radius':args.radius,
                'episodes':rows,'summary':summary(rows),'purpose':'all128 exposed training roots; frozen-source export recovery'}
        records.append(record);save_json(folder/'results.json',record)
    selected=max(records,key=lambda r:r['summary']['normal_clears'])
    save_json(args.out/'selection.json',{'selected':selected['checkpoint'],'candidates':records,'training_only':True})
    development=None
    if args.develop and selected['summary']['normal_clears']>=manifest['reference_training_summary']['normal_clears']:
        roots=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'];rows=[]
        for start in range(0,32,8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',args.out/'development',roots[start:start+8],selected['checkpoint'],RECIPE,env_class=PhaseLogicEnv))
            save_json(args.out/'development-progress.json',{'summary':summary(rows)})
        development={'episodes':rows,'summary':summary(rows)}
    save_json(args.out/'results.json',{'selected':selected['checkpoint'],'selected_sha256':selected['checkpoint_sha256'],
              'training_summary':selected['summary'],'development':development,'goal_complete':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--policy',choices=('geometry','mpc'),required=True)
    parser.add_argument('--scopes',type=int,nargs='+',required=True)
    parser.add_argument('--radius',type=float,default=1.)
    parser.add_argument('--existing-records',type=Path,nargs='*',default=[])
    parser.add_argument('--wait-for',type=Path,nargs='*',default=[])
    parser.add_argument('--develop',action='store_true')
    main(parser.parse_args())
