"""Collect a new, preallocated natural campaign cohort for early-stage training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1454_group_macro_audit import audit
from tools.rl.v1539_retention_new_validation import PHI, PROTOCOL as INDEP
from tools.rl.v1541_west8_trigger_endings import BINARY, GAME_HASHES, REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL, REGISTRY
from tools.rl.v1571_expand_stage5_training_cohort import rollout
from touhou_rl.training_arena.logic import sha256

SEEDS=tuple(range(37700,37732))


def read(path):
    return json.loads(path.read_text())


def check(out,seed):
    torch.set_num_threads(1)
    source=out/'natural'/f'campaign-{seed}'
    target=out/'audit'/source.name
    full=seed in (SEEDS[0],SEEDS[-1])
    r=audit(source,PHI,target,replay=full)
    ep=read(source/'episode.json')
    assert ep['seed']==seed and ep['natural_start'] and ep['warm_prefix'] is None and not ep['continues']
    assert r['all_actual72_inputs_equal'] and r['all_option_memory_equal'] and r['native_events_and_terminal_reward_equal']
    assert ep['normal_cleared']==r['normal_cleared']
    if full:
        assert r['all_replayed576_equal'] and r['native_final_equal']
    with np.load(source/'trajectory.npz',allow_pickle=False) as z:
        assert not z['option'].any() and np.array_equal(z['action'],z['reference_action'])
    return {'seed':seed,'source':str(source),'normal_cleared':r['normal_cleared'],'record_sha256':sha256(source/'episode.json'),
        'trajectory_sha256':ep['trajectory_sha256'],'all_action_audit_sha256':sha256(target/'verification.json'),
        'decisions':r['decisions'],'full576_native_replay':full,'all_physical_actions_equal_reference':True}


def main(a):
    identity()
    protected=set(read(PROTOCOL)['development_roots'])
    protected.update(read(INDEP/'protocol.json')['new_validation_roots_never_gradient_or_model_selection'])
    plans=(a.existing/'plan.json',a.independent1/'plan.json',a.independent2/'plan.json')
    for path in plans:
        p=read(path); protected.update(p['seeds']); protected.update(p.get('known_seeds_excluded_from_allocation',[]))
    panels={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    for file in panels:
        protected.update(read(REGISTRY/file)['seeds'])
    assert set(SEEDS).isdisjoint(protected)
    torch.set_num_threads(1)
    phi,reference=(torch.jit.load(str(x)).eval() for x in (PHI,REFERENCE))
    assert not phi.enabled and all(torch.equal(v,phi.reference.state_dict()[k]) for k,v in reference.state_dict().items())
    a.out.mkdir(exist_ok=False)
    (a.out/'audit').mkdir()
    shutil.copy2(__file__,a.out/Path(__file__).name)
    checkpoint=sha256(PHI)
    save_json(a.out/'plan.json',{'role':'gradient training only, preallocated before new natural observation',
        'seeds':SEEDS,'disjoint_from_development_validation_and_final':True,'known_seeds_excluded_from_allocation':sorted(protected),
        'binary_sha256':sha256(BINARY),'game_sha256':GAME_HASHES,'checkpoint_sha256':checkpoint,'reference_sha256':sha256(REFERENCE),
        'source_sha256':sha256(__file__),'reservation_proofs':{str(p):sha256(p) for p in plans},'SDL_AUDIODRIVER':'dummy',
        'final_registry_before_run':panels,'no_resource_injection':True,'natural_cold_start':True})
    rows=[]
    ctx=multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2,mp_context=ctx) as runners, ProcessPoolExecutor(max_workers=3,mp_context=ctx) as auditors:
        for begin in range(0,len(SEEDS),8):
            assert sha256(PHI)==checkpoint
            seeds=SEEDS[begin:begin+8]
            bases=[row for batch in runners.map(rollout,((a.out/'natural',list(seeds[:4])),(a.out/'natural',list(seeds[4:])))) for row in batch]
            assert {r['seed'] for r in bases}==set(seeds)
            futures=[auditors.submit(check,a.out,s) for s in seeds]
            rows.extend(f.result() for f in futures)
            save_json(a.out/'progress.json',{'actual_audited_games':len(rows),'full_normal_clears':sum(r['normal_cleared'] for r in rows)})
    assert {p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}==panels
    assert tuple(r['seed'] for r in rows)==SEEDS
    save_json(a.out/'verification.json',{'training_only':True,'actual_audited_games':len(rows),'complete_normal_clears':sum(r['normal_cleared'] for r in rows),
        'actual_controls':sum(r['decisions'] for r in rows),'all_actions_are_frozen_reference':True,
        'full576_native_replays':sum(r['full576_native_replay'] for r in rows),'final_registry_unchanged':True,'rows':rows})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('existing','independent1','independent2','out'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
