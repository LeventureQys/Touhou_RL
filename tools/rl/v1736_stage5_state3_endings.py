"""Test stage-five state-3 movement across additional natural training prefixes."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1508_early_stage_paired_endings import run_state
from tools.rl.v1509_early_stage_paired_audit import audit, reference, source_arrays
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from tools.rl.v1724_stage5_handoff_screen import registry
from touhou_rl.training_arena.logic import sha256

SEEDS = (38900,38902,38903,38904,38907,38909,38911,38912)
CAUSAL_COUNTERPARTS = (38900,38902,38903,38904,38909)


def origin(path, causal_age=None):
    data = source_arrays(str(path))
    x = data['features']
    live = (data['stage']==5)&(x[:,11]>.5)&(x[:,8]<.5)&(x[:,3]==0)
    starts = np.flatnonzero(live&~np.r_[False,live[:-1]])
    stops = np.flatnonzero(live&~np.r_[live[1:],False])
    if causal_age is None:
        begin,stop = next((int(a),int(b)) for a,b in zip(starts,stops) if b-a>=99)
        i = stop-14
    else:
        begin,stop = next((int(a),int(b)) for a,b in zip(starts,stops) if b-a>=causal_age)
        i = begin+causal_age
    assert begin<=i<=stop and live[i:i+4].all()
    prior = int(data['action'][i])
    assert prior%2==0
    shoot = prior%4
    template = 14*4+shoot
    geometry = x[i,339:393:3]
    alternate = next(int(j)*4+shoot for j in np.argsort(-geometry,kind='stable') if int(j)*4+shoot not in (prior,template))
    arms = {'Phi':None,'hold-Phi8':prior,'geometry8':alternate}
    if template!=prior:
        arms['earlier-teacher-move8'] = template
    return data,i,arms


def run(row, out, causal_age=None):
    source = Path(row['source'])
    episode = read(source/'episode.json')
    assert sha256(source/'episode.json')==row['record_sha256'] and episode['trajectory_sha256']==row['trajectory_sha256']
    assert sha256(source/'trajectory.npz')==episode['trajectory_sha256'] and row['all_physical_actions_equal_reference']
    data,i,arms = origin(source,causal_age)
    rule = ('14 two-frame decisions before end of first long state-3 window in fixed Phi trajectory'
            if causal_age is None else f'first observed zero-Bomb stage-five state-3 age of {causal_age} two-frame decisions')
    run_state(out,source,episode,data,i,reference(),arms=arms,selection=rule)
    results = []
    for name in arms:
        value = audit((out/name,out/f'audit-{name}',True))
        assert value['origin_state']['player_state']==3 and value['native_full576_replayed']
        for cfg in (out/name/'game/th08.cfg',out/f'audit-{name}'/'engine/game/th08.cfg'):
            mute = decode(cfg) or {}
            assert all(mute.get(k)==0 for k in FIELDS),cfg
        results.append(value)
    return {'seed':row['seed'],'source_index':i,'Phi_clear':row['normal_cleared'],'arms':results}


def main(args):
    identity()
    cohort = read(args.cohort/'verification.json')
    parent = read(args.fit/'plan.json')
    seeds = SEEDS if args.causal_age is None else CAUSAL_COUNTERPARTS
    assert cohort['training_only'] and cohort['all_actions_are_frozen_reference']
    assert set(seeds).isdisjoint(parent['protected_never_gradient'])
    panel = registry()
    assert panel==parent['registered_final_panels']
    rows = {r['seed']:r for r in cohort['rows'] if r['seed'] in seeds}
    assert set(rows)==set(seeds) and sum(r['normal_cleared'] for r in rows.values())==4
    out = args.out
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'training_only':True,'seeds':seeds,'checkpoint_sha256':sha256(REFERENCE),'causal_age':args.causal_age,
        'binary_sha256':sha256(BINARY),'cohort_proof_sha256':sha256(args.cohort/'verification.json'),
        'source_sha256':sha256(__file__),'SDL_AUDIODRIVER':'dummy',
        'scope':'training nature prefix, native stage5 state3, one movement eight frames followed by frozen Phi'})
    results = []
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(run,rows[s],out/f'seed-{s}',args.causal_age) for s in seeds]
        for f in as_completed(futures):
            results.append(f.result())
            save_json(out/'progress.json',{'actual_roots':len(results)})
    assert registry()==panel
    arms = [(r,a) for r in results for a in r['arms']]
    rescue = [(r['seed'],a['arm']) for r,a in arms if a['normal_cleared'] and not r['Phi_clear']]
    regress = [(r['seed'],a['arm']) for r,a in arms if not a['normal_cleared'] and r['Phi_clear']]
    summary = {'training_only':True,'gradient_updates':0,'actual_roots':len(results),'actual_native_full_replays':len(arms),
        'actual_controls':sum(a['decisions'] for _,a in arms),'private_audio_configs_muted':2*len(arms),
        'rescues':rescue,'regressions':regress}
    save_json(out/'verification.json',{**summary,'rows':sorted(results,key=lambda r:r['seed'])})
    print('stage-five state-3 action endings',summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort','fit','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--causal-age',type=int,choices=(115,))
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
