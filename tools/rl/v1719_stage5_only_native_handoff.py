"""Test whether real stage-five repairs suffice when 6B uses unmodified Phi."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl import v1693_low_stock_teacher_takeover as takeover
from touhou_rl.training_arena.logic import sha256

SEEDS=(38906,38908,38911)
ADDITIONAL=(38907,38909,38910,38912)


def run(source,out,seed):
    result=takeover.run(5,source,out,seed=seed,repair_until_stage=7)
    plan=read(out/'plan.json')
    assert plan['mpc_from_stage']==5 and plan['mpc_until_stage_exclusive']==7
    episode=read(out/'episode.json')
    assert episode['visited_stages'] in ([0,1,2,4,5],[0,1,2,4,5,7])
    with np.load(out/'trajectory.npz',allow_pickle=False) as trace:
        stage=trace['stage']; corrected=trace['teacher_corrected'].astype(bool)
        assert (stage[corrected]==5).all()
        ending=stage==7
        assert bool(ending.any()) == (7 in episode['visited_stages']) and not corrected[ending].any()
        features=trace['features'][ending]
        actions=trace['action'][ending]
    torch.set_num_threads(1)
    phi=torch.jit.load(str(REFERENCE)).eval()
    if len(actions):
        assert np.array_equal(canonical_prior(phi,features).argmax(-1),actions)
    return {**result,'all_6B_actions_recomputed_as_unmodified_Phi':True,'checked_6B_controls':len(actions)}


def main(args):
    identity()
    assert sha256(takeover.teacher.BINARY)==takeover.FORK_SHA
    proof=read(args.cohort/'verification.json')
    allocation=read(args.cohort/'plan.json')
    prior=read(args.fit/'plan.json')
    assert allocation['training_only'] and proof['training_only'] and proof['all_reached_6B']
    seeds=ADDITIONAL if args.additional else SEEDS
    assert set(seeds).issubset(allocation['seeds']) and set(seeds).isdisjoint(prior['protected_never_gradient'])
    cases={row['seed']:row for row in proof['rows'] if row['seed'] in seeds}
    assert set(cases)==set(seeds)
    assert {seed for seed,row in cases.items() if row['normal_cleared']}==(set() if args.additional else {38908})
    for row in cases.values():
        path=Path(row['source'])
        assert sha256(path/'episode.json')==row['record_sha256']
        assert sha256(path/'trajectory.npz')==row['trajectory_sha256']
    out=args.out
    out.mkdir(exist_ok=False)
    sources=(Path(__file__),Path(takeover.__file__),Path(takeover.teacher.__file__))
    for path in sources:
        shutil.copy2(path,out/path.name)
    save_json(out/'plan.json',{'training_only':True,'seeds':seeds,'before_stage5_copy_actual_natural_prefix':True,
              'search_stage':5,'6B_policy':'frozen unmodified Phi','ordinary_sha256':sha256(BINARY),'fork_sha256':takeover.FORK_SHA,
              'Phi_sha256':sha256(REFERENCE),'scope':'earlier resource and trajectory transfer without any new 6B interventions',
              'cohort_proof_sha256':sha256(args.cohort/'verification.json'),'SDL_AUDIODRIVER':'dummy',
              'source_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for p in sources}})
    rows=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        tasks=[pool.submit(run,Path(cases[seed]['source']),out/f'seed-{seed}',seed) for seed in seeds]
        for f in as_completed(tasks):
            result=f.result(); base=cases[result['seed']]
            rows.append({**result,'Phi_clear':base['normal_cleared'],'Phi_6B_entry_lives_Bomb':base['entry_lives_Bomb']})
            save_json(out/'progress.json',{'actual_audited_roots':len(rows)})
    summary={'training_only':True,'gradient_updates':0,'actual_roots':len(rows),'Phi_clears':sum(r['Phi_clear'] for r in rows),
             'stage5_only_teacher_clears':sum(r['native_clear'] for r in rows),
             'rescues':[r['seed'] for r in rows if not r['Phi_clear'] and r['native_clear']],
             'regressions':[r['seed'] for r in rows if r['Phi_clear'] and not r['native_clear']],
             'checked_6B_controls':sum(r['checked_6B_controls'] for r in rows),
             'native_frames':sum(r['actual_frames'] for r in rows),
             'private_audio_configs_muted':sum(r['private_audio_configs_muted'] for r in rows)}
    save_json(out/'verification.json',{**summary,'rows':sorted(rows,key=lambda r:r['seed'])})
    print('opportunity from stage-five-only real repairs',summary,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cohort','fit','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--additional',action='store_true')
    args=parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
