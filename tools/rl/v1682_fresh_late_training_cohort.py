"""Reserve new training-only natural roots and collect frozen Phi 6B entry trajectories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL,REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import PHI,roll,verify
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from tools.rl.v1680_late_terminal_veto_fit import SCREEN
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import (
    EXPOSED_NON_FINAL_SEEDS, FOLLOWUP_SCREEN_SEEDS, NATURAL_LATE_TRAINING,
    REPLICATION_FOLLOWUP_TRAINING, WIDE_FOLLOWUP_TRAINING,
)

SEEDS=NATURAL_LATE_TRAINING
FOLLOWUP_SEEDS=tuple(range(38900,38916))
STATE3_TRAINING_SEEDS=tuple(range(39600,39616))


def main(args):
    identity()
    if args.replication_followup_training:
        seeds = REPLICATION_FOLLOWUP_TRAINING
    elif args.wide_followup_training:
        seeds = WIDE_FOLLOWUP_TRAINING
    elif args.state3_training:
        seeds = STATE3_TRAINING_SEEDS
    else:
        seeds = FOLLOWUP_SEEDS if args.followup else SEEDS
    locked=read(args.protection/'plan.json')
    protected=set(locked['fitted_roots'])|set(locked['protected_never_gradient'])|set(SCREEN)
    protected.update(read(PROTOCOL)['development_roots'])
    protected.update(FOLLOWUP_SCREEN_SEEDS)
    finals={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    protected.update(s for name in finals for s in read(REGISTRY/name)['seeds'])
    assert set(seeds).issubset(EXPOSED_NON_FINAL_SEEDS) and set(seeds).isdisjoint(protected)
    if args.followup:
        assert locked['locked_screen_seeds']==list(range(38800,38808))
        protected.update(SEEDS)
    if args.state3_training or args.wide_followup_training or args.replication_followup_training:
        protected.update((*SEEDS, *FOLLOWUP_SEEDS, *locked['locked_screen_seeds']))
        if args.wide_followup_training or args.replication_followup_training:
            protected.update(STATE3_TRAINING_SEEDS)
        if args.replication_followup_training:
            protected.update(WIDE_FOLLOWUP_TRAINING)
        assert set(seeds).isdisjoint(protected)
    checkpoint=sha256(PHI)
    args.out.mkdir(exist_ok=False)
    (args.out/'audit').mkdir()
    shutil.copy2(__file__,args.out/Path(__file__).name)
    save_json(args.out/'plan.json',{'training_only':True,'role':'new gradient-only roots, assigned before any native outcomes',
        'seeds':seeds,'disjoint_from_development_validation_and_final':True,'known_seeds_excluded_from_allocation':sorted(protected),
        'Phi_sha256':sha256(REFERENCE),'reference_sha256':sha256(REFERENCE),'checkpoint_sha256':checkpoint,
        'simulator_sha256':sha256(BINARY),'source_sha256':sha256(__file__), 'SDL_AUDIODRIVER':'dummy',
        'registered_final_panels':finals,'source_protection_sha256':sha256(args.protection/'plan.json')})
    rows=[]
    ctx=multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2,mp_context=ctx) as runners, ProcessPoolExecutor(max_workers=3,mp_context=ctx) as audits:
        for j in range(0, len(seeds), 8):
            assert sha256(PHI)==checkpoint
            batch=seeds[j:j+8]
            jobs=[runners.submit(roll,args.out/'Phi',batch[i:i+4],PHI) for i in (0,4)]
            outcomes=[row for job in jobs for row in job.result()]
            assert {row['seed'] for row in outcomes}==set(batch)
            checks=[audits.submit(verify,args.out,'Phi',s,PHI,s in (seeds[0],seeds[-1])) for s in batch]
            for check in checks:
                review=check.result(); seed=review['seed']
                course=args.out/'Phi'/f'campaign-{seed}'
                episode=read(course/'episode.json'); path=course/'trajectory.npz'
                assert episode['checkpoint_sha256']==checkpoint and episode['trajectory_sha256']==sha256(path)
                assert review['actual_changed_controls']==0 and review['option_starts']==0
                with np.load(path,allow_pickle=False) as data:
                    entered=np.flatnonzero(data['stage']==7)
                    if len(entered):
                        x=data['features'][entered[0]]; supply=[int(x[2]*4),int(x[3]*8)]
                    else:
                        supply=None
                rows.append({**review,'source':str(course),'entry_lives_Bomb':supply,
                    'record_sha256':sha256(course/'episode.json'),'trajectory_sha256':episode['trajectory_sha256'],
                    'all_physical_actions_equal_reference':True})
            save_json(args.out/'progress.json',{'audited_games':len(rows),'normal_clears':sum(r['normal_cleared'] for r in rows)})
    assert len(rows)==len(seeds) and finals=={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    files=list(args.out.glob('Phi/campaign-*/game/th08.cfg'))+list(args.out.glob('audit/*/engine/game/th08.cfg'))
    assert len(files)==len(seeds)+2
    for file in files:
        audio=decode(file)
        assert all(audio.get(name)==0 for name in FIELDS)
    result={'training_only':True,'actual_audited_games':len(rows),'complete_normal_clears':sum(r['normal_cleared'] for r in rows),
        'actual_controls':sum(r['decisions'] for r in rows),'all_reached_6B':all(r['entry_lives_Bomb'] is not None for r in rows),
        'all_actions_are_frozen_reference':True,'full576_native_replays':sum(r['native_replayed'] for r in rows),
        'private_audio_configs_muted':len(files),'final_registry_unchanged':True,'gradient_updates':0}
    save_json(args.out/'verification.json',{**result,'rows':rows})
    print('new late training cohort',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('protection','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument('--followup',action='store_true')
    cohort.add_argument('--state3-training',action='store_true')
    cohort.add_argument('--wide-followup-training',action='store_true')
    cohort.add_argument('--replication-followup-training',action='store_true')
    args=parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
