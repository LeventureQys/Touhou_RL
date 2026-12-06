"""Extract causal stage-five observations from independently replayed handoff runs."""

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
from tools.rl.v1620_reactive_teacher_action_data import gather, read
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from touhou_rl.training_arena.logic import sha256


def main(args):
    identity()
    proof=read(args.source/'verification.json')
    spec=read(args.source/'plan.json')
    protect=read(args.fit/'plan.json')
    assert proof['training_only'] and spec['training_only'] and 0<proof['actual_roots']==len(spec['seeds'])
    assert spec['search_stage']==5 and spec['6B_policy']=='frozen unmodified Phi'
    audited=proof['rows']; campaign_roots=set(spec['seeds'])
    assert len(audited)==len(campaign_roots) and {r['seed'] for r in audited}==campaign_roots
    assert campaign_roots.isdisjoint(protect['protected_never_gradient'])
    assert all(r['all_6B_actions_recomputed_as_unmodified_Phi'] for r in audited)
    rows=[r for r in audited if r['native_clear'] and r['teacher_corrections']>0]
    roots={r['seed'] for r in rows}
    assert roots
    out=args.out
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'training_only':True,'seeds':sorted(roots),'all_audited_roots':sorted(campaign_roots),
              'scope':'terminally verified winning teacher paths with actual corrections',
              'teacher_handoff_sha256':sha256(args.source/'verification.json'),
              'source_sha256':sha256(__file__),'binary_sha256':sha256(BINARY),'Phi_sha256':sha256(REFERENCE),
              'SDL_AUDIODRIVER':'dummy','inputs':'current 576 state features',
              'labels':'future branches, actual teacher choices, handoff resources and actual complete Ending kept separately'})
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs=[pool.submit(gather,(args.source/f"seed-{r['seed']}",out,{**r,'independent_replay_sha256':r['replay_sha256']}),
                          roots,retain_geometry_with_bombs=True) for r in rows]
        shards=[job.result() for job in jobs]
    data={k:np.concatenate([shard[k] for shard in shards]) for k in shards[0]}
    assert (data['stage']==5).all() and set(data['seed'])==roots
    by_seed={row['seed']:row for row in rows}
    data['teacher_campaign_clear']=np.array([by_seed[s]['native_clear'] for s in data['seed']],bool)
    data['Phi_campaign_clear']=np.array([by_seed[s]['Phi_clear'] for s in data['seed']],bool)
    data['teacher_6B_entry_lives_Bomb']=np.array([by_seed[s]['6B_entry_lives_Bomb'] for s in data['seed']],np.int16)
    data['Phi_6B_entry_lives_Bomb']=np.array([by_seed[s]['Phi_6B_entry_lives_Bomb'] for s in data['seed']],np.int16)
    file=out/'local_actions.npz'
    np.savez_compressed(file,**data)
    configs=list(out.glob('shards/*/game/th08.cfg'))
    assert len(configs)==len(roots)
    for cfg in configs:
        values=decode(cfg)
        assert all(values.get(k)==0 for k in FIELDS),cfg
    picks=data['teacher_selected_action']; positive_bomb=data['features'][:,3]>0
    summary={'training_only':True,'gradient_updates':0,'actual_origins':len(picks),'actual_short_native_queries':data['physical_action'].size,
             'excluded_audited_roots':sorted(campaign_roots-roots),
             'actual_zero_Bomb_origins':int((~positive_bomb).sum()),'actual_committed_actions':int((picks>=0).sum()),
             'actual_committed_zero_Bomb_actions':int(((picks>=0)&~positive_bomb).sum()),
             'actual_positive_Bomb_origins':int(positive_bomb.sum()),'new_teacher_rescue_roots':proof['rescues'],
             'private_audio_configs_muted':len(configs),'per_seed_origins':{str(s):int((data['seed']==s).sum()) for s in sorted(roots)},
             'data_sha256':sha256(file)}
    save_json(out/'verification.json',summary)
    print('verified stage-five handoff training labels',summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','fit','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
