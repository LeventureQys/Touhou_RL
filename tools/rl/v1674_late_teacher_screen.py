"""Audit frozen 6B-only policies from unseen full natural openings."""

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
from tools.rl.v1349_temporal_option_audit import audit
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import PHI, roll
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from tools.rl.v1673_late_teacher_fit import EVALUATION
from tools.rl.v1680_late_terminal_veto_fit import SCREEN
from tools.rl.v1689_late_horizon_auxiliary_fit import SCREEN as HORIZON_SCREEN
from tools.rl.v1697_expanded_final_stage_teacher_fit import SCREEN as EXPANDED_SCREEN, UPDATES as EXPANDED_UPDATES
from tools.rl.v1707_fixed_current_action_fit import MODES as FIXED_ACTION_ARMS, SCREEN as FIXED_SCREEN, TOTAL_UPDATES as FIXED_UPDATES
from tools.rl.v1716_fixed_student_outcome_fit import SCREEN as MEASURED_SCREEN, UPDATES as MEASURED_UPDATES
from touhou_rl.training_arena.logic import sha256


def check(out,name,seed,path,replay,reference_source=None,*,late_defer_frames=8,fixed_current_frames=8):
    source=out/name/f'campaign-{seed}'
    phi=reference_source if reference_source is not None else out/'Phi'/f'campaign-{seed}'
    evidence=out/'audit'/f'{name}-{seed}'
    native=audit(source,path,evidence,replay=replay,late_defer_frames=late_defer_frames,fixed_current_frames=fixed_current_frames)
    assert all(native[k] for k in ('all_actual72_inputs_equal','all_option_memory_equal','native_events_and_terminal_reward_equal'))
    if replay:
        assert native['all_replayed576_equal'] and native['native_final_equal']
    with np.load(source/'trajectory.npz',allow_pickle=False) as trace, np.load(phi/'trajectory.npz',allow_pickle=False) as ref:
        stage=trace['stage']
        early=stage!=7
        old=ref['stage']!=7
        assert (early.sum()==old.sum())
        for key in ('features','action','mask','frame','stage'):
            assert np.array_equal(trace[key][early],ref[key][old]),(seed,name,key,'natural pre-6B equality')
        chosen=trace['option']
        starts=trace['option_decision'].astype(bool)&(chosen>0)
        applied=(trace['action']!=trace['reference_action'])
        assert not np.any(starts&early) and not np.any(applied&early) and not np.any((chosen>0)&(chosen%2==0))
        observed=trace['features'][~early]
        entry={'lives':float(observed[0,2]*4),'Bomb':float(observed[0,3]*8)} if len(observed) else None
        assert (stage==7).sum()==0 or np.array_equal(observed[0],ref['features'][~old][0])
    return {'seed':seed,'policy':name,'native_clear':native['normal_cleared'],'full_native_replay':replay,
        'controls':native['decisions'],'identical_pre6B_controls':int(early.sum()),'entry_resources':entry,
        'intervention_starts':int(starts.sum()),'actual_changed_controls':int(applied.sum()),
        'fixed_current_action_starts':int((starts&~applied).sum()),
        'audit_sha256':sha256(evidence/'verification.json')}


def main(args):
    identity()
    plan=read(args.fit/'plan.json'); proof=read(args.fit/'verification.json')
    assert proof['training_only'] and proof['frozen_Phi']
    if args.measured_ending:
        assert args.veto_base is not None
        selected_seeds=MEASURED_SCREEN
        assert proof['actual_gradient_updates']==MEASURED_UPDATES and plan['locked_screen_seeds']==list(selected_seeds)
        assert sha256(args.veto_base/'include_current.ts')==plan['parent_sha256']
        controls={'Phi':PHI,'parent':args.veto_base/'include_current.ts'}
        candidates=('terminal','measured')
        minimum_rescues=1
    elif args.fixed_current:
        assert args.veto_base is None
        selected_seeds=FIXED_SCREEN
        assert proof['actual_gradient_updates']==FIXED_UPDATES and plan['locked_screen_seeds']==list(selected_seeds)
        assert plan['mode_by_arm']==FIXED_ACTION_ARMS
        controls={'Phi':PHI}
        candidates=tuple(FIXED_ACTION_ARMS)
        minimum_rescues=1
    elif args.expanded_teachers:
        assert args.veto_base is not None
        selected_seeds=EXPANDED_SCREEN
        assert proof['actual_gradient_updates']==EXPANDED_UPDATES and plan['locked_screen_seeds']==list(selected_seeds)
        assert sha256(args.veto_base/'local_risk.ts')==plan['parent_sha256']
        controls={'Phi':PHI,'parent':args.veto_base/'local_risk.ts'}
        candidates=('imitation','local_risk')
        minimum_rescues=1
    elif args.veto_base is None:
        assert not args.horizon
        selected_seeds=EVALUATION
        assert proof['actual_gradient_updates']==4200 and plan['locked_training_screen_seeds']==list(selected_seeds)
        controls={'Phi':PHI}
        candidates=('imitation','local_risk')
        minimum_rescues=2
    else:
        selected_seeds=HORIZON_SCREEN if args.horizon else SCREEN
        expected_updates=8000 if args.horizon else 3200
        assert proof['actual_gradient_updates']==expected_updates and plan['locked_screen_seeds']==list(selected_seeds)
        assert sha256(args.veto_base/'local_risk.ts')==plan['parent_sha256']
        controls={'Phi':PHI,'parent':args.veto_base/'local_risk.ts'}
        candidates=('terminal','horizon') if args.horizon else ('veto','selective','rerank')
        minimum_rescues=1
    assert set(selected_seeds).isdisjoint(plan['fitted_roots']) and set(selected_seeds).issubset(plan['protected_never_gradient'])
    names={**controls,**{name:args.fit/f'{name}.ts' for name in candidates}}
    frozen={name:sha256(path) for name,path in names.items()}
    assert all(frozen[name]==row['checkpoint_sha256'] for name,row in proof['models'].items())
    registry={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    assert set(selected_seeds).isdisjoint(s for name in registry for s in read(REGISTRY/name)['seeds'])
    args.out.mkdir(exist_ok=False)
    (args.out/'audit').mkdir()
    shutil.copy2(__file__,args.out/Path(__file__).name)
    save_json(args.out/'plan.json',{'training_side_selection_only':True,'seeds':selected_seeds,'permanently_no_gradient':True,
        'fit_proof_sha256':sha256(args.fit/'verification.json'),'locked_checkpoints':frozen,'SDL_AUDIODRIVER':'dummy',
        'Phi_sha256':sha256(REFERENCE),'binary_sha256':sha256(BINARY),'registered_final_panels':registry,
        'predeclared_minimum_rescues_with_no_Phi_regressions':minimum_rescues,
        'source_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for p in (Path(__file__),
            ROOT/'tools/rl/v1352_temporal_option_campaigns.py',ROOT/'tools/rl/v1349_temporal_option_audit.py')}})
    rows=[]
    ctx=multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=len(names),mp_context=ctx) as run, ProcessPoolExecutor(max_workers=4,mp_context=ctx) as reviewer:
        for start in (0,4):
            seeds=selected_seeds[start:start+4]
            assert all(sha256(path)==frozen[name] for name,path in names.items())
            tasks={n:run.submit(roll,args.out/n,seeds,p) for n,p in names.items()}
            terminal={n:{r['seed']:r['normal_cleared'] for r in t.result()} for n,t in tasks.items()}
            assert all(set(groups)==set(seeds) for groups in terminal.values())
            checks=[reviewer.submit(check,args.out,n,s,p,s==selected_seeds[0] or
                    len({end[s] for end in terminal.values()})>1) for s in seeds for n,p in names.items()]
            rows.extend(task.result() for task in checks)
            save_json(args.out/'progress.json',{'audited_games':len(rows),'clears':{
                n:sum(r['native_clear'] for r in rows if r['policy']==n) for n in names}})
    assert len(rows)==len(selected_seeds)*len(names) and registry=={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    wins={n:{r['seed'] for r in rows if r['policy']==n and r['native_clear']} for n in names}
    results={n:{'clears':len(won),'rescues':sorted(won-wins['Phi']),'regressions':sorted(wins['Phi']-won),
        'interventions':sum(r['intervention_starts'] for r in rows if r['policy']==n),
        'fixed_current_action_starts':sum(r['fixed_current_action_starts'] for r in rows if r['policy']==n)} for n,won in wins.items()}
    files=list(args.out.glob('*/campaign-*/game/th08.cfg'))+list(args.out.glob('audit/*/engine/game/th08.cfg'))
    assert len(files)==len(rows)+sum(row['full_native_replay'] for row in rows)
    for p in files:
        decoded=decode(p)
        assert all(decoded.get(k)==0 for k in FIELDS),str(p)
    result={'training_side_selection_only':True,'audited_games':len(rows),'audited_controls':sum(r['controls'] for r in rows),
        'exact_controls_before_6B':sum(r['identical_pre6B_controls'] for r in rows),'private_audio_configs_muted':len(files),
        'full_native_replays':sum(r['full_native_replay'] for r in rows),'models':results,
        'passed_screen':[n for n in candidates if wins['Phi'].issubset(wins[n]) and len(wins[n]-wins['Phi'])>=minimum_rescues],
        'registry_unchanged':True,'gradient_updates':0}
    save_json(args.out/'verification.json',{**result,'rows':rows})
    print('late teacher natural screen',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--veto-base',type=Path)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--horizon',action='store_true')
    modes.add_argument('--expanded-teachers',action='store_true')
    modes.add_argument('--fixed-current',action='store_true')
    modes.add_argument('--measured-ending',action='store_true')
    args=parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
