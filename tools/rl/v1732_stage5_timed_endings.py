"""Measure complete endings from missed or consequential stage-five decisions."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1508_early_stage_paired_endings import run_state
from tools.rl.v1509_early_stage_paired_audit import audit, reference, source_arrays
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1591_stage5_action_hit_probe import FORK_BINARY, FORK_SHA
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1654_repeated_policy_onpolicy_branches import CHOICES, HORIZON, probe
from tools.rl.v1655_repeated_student_fullending_pairs import paired
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from tools.rl.v1724_stage5_handoff_screen import registry
from touhou_rl.training_arena.logic import sha256

SCREEN = tuple(range(39300,39312))
ROOTS = tuple(range(38906,38913))


def choose(row):
    with np.load(Path(row['source'])/'trajectory.npz',allow_pickle=False) as q:
        stage,choices,prior,feat = (q[k] for k in ('stage','option_decision','reference_action','features'))
        eligibility = (stage==5) & choices.astype(bool)
        boundaries = np.flatnonzero(eligibility)
        student = row['first_student_control_change']
        teacher = row['first_teacher_control_change']
        seed = row['seed']
        use_teacher = seed in (38906,38908,38909,38911)
        target = (teacher if use_teacher else student)['source_index']
        valid = boundaries[(boundaries+HORIZON < len(stage))]
        valid = valid[stage[valid+HORIZON]==5]
        # The first 38906 teacher change is inside state 3, outside this
        # student's mobile scope. Separately test that exact earlier state.
        if seed == 38906:
            i = int(valid[valid>=target][0])
            assert feat[target,11]>.5 and feat[target,8]<.5
        else:
            i = int(valid[valid<=target][-1])
        assert abs(i-target)<=16 and feat[i,3]==0 and feat[i,8]>.5
        action = teacher['action']
        hint = 1+(action//4)*2 if action%2==0 and action//2%2==prior[i]//2%2 and abs(teacher['source_index']-i)<=16 else None
    return i, target, hint


def test_state3(out, cohort, teacher):
    row = next(r for r in read(cohort/'verification.json')['rows'] if r['seed']==38906)
    teacher_data = teacher/'local_actions.npz'
    assert sha256(teacher_data)==read(teacher/'verification.json')['data_sha256']
    source = Path(row['source'])
    episode = read(source/'episode.json')
    assert sha256(source/'episode.json')==row['record_sha256'] and episode['trajectory_sha256']==row['trajectory_sha256']
    assert sha256(source/'trajectory.npz')==episode['trajectory_sha256']
    data = source_arrays(str(source))
    with np.load(teacher_data,allow_pickle=False) as q:
        i = next(i for i,s in enumerate(q['seed']) if s==38906)
        index = int(q['source_index'][i])
        action = int(q['teacher_selected_action'][i])
        assert index==45063 and np.array_equal(data['features'][index,:522],q['features'][i,:522])
    prior = int(data['action'][index])
    x = data['features'][index]
    assert data['stage'][index]==5 and x[3]==0 and x[11]>.5 and x[8]<.5 and action%4==prior%4
    arms = {'Phi':None,'teacher8':action}
    if prior!=action:
        arms['hold-Phi8']=prior
    run_state(out,source,episode,data,index,reference(),arms=arms,selection='first verified stage-five correction in player state 3')
    checks = []
    for arm in arms:
        verify = audit((out/arm,out/f'audit-{arm}',True))
        assert verify['origin_state']['player_state']==3 and verify['native_full576_replayed']
        checks.append(verify)
    save_json(out/'verification.json',{'training_only':True,'seed':38906,'source_index':index,'actual_arms':len(checks),
              'native_controls':sum(r['decisions'] for r in checks),'arms':checks})
    return checks


def main(args):
    identity()
    assert sha256(FORK_BINARY)==FORK_SHA
    fit = read(args.fit/'plan.json')
    policy = args.fit/'handoff.ts'
    actor_sha = sha256(policy)
    previous = read(args.previous/'verification.json')
    source = read(args.student/'verification.json')
    source_plan = read(args.student/'plan.json')
    assert source['training_only'] and source['actual_native_full_replays']==7 and previous['training_only']
    assert actor_sha==source_plan['checkpoint_sha256']==read(args.fit/'verification.json')['models']['handoff']['checkpoint_sha256']
    sealed = set(fit['protected_never_gradient'])|set(SCREEN)
    assert set(ROOTS).isdisjoint(sealed)
    seen = {(r['seed'],r['branch_index']) for r in previous['rows']}
    tasks = []
    for row in source['rows']:
        seed = row['seed']
        audit_file = args.student/'audit'/f'campaign-{seed}'/'verification.json'
        assert sha256(audit_file)==row['audit_sha256'] and read(audit_file)['all_replayed576_equal']
        i,t,hint = choose(row)
        assert (seed,i) not in seen
        tasks.append(({**row,'source_record_sha256':row['episode_sha256']},i,t,hint))
    assert [r['seed'] for r,_,_,_ in tasks]==list(ROOTS)
    out = args.out
    out.mkdir(exist_ok=False)
    files = [Path(__file__), ROOT/'tools/rl/v1654_repeated_policy_onpolicy_branches.py',
             ROOT/'tools/rl/v1655_repeated_student_fullending_pairs.py', ROOT/'tools/rl/v1508_early_stage_paired_endings.py']
    for p in files:
        shutil.copy2(p,out/p.name)
    initial_registry = registry()
    assert initial_registry==fit['registered_final_panels']
    save_json(out/'plan.json',{'training_only':True,'stage':5,'checkpoint_sha256':actor_sha,'Phi_sha256':sha256(REFERENCE),
        'ordinary_sha256':sha256(BINARY),'fork_sha256':FORK_SHA,'student_proof_sha256':sha256(args.student/'verification.json'),
        'prior_branch_proof_sha256':sha256(args.previous/'verification.json'),'protected_never_gradient':sorted(sealed),
        'source_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for p in files},'SDL_AUDIODRIVER':'dummy',
        'origins':[{'seed':r['seed'],'actual_boundary':i,'target':t,'measured_teacher_option':h} for r,i,t,h in tasks],
        'state3_probe':'38906 from original Phi; fixed first eight then original Phi as a distinct continuation'})
    results, local = [], []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2,mp_context=ctx) as short, ProcessPoolExecutor(max_workers=3,mp_context=ctx) as terminal:
        ps3 = terminal.submit(test_state3,out/'state3',args.cohort,args.teacher)
        jobs = {short.submit(probe,(r,i,policy,actor_sha,out/'short'/f"seed-{r['seed']}-index-{i}"),(5,)):(r,h) for r,i,_,h in tasks}
        endings = set()
        while jobs or endings:
            ready,_ = wait(set(jobs)|endings,return_when=FIRST_COMPLETED)
            for job in ready:
                if job in jobs:
                    row,hint = jobs.pop(job)
                    case = job.result()
                    local.append(case)
                    required = () if hint is None else (hint,)
                    endings.add(terminal.submit(paired,case,row,policy,out/'endings',(5,),None,
                                                alternatives=3,ending_batch=4,required_options=required))
                else:
                    endings.remove(job)
                    results.append(job.result())
            save_json(out/'progress.json',{'short_origins':len(local),'full_origins':len(results),
                      'actual_complete_replays':sum(len(r['arms']) for r in results)})
        state3 = ps3.result()
    patterns = ('short/seed-*/parent/game/th08.cfg','short/seed-*/parent/game/fork-private-*/th08.cfg',
                'short/seed-*/audit-*/game/th08.cfg','endings/seed-*/option-*/campaign-*/game/th08.cfg',
                'endings/seed-*/audit-*/engine/game/th08.cfg','state3/*/game/th08.cfg','state3/*/engine/game/th08.cfg')
    configs = {p for pattern in patterns for p in out.glob(pattern)}
    for cfg in configs:
        values = decode(cfg) or {}
        assert all(values.get(k)==0 for k in FIELDS),cfg
    arms = [(r,a) for r in results for a in r['arms']]
    assert len(results)==len(local)==len(tasks) and len(state3)>=2
    assert registry()==initial_registry
    summary = {'training_only':True,'gradient_updates':0,'actual_origins':len(results),
        'actual_short_branches':len(local)*len(CHOICES),'actual_short_replays':sum(len(r['audits']) for r in local),
        'actual_complete_replays':len(arms),'actual_complete_controls':sum(a['controls'] for _,a in arms),
        'rescues':sum(a['normal_cleared'] and not r['source_student_clear'] for r,a in arms),
        'regressions':sum(not a['normal_cleared'] and r['source_student_clear'] for r,a in arms),
        'private_audio_configs_muted':len(configs),'state3_results':{r['arm']:r['normal_cleared'] for r in state3}}
    save_json(out/'verification.json',{**summary,'rows':sorted(results,key=lambda r:r['seed'])})
    print('stage-five matched timing endings',summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('student','previous','fit','cohort','teacher','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
