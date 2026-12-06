"""Acquire complete current-student outcomes from actual pre-fatal 6B decisions."""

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
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1591_stage5_action_hit_probe import FORK_BINARY, FORK_SHA
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1654_repeated_policy_onpolicy_branches import CHOICES, HORIZON, probe
from tools.rl.v1655_repeated_student_fullending_pairs import paired
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from touhou_rl.training_arena.logic import sha256

ALL_OPTIONS_ROOTS = (38908, 38911)
STAGE5_ROOTS = (38906, 38907, 38908, 38909)


def choose(row, stage_number=7):
    file = Path(row['source']) / 'trajectory.npz'
    assert sha256(file) == row['trajectory_sha256']
    with np.load(file, allow_pickle=False) as trace:
        stage, action, phi, option, decision, deaths = (trace[n] for n in (
            'stage', 'action', 'reference_action', 'option', 'option_decision', 'native_deaths_delta'))
        n = len(stage)
        candidates = np.flatnonzero((stage == stage_number) & decision.astype(bool))
        candidates = candidates[(candidates >= 2) & (candidates + HORIZON < n)]
        if stage_number == 5:
            candidates = candidates[stage[candidates+HORIZON] == stage_number]
        assert len(candidates)
        changed = candidates[(option[candidates] > 0) & (action[candidates] != phi[candidates])]
        fatal = np.flatnonzero((stage == stage_number) & (deaths > 0) & (np.arange(n) >= int(candidates[0])+12))
        if not row['native_clear'] and len(fatal):
            near = candidates[(candidates <= fatal[0]-8) & (candidates >= fatal[0]-32)]
            if len(near):
                return int(near[0]), 'up to 64 frames before first observed death in scope'
        if len(changed):
            return int(changed[0]), 'first actual physical action change'
        return int(candidates[0]), 'first available option boundary in scope'


def main(args):
    identity()
    assert sha256(FORK_BINARY) == FORK_SHA
    source = read(args.student / 'verification.json')
    source_plan = read(args.student / 'plan.json')
    fit = read(args.fit / 'verification.json')
    stage = 5 if args.stage5 else 7
    model = 'handoff' if args.stage5 else 'include_current'
    path = args.fit / f'{model}.ts'
    checkpoint = sha256(path)
    assert source['training_only']
    if args.stage5:
        assert source['actual_native_full_replays'] == len(source['rows']) == 7
    else:
        assert source['actual_games'] == source['actual_full_native_replays'] == 8
    assert source_plan.get('fixed_current_frames',8) == 8
    assert checkpoint == fit['models'][model]['checkpoint_sha256'] == source_plan['checkpoint_sha256']
    protected = set(read(args.fit / 'plan.json')['protected_never_gradient'])
    tasks = []
    for row in source['rows']:
        seed = row['seed']
        if args.stage5 and seed not in STAGE5_ROOTS:
            continue
        audit_folder = f'campaign-{seed}' if args.stage5 else f'student-{seed}'
        proof = args.student / 'audit' / audit_folder / 'verification.json'
        assert seed not in protected and sha256(proof) == row['audit_sha256'] and read(proof)['all_replayed576_equal']
        if args.stage5:
            row = {**row, 'source_record_sha256':row['episode_sha256'], 'native_clear':row['normal_cleared']}
        tasks.append((row, *choose(row, stage)))
    sweep = () if args.stage5 else ALL_OPTIONS_ROOTS
    alternatives = 2 if args.stage5 else 4
    if args.stage5:
        assert {r['seed'] for r,_,_ in tasks} == set(STAGE5_ROOTS)
    assert set(sweep).issubset(r['seed'] for r,_,_ in tasks)
    out = args.out
    out.mkdir(exist_ok=False)
    files = (Path(__file__), ROOT/'tools/rl/v1654_repeated_policy_onpolicy_branches.py', ROOT/'tools/rl/v1655_repeated_student_fullending_pairs.py',
             ROOT/'tools/rl/v1377_fullending_option_teacher.py', ROOT/'tools/rl/v1378_fullending_teacher_audit.py')
    for file in files:
        shutil.copy2(file, out/file.name)
    save_json(out/'plan.json', {'training_only':True,'checkpoint_sha256':checkpoint,'Phi_sha256':sha256(REFERENCE),
              'ordinary_sha256':sha256(BINARY),'fork_sha256':FORK_SHA,'source_proof_sha256':sha256(args.student/'verification.json'),
              'source_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for p in files},'SDL_AUDIODRIVER':'dummy',
              'origins':[[r['seed'],i,why] for r,i,why in tasks], 'complete_sweeps':sweep, 'stage':stage,
              'other_alternatives':alternatives,'scope':'one actual 8-frame choice then the same frozen current student until native Ending or failure'})
    short_rows, rows = [], []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2,mp_context=ctx) as short, ProcessPoolExecutor(max_workers=3,mp_context=ctx) as terminal:
        pending = {short.submit(probe,(r,i,path,checkpoint,out/'short'/f"seed-{r['seed']}-index-{i}"),(stage,)):r for r,i,_ in tasks}
        full = set()
        while pending or full:
            ready,_ = wait(set(pending)|full, return_when=FIRST_COMPLETED)
            for job in ready:
                if job in pending:
                    row = pending.pop(job)
                    case = job.result()
                    short_rows.append(case)
                    count = len(CHOICES) if row['seed'] in sweep else alternatives
                    full.add(terminal.submit(paired,case,row,path,out/'endings',(stage,),None,alternatives=count,ending_batch=4))
                else:
                    full.remove(job)
                    rows.append(job.result())
            save_json(out/'progress.json', {'short_origins':len(short_rows),'full_origins':len(rows),
                      'audited_endings':sum(len(row['arms']) for row in rows)})
    assert len(rows) == len(short_rows) == len(tasks)
    configs = {p for pattern in ('short/seed-*/parent/game/th08.cfg','short/seed-*/parent/game/fork-private-*/th08.cfg',
        'short/seed-*/audit-*/game/th08.cfg','endings/seed-*/option-*/campaign-*/game/th08.cfg','endings/seed-*/audit-*/engine/game/th08.cfg')
               for p in out.glob(pattern)}
    for p in configs:
        values=decode(p)
        assert all(values.get(k)==0 for k in FIELDS),p
    endings=sum(len(r['arms']) for r in rows)
    shorts=sum(len(r['audits']) for r in short_rows)
    assert len(configs)>=len(rows)*(1+len(CHOICES))+shorts+2*endings
    result={'training_only':True,'gradient_updates':0,'actual_origins':len(rows),'actual_short_branches':len(rows)*len(CHOICES),
            'actual_short_replays':shorts,'actual_complete_replays':endings,
            'actual_complete_controls':sum(a['controls'] for row in rows for a in row['arms']),
            'observed_rescues':sum(not row['source_student_clear'] and a['normal_cleared'] for row in rows for a in row['arms']),
            'observed_regressions':sum(row['source_student_clear'] and not a['normal_cleared'] for row in rows for a in row['arms']),
            'private_audio_configs_muted':len(configs)}
    save_json(out/'verification.json',{**result,'rows':sorted(rows,key=lambda r:r['seed'])})
    print('current student native complete branches',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('student','fit','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--stage5',action='store_true')
    args=parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
