"""Measure one 6B choice at a time through the same frozen learner's ending."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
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
from tools.rl.v1591_stage5_action_hit_probe import FORK_BINARY,FORK_SHA
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1654_repeated_policy_onpolicy_branches import CHOICES,HORIZON,probe
from tools.rl.v1655_repeated_student_fullending_pairs import paired
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from touhou_rl.training_arena.logic import sha256


def sample(row,later_only=False):
    path=Path(row['source'])/'trajectory.npz'
    assert sha256(path)==row['trajectory_sha256']
    with np.load(path,allow_pickle=False) as file:
        stage,decision,option,deaths,prior=(file[name] for name in ('stage','option_decision','option','native_deaths_delta','reference_action'))
    frame=np.arange(len(stage))
    index=np.flatnonzero(decision.astype(bool)&(stage==7)&(frame>=2)&(frame+HORIZON<len(frame)))
    if later_only:
        index=index[index>=row['first_proposal_index']+HORIZON]
    end=np.r_[0.,np.cumsum(deaths)]
    near=end[index+HORIZON]>end[index]
    proposed=option[index]>0
    changes=index[proposed]
    near_changes=index[near&proposed]
    future_death=index[near]
    if later_only:
        # Favor an actual later intervention immediately before measured loss.
        # At matched wins without nearby deaths, preserve a real committed move.
        assert len(index)>0
        selected=[int(next(group[0] for group in (near_changes,future_death,changes,index) if len(group)))]
    else:
        assert len(index)>=2
        first=int(changes[0] if len(changes) else (future_death[0] if len(future_death) else index[0]))
        later=int(index[np.argmax(np.abs(index-first))])
        for group in (near_changes,changes,future_death):
            useful=group[np.abs(group-first)>=HORIZON]
            if len(useful):
                later=int(useful[0])
                break
        selected=[first,later]
    pairs=[]
    for i in selected:
        frozen=int(prior[i]); shot=frozen//2%2
        selectable=tuple(c for c in CHOICES if c==0 or ((c-1)//2)*4+shot*2!=frozen)
        assert int(option[i]) in selectable
        pairs.append((i,selectable))
    return pairs


def main(args):
    identity()
    assert sha256(FORK_BINARY)==FORK_SHA
    upstream=args.student/'verification.json'
    proof=read(upstream)
    source_plan=read(args.student/'plan.json')
    fixed=read(args.fit/'verification.json')
    checkpoint=args.fit/'local_risk.ts'
    model=sha256(checkpoint)
    expected_roots=16 if args.later_from_first else 8
    assert proof['training_only'] and proof['actual_roots']==proof['native_full_replays']==expected_roots
    assert model==fixed['models']['local_risk']['checkpoint_sha256']==source_plan['checkpoint_sha256']
    records={r['seed']:r for r in proof['rows']}
    assert set(records)==set(source_plan['seeds'])
    assert set(records).isdisjoint(read(args.fit/'plan.json')['protected_never_gradient'])
    for seed,row in records.items():
        review=args.student/'audit'/f'student-{seed}'/'verification.json'
        assert sha256(review)==row['audit_sha256'] and read(review)['all_replayed576_equal']
    if args.later_from_first:
        assert all(r['exact_unforced_natural_replay'] for r in proof['rows'])
    points=[(row,i,choices) for row in proof['rows'] for i,choices in sample(row,args.later_from_first)]
    assert len(points)==16 and len({(r['seed'],i) for r,i,_ in points})==16
    args.out.mkdir(exist_ok=False)
    short=args.out/'short'
    endings=args.out/'endings'
    short.mkdir(); endings.mkdir()
    sources=[Path(__file__),ROOT/'tools/rl/v1654_repeated_policy_onpolicy_branches.py',
             ROOT/'tools/rl/v1655_repeated_student_fullending_pairs.py']
    for src in sources:
        shutil.copy2(src,args.out/src.name)
    save_json(args.out/'plan.json',{'training_only':True,'checkpoint_sha256':model,'Phi_sha256':sha256(REFERENCE),
        'ordinary_sha256':sha256(BINARY),'fork_sha256':FORK_SHA,'student_source_sha256':sha256(upstream),'SDL_AUDIODRIVER':'dummy',
        'source_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for p in sources},
        'origins':[[r['seed'],i,list(choices)] for r,i,choices in points],
        'later_only':args.later_from_first,
        'scope':'compare original choice, defer and suggested selectable move at actual 6B boundaries, same frozen student afterwards'})
    ctx=multiprocessing.get_context('spawn')
    short_proof,terminal_proof=[],[]
    with ProcessPoolExecutor(max_workers=2,mp_context=ctx) as forks, ProcessPoolExecutor(max_workers=2,mp_context=ctx) as full:
        pending={forks.submit(probe,(row,i,checkpoint,model,short/f"seed-{row['seed']}-index-{i}"),(7,)):
                 (row,options) for row,i,options in points}
        terminal=set()
        while pending or terminal:
            completed,_=wait(set(pending)|terminal,return_when=FIRST_COMPLETED)
            for finished in completed:
                if finished in pending:
                    row,choices=pending.pop(finished)
                    case=finished.result()
                    short_proof.append(case)
                    terminal.add(full.submit(paired,case,row,checkpoint,endings,(7,),choices))
                else:
                    terminal.remove(finished)
                    terminal_proof.append(finished.result())
            save_json(args.out/'progress.json',{'short_origins':len(short_proof),'full_origins':len(terminal_proof)})
    files=set()
    for pattern in ('short/seed-*/parent/game/th08.cfg','short/seed-*/parent/game/fork-private-*/th08.cfg',
                    'short/seed-*/audit-*/game/th08.cfg','endings/seed-*/option-*/campaign-*/game/th08.cfg',
                    'endings/seed-*/audit-*/engine/game/th08.cfg'):
        files.update(args.out.glob(pattern))
    for path in files:
        fields=decode(path)
        assert all(fields.get(k)==0 for k in FIELDS),str(path)
    changed=[(row,arm) for row in terminal_proof for arm in row['arms'] if arm['normal_cleared']!=row['source_student_clear']]
    result={'training_only':True,'actual_roots':len(records),'actual_origins':len(points),'actual_short_branches':len(points)*len(CHOICES),
        'native_short_replays':sum(len(r['audits']) for r in short_proof),'actual_complete_replays':sum(len(r['arms']) for r in terminal_proof),
        'actual_complete_controls':sum(a['controls'] for r in terminal_proof for a in r['arms']),
        'observed_recoveries':sum(arm['normal_cleared'] for _,arm in changed),'observed_regressions':sum(not arm['normal_cleared'] for _,arm in changed),
        'private_audio_configs_muted':len(files),'gradient_updates':0}
    expected=len(points)+result['actual_short_branches']+result['native_short_replays']+2*result['actual_complete_replays']
    assert len(short_proof)==len(terminal_proof)==len(points) and len(files)>=expected
    save_json(args.out/'verification.json',{**result,'rows':sorted(terminal_proof,key=lambda r:(r['seed'],r['branch_index']))})
    print('verified late student complete alternatives',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('student','fit','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--later-from-first',action='store_true')
    args=parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
