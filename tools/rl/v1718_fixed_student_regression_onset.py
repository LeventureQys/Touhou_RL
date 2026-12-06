"""Test deferring the first option that changes an original winning trajectory."""

import argparse
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1713_onpolicy_first_hold_endings import pair
from touhou_rl.training_arena.logic import sha256


def main(args):
    identity()
    student=read(args.student/'verification.json')
    phi=read(args.phi/'verification.json')
    fit=read(args.fit/'verification.json')
    plan=read(args.fit/'plan.json')
    assert student['training_only'] and phi['training_only'] and fit['training_only']
    assert student['actual_full_native_replays']==8 and student['regressions']==[38908]
    path=args.fit/'include_current.ts'
    checksum=sha256(path)
    assert checksum==fit['models']['include_current']['checkpoint_sha256']==read(args.student/'plan.json')['checkpoint_sha256']
    row,=(r for r in student['rows'] if r['Phi_cleared'] and not r['native_clear'])
    seed=row['seed']
    assert seed not in plan['protected_never_gradient']
    archive=next(r for r in phi['rows'] if r['seed']==seed)
    assert archive['normal_cleared'] and archive['all_physical_actions_equal_reference']
    current=Path(row['source'])/'trajectory.npz'
    original=Path(archive['source'])/'trajectory.npz'
    assert sha256(current)==row['trajectory_sha256'] and sha256(original)==archive['trajectory_sha256']
    with np.load(current,allow_pickle=False) as a, np.load(original,allow_pickle=False) as b:
        left,right=a['action'],b['action']
        width=min(len(left),len(right))
        first=int(np.flatnonzero(left[:width]!=right[:width])[0])
        index=int(np.flatnonzero(a['option_decision'][:first+1])[-1])
        option=int(a['option'][index])
        assert option>0 and option%2 and a['stage'][index]==7
        assert np.array_equal(a['features'][:first+1],b['features'][:first+1])
        assert np.array_equal(a['frame'][:first],b['frame'][:first])
        frame=int(a['frame'][index-1]); actual=int(left[first]); baseline=int(right[first])
    out=args.out
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'training_only':True,'seed':seed,'source_index':index,'first_physical_difference':first,
              'first_option_frame':frame,'changed_initial_Physical_control':actual,'Phi_Control':baseline,
              'checkpoint_sha256':checksum,'binary_sha256':sha256(BINARY),'SDL_AUDIODRIVER':'dummy','source_sha256':sha256(__file__),
              'source_proof_sha256':sha256(args.student/'verification.json'),'Phi_proof_sha256':sha256(args.phi/'verification.json'),
              'scope':'first causal divergence from known natural Phi win; same 8-frame student continuation'})
    results=pair(row,index,option,path,out/f'seed-{seed}')
    defer, keep=results['variants']
    assert defer['option']==0 and keep['option']==option and not keep['native_clear']
    summary={'training_only':True,'gradient_updates':0,'actual_pairs':1,'actual_full_native_replays':2,
             'actual_controls':sum(arm['controls'] for arm in results['variants']),'private_audio_configs_muted':4,
             'defer_rescued_original_loss':defer['native_clear']}
    save_json(out/'verification.json',{**summary,'rows':[results]})
    print('onset of regressed win',summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('student','phi','fit','out'):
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
