"""Compare measured 6B resource differences with whole-game outcome changes."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1636_early_terminal_credit_fit import read
from touhou_rl.training_arena.logic import sha256

HORIZONS=(96,256,512,1024,2048,4096,8192)


def measurement(arm):
    source=Path(arm['source']); state=read(source/'episode.json')
    assert sha256(source/'episode.json')==arm['episode_sha256'] and state['normal_cleared']==arm['normal_cleared']
    audit=source.parents[1]/f"audit-{arm['option']:02d}"/'verification.json'
    assert sha256(audit)==arm['independent_replay_sha256'] and read(audit)['all_replayed576_equal']
    field=source/'trajectory.npz'
    assert sha256(field)==state['trajectory_sha256']
    origin=state['warm_prefix']['frames']
    with np.load(field,allow_pickle=False) as d:
        frames=d['frame']; features=d['features']
        changes=np.r_[0,np.cumsum(d['native_deaths_delta'])]
        assert int(frames[0])-origin in (1,2)
        values={}
        for horizon in HORIZONS:
            t=origin+horizon
            index=int(np.searchsorted(frames,t,side='right'))
            if index<len(features):
                values[horizon]=[int(changes[index]),int(features[index,2]*4),int(features[index,3]*8)]
    return values


def main(args):
    source_path=args.branches/'verification.json'
    proof=read(source_path)
    assert proof['training_only'] and proof['actual_origins']==len(proof['rows'])
    rows=[]
    for row in proof['rows']:
        reference=next(part for part in row['arms'] if part['option']==0)
        base=measurement(reference)
        for arm in row['arms']:
            if arm['option']==0:
                continue
            alternate=measurement(arm)
            delta=int(arm['normal_cleared'])-int(reference['normal_cleared'])
            metrics={str(h):[base[h][0]-alternate[h][0],alternate[h][1]-base[h][1],alternate[h][2]-base[h][2]]
                     for h in HORIZONS if h in alternate and h in base}
            rows.append({'seed':row['seed'],'index':row['branch_index'],'option':arm['option'],
                'same_as_source_proposal':arm['option']==row['actual_student_option'],'end_delta':delta,
                'early_differences_deaths_saved_lives_Bomb':metrics})
    within={}
    for h in HORIZONS:
        candidates=[r for r in rows if r['end_delta'] and str(h) in r['early_differences_deaths_saved_lives_Bomb']]
        delta=[r['end_delta'] for r in candidates]
        by_measure={}
        for i,name in enumerate(('deaths_saved','lives','Bomb')):
            observed=[r['early_differences_deaths_saved_lives_Bomb'][str(h)][i] for r in candidates]
            signed=np.sign(observed)
            by_measure[name]={'same_sign':int((signed==delta).sum()),'opposite_sign':int((signed==-np.asarray(delta)).sum()),
                              'tied':int((signed==0).sum())}
        within[str(h)]={'changed_ending_rows_with_both_prefixes':len(candidates),'measures':by_measure}
    assert len(rows)==proof['actual_complete_replays']-proof['actual_origins']
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,args.out/Path(__file__).name)
    result={'training_only':True,'actual_native_pairs':len(rows),'actual_changed_outcomes':sum(bool(r['end_delta']) for r in rows),
        'actual_gradient_updates':0,'fixed_horizons_frames':HORIZONS,'source_sha256':sha256(source_path),
        'runner_sha256':sha256(__file__),'scope':'resource measurements require both natural suffixes to still be running at the cutoff',
        'tested_horizons':within}
    save_json(args.out/'verification.json',{**result,'rows':rows})
    print('native 6B outcome and resource horizons',within,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for label in ('branches','out'):
        parser.add_argument('--'+label,type=Path,required=True)
    args=parser.parse_args()
    assert not args.out.exists()
    main(args)
