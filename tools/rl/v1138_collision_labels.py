"""Extract actual32-frame native outcomes for frozen-actor and macro risks."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False);shutil.copy2(__file__,args.out/'runner_source.py')
    rng=np.random.default_rng(1138);baseline_x=[];baseline_y=[];baseline_sources=[]
    for root in (Path('.tmp_v1057_diverse_prefix_collection_20261130'),Path('.tmp_v1089_diverse_training_reference_20261130')):
        manifest=json.loads((root/'manifest.json').read_text());assert manifest['usable']
        for seed in manifest['training_roots']:
            source=root/'reference'/f'campaign-{seed}'
            row=json.loads((source/'episode.json').read_text())
            assert seed<38000 and row['checkpoint_sha256']==sha256(REFERENCE) and row['end']!='frame_cap'
            assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
            with np.load(source/'trajectory.npz',allow_pickle=False) as data:
                x=data['features'].copy();dead=data['native_deaths_delta'].copy();stage=data['stage'].copy()
            following_dying=np.r_[x[1:,10]>.5,row['final_state']['player_state']==2]
            following_bombs=np.r_[x[1:,3]*8,row['final_state']['bombs_remaining']]
            fatal=(((x[:,8]>.5)|(x[:,11]>.5))&following_dying&(following_bombs<=0))|(dead>0)
            cumulative=np.r_[0,np.cumsum(fatal)]
            indices=np.arange(max(0,len(x)-15))
            risk=(cumulative[indices+16]-cumulative[indices])>0
            eligible=(stage[indices]==7)&((x[indices,8]>.5)|(x[indices,11]>.5))
            positive=indices[eligible&risk];negative=indices[eligible&~risk]
            chosen_negative=np.sort(rng.choice(negative,min(128,len(negative)),replace=False))
            chosen=np.r_[positive,chosen_negative];labels=np.r_[np.ones(len(positive),np.float32),np.zeros(len(chosen_negative),np.float32)]
            baseline_x.append(x[chosen]);baseline_y.append(labels)
            baseline_sources.append({'seed':seed,'source':str(source),'record_sha256':sha256(source/'episode.json'),
                   'trajectory_sha256':row['trajectory_sha256'],'positive':len(positive),'sampled_negative':len(chosen_negative),
                   'all_eligible_negative':len(negative)})
    verified=json.loads(Path('.tmp_v1126_mpc_collection_audit_20261130/manifest.json').read_text())
    teacher_roots=[Path('.tmp_v1117_receding_horizon_teacher_36505_20261130'),Path('.tmp_v1118_receding_horizon_teacher_36516_20261130')]
    teacher_roots += [Path(r['folder']) for r in verified['sources']]
    macro_x=[];macro_y=[];macro_sources=[];counts={'mixed':0,'all_safe':0,'all_unsafe':0}
    for root in teacher_roots:
        row=json.loads((root/'episode.json').read_text());assert row['normal_cleared'] and row['checkpoint_sha256']==sha256(REFERENCE)
        assert sha256(root/'trajectory.npz')==row['trajectory_sha256']
        with np.load(root/'trajectory.npz',allow_pickle=False) as data:
            x=data['features'].copy();frames=data['frame'].copy()
        before=np.r_[row['warm_prefix']['frames'],frames[:-1]]
        frame_indices={int(frame):i for i,frame in enumerate(before)}
        panels=0
        for file in sorted((root/'query_labels').glob('q-*/outcomes.json')):
            panel=json.loads(file.read_text());feature_path=file.with_name('observation.npy')
            assert sha256(feature_path)==panel['observation_sha256']
            vector=np.load(feature_path,allow_pickle=False)
            assert np.array_equal(vector,x[frame_indices[panel['origin_frame']]])
            labels=np.full(72,-1.,np.float32)
            cases=[r for r in panel['cases'] if r['forced_action'] is not None]
            assert len(cases)==36
            for case in cases:
                action=case['forced_action'];first_fatal=-case['score'][3]
                assert 0<=action<72 and int(first_fatal)==first_fatal and 0<=first_fatal<=49
                labels[action]=float(first_fatal<16)
            observed=labels[labels>=0]
            assert len(observed)==36
            counts['mixed']+=0<observed.sum()<36;counts['all_safe']+=observed.sum()==0;counts['all_unsafe']+=observed.sum()==36
            macro_x.append(vector);macro_y.append(labels);panels+=1
        macro_sources.append({'source':str(root),'record_sha256':sha256(root/'episode.json'),
                  'trajectory_sha256':row['trajectory_sha256'],'panels':panels})
    bx=np.concatenate(baseline_x);by=np.concatenate(baseline_y)
    qx=np.stack(macro_x);qy=np.stack(macro_y)
    assert len(qx)>=500 and by.sum()>100 and counts['mixed']>100
    counts={key:int(value) for key,value in counts.items()}
    np.savez_compressed(args.out/'baseline.npz',features=bx,unsafe32=by)
    np.savez_compressed(args.out/'macros.npz',features=qx,unsafe32=qy)
    save_json(args.out/'manifest.json',{'baseline_states':len(bx),'baseline_positive':int(by.sum()),
              'macro_states':len(qx),'macro_observed_action_outcomes':int((qy>=0).sum()),'macro_panels':counts,
              'baseline_sources':baseline_sources,'macro_sources':macro_sources,'reference_sha256':sha256(REFERENCE),
              'baseline_sha256':sha256(args.out/'baseline.npz'),'macros_sha256':sha256(args.out/'macros.npz'),
              'definition':'unsafe if actual native uncancelled hit or counted death within next16 two-frame decisions; macro action held for those32 frames; full ending is not the label',
              'scope':'genuine offline future labels for learned current-state forecasts; no future queries in deployed student; not final acceptance'})
    print('actual32-frame collision dataset',len(bx),int(by.sum()),len(qx),counts,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('.tmp_v1138_collision_labels_20261130'))
    main(parser.parse_args())
