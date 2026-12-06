"""Test whether skipping or delaying the first learned 6B intervention alters the ending."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1377_fullending_option_teacher import batch_campaigns
from tools.rl.v1378_fullending_teacher_audit import audit
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from touhou_rl.training_arena.logic import sha256


def run(spec):
    name,mode,model,base,expected,early,teacher,out=spec
    torch.set_num_threads(1)
    source=read(base/'episode.json')
    assert sha256(base/'episode.json')==expected and sha256(base/'trajectory.npz')==source['trajectory_sha256']
    assert source['seed']==37726 and source['natural_start'] and not source['normal_cleared']
    with np.load(base/'trajectory.npz',allow_pickle=False) as f:
        data={key:f[key] for key in ('features','action','mask','frame','stage','option_decision')}
    starts=np.r_[0,data['frame'][:-1]]
    x=data['features']
    eligible=(data['stage']==7)&(x[:,3]==0)&((x[:,8]>.5)|(x[:,11]>.5))&data['option_decision'].astype(bool)
    first=int(np.flatnonzero(eligible&(starts==early))[0])
    index=first if mode=='skip_first' else int(np.flatnonzero(eligible&(starts>=teacher))[0])
    policy=torch.jit.load(str(model)).eval()
    with torch.inference_mode():
        original_option=int(policy(torch.from_numpy(x[first]))[0].argmax())
        option=0 if mode=='skip_first' else int(policy(torch.from_numpy(x[index]))[0].argmax())
    assert original_option>0
    episode=batch_campaigns(out,[37726],model,base,source,data,index,[option])[0]
    assert episode['end']!='frame_cap' and episode['warm_prefix']['source_decisions']==index
    resulting=out/f'option-{option:02d}'/'campaign-37726'
    accepted=audit(resulting,model,out/'audit',replay=True)
    assert accepted['all_actual72_inputs_equal'] and accepted['all_replayed576_equal'] and accepted['native_final_equal']
    with np.load(resulting/'trajectory.npz',allow_pickle=False) as f:
        assert np.array_equal(f['features'][0],x[index])
        applied=np.flatnonzero(f['action']!=f['reference_action'])
        first_applied=int(np.r_[starts[index],f['frame'][:-1]][applied[0]]) if len(applied) else None
        touches=int(((f['option']>0)&f['option_decision'].astype(bool)).sum())
    return {'policy':name,'test':mode,'exact_original_prefix_controls':index,'start_frame':int(starts[index]),
        'trained_first_option':original_option,'first_option_in_test':option,'first_changed_action_frame':first_applied,
        'actual_interventions':touches,'normal_cleared':accepted['normal_cleared'],'audited_controls':accepted['decisions'],
        'record_sha256':sha256(resulting/'episode.json'),'independent_audit_sha256':sha256(out/'audit'/'verification.json')}


def main(args):
    identity()
    fit=read(args.fit/'verification.json')
    old=read(args.timing/'verification.json')
    original=next(r for r in read(args.teacher/'verification.json')['rows'] if r['seed']==37726)
    prefix=read(args.teacher/'seed-37726'/'matched-prefix.json')
    assert fit['training_only'] and old['training_only'] and original['teacher_normal_cleared']
    plans={r['policy']:r for r in old['rows'] if r['seed']==37726}
    assert set(plans)==set(fit['models']) and all(not row['native_clear'] for row in plans.values())
    checkpoints={n:args.fit/f'{n}.ts' for n in plans}
    assert all(sha256(p)==fit['models'][n]['checkpoint_sha256'] for n,p in checkpoints.items())
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,args.out/Path(__file__).name)
    save_json(args.out/'plan.json',{'training_only':True,'seed':37726,'Phi_sha256':sha256(REFERENCE),
        'ordinary_sha256':sha256(BINARY),'SDL_AUDIODRIVER':'dummy','known_timing_proof_sha256':sha256(args.timing/'verification.json'),
        'source_sha256':sha256(__file__),'locked_models':{name:sha256(p) for name,p in checkpoints.items()},
        'scope':'compare single eight-frame defer at the exact first learned intervention versus waiting until the measured teacher onset; fixed learned policy thereafter'})
    rows=[]
    ctx=multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2,mp_context=ctx) as pool:
        tasks=[pool.submit(run,(n,m,p,Path(original['source']),prefix['source_episode_sha256'],
                    plans[n]['student_first_physical_change_frame'],plans[n]['teacher_first_intervention_frame'],args.out/f'{n}-{m}'))
               for n,p in checkpoints.items() for m in ('skip_first','wait_teacher')]
        for completed in as_completed(tasks):
            rows.append(completed.result())
            save_json(args.out/'progress.json',{'native_replays':len(rows)})
    result={'training_only':True,'audited_endings':len(rows),'actual_clears':sum(r['normal_cleared'] for r in rows),
        'audited_controls':sum(r['audited_controls'] for r in rows),'gradient_updates':0}
    save_json(args.out/'verification.json',{**result,'rows':sorted(rows,key=lambda r:(r['policy'],r['test']))})
    print('late first-action matched outcomes',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','teacher','timing','out'):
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
