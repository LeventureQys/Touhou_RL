"""Complete a whole-ending action sweep on a verified one-life training failure."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from tools.rl.v1377_fullending_option_teacher import batch_campaigns
from tools.rl.v1378_fullending_teacher_audit import audit
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from touhou_rl.training_arena.logic import sha256

SEED=38605


def group(out,choices,path,meta,origin):
    src=Path(meta['source']); episode=read(src/'episode.json')
    assert sha256(src/'episode.json')==meta['source_record_sha256']
    assert sha256(src/'trajectory.npz')==meta['trajectory_sha256']==episode['trajectory_sha256']
    index=origin['branch_index']
    with np.load(src/'trajectory.npz',allow_pickle=False) as z:
        data={key:z[key] for key in ('features','action','mask','frame','stage','option','option_decision')}
        assert data['stage'][index]==7 and data['option'][index]==origin['actual_student_option']
    campaigns=batch_campaigns(out,[SEED]*len(choices),path,src,episode,data,index,choices)
    results=[]
    for row in campaigns:
        c=row['forced_option']; source=out/f'option-{c:02d}'/f'campaign-{SEED}'; review=out/f'audit-{c:02d}'
        complete=audit(source,path,review,replay=True)
        assert row['end']!='frame_cap' and complete['all_replayed576_equal'] and complete['native_final_equal']
        assert complete['all_actual72_inputs_equal'] and complete['all_option_memory_equal']
        for cfg in (source/'game'/'th08.cfg',review/'engine'/'game'/'th08.cfg'):
            audio=decode(cfg); assert all(audio.get(k)==0 for k in FIELDS)
        results.append({'option':c,'normal_cleared':row['normal_cleared'],'controls':complete['decisions'],
            'independent_replay_sha256':sha256(review/'verification.json'),'episode_sha256':sha256(source/'episode.json'),
            'exact_source_suffix':False,'source':str(source)})
    return results


def main(a):
    identity()
    source=read(a.student/'verification.json'); fit=read(a.fit/'verification.json'); plan=read(a.later/'plan.json')
    reserve=read(a.cohort/'verification.json')
    base=next(r for r in reserve['rows'] if r['seed']==SEED)
    assert reserve['training_only'] and base['entry_lives_Bomb'][0]==1 and not base['normal_cleared']
    assert source['training_only'] and plan['training_only'] and plan['later_only']
    record=next(r for r in source['rows'] if r['seed']==SEED)
    assert record['exact_unforced_natural_replay'] and not record['native_clear']
    path=a.fit/'local_risk.ts'
    fixed=sha256(path)
    assert fixed==fit['models']['local_risk']['checkpoint_sha256']==plan['checkpoint_sha256']
    assert SEED not in read(a.fit/'plan.json')['protected_never_gradient']
    index,options=next((i,opts) for s,i,opts in plan['origins'] if s==SEED)
    current=a.later/'endings'/f'seed-{SEED}-index-{index}'/'verification.json'
    origin=read(current)
    assert origin['seed']==SEED and origin['branch_index']==index and not origin['source_student_clear']
    used={r['option'] for r in origin['arms']}; remaining=sorted(set(options)-used)
    assert len(remaining)+len(used)==len(options) and len(remaining)>0
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    save_json(a.out/'plan.json',{'training_only':True,'source_sha256':sha256(__file__),'seed':SEED,'source_index':index,
        'checkpoint_sha256':fixed,'ordinary_sha256':sha256(BINARY),'Phi_sha256':sha256(REFERENCE),
        'reused_ending_proof_sha256':sha256(current),'source_episode_sha256':record['source_record_sha256'],
        'all_selectable_options':options,'new_options':remaining,'SDL_AUDIODRIVER':'dummy'})
    pieces=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        dest=a.out/f'seed-{SEED}-index-{index}'
        jobs=[pool.submit(group,dest,remaining[j:j+3],path,record,origin) for j in range(0,len(remaining),3)]
        for job in as_completed(jobs):
            pieces.extend(job.result())
            save_json(a.out/'progress.json',{'new_fully_replayed_endings':len(pieces)})
    all_arms=sorted(origin['arms']+pieces,key=lambda r:r['option'])
    assert {r['option'] for r in all_arms}==set(options)
    result={'training_only':True,'seed':SEED,'branch_index':index,'actual_reused_complete_replays':len(used),
        'actual_new_native_replays':len(pieces),'actual_all_ending_labels':len(all_arms),
        'actual_new_controls':sum(r['controls'] for r in pieces),'actual_winning_options':[r['option'] for r in all_arms if r['normal_cleared']],
        'private_audio_configs_muted':2*len(pieces),'gradient_updates':0}
    save_json(a.out/'verification.json',{**result,'row':{**origin,'arms':all_arms}})
    print('full 6B low stock choice sweep',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('student','cohort','later','fit','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
