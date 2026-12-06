"""Acquire first-intervention outcome pairs on the new gradient-only natural cohort."""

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

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1377_fullending_option_teacher import batch_campaigns
from tools.rl.v1378_fullending_teacher_audit import audit
from tools.rl.v1541_west8_trigger_endings import BINARY,REFERENCE,identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from touhou_rl.training_arena.logic import sha256


def measure(row,path,checkpoint,out):
    torch.set_num_threads(1)
    assert sha256(path)==checkpoint
    seed=row['seed']; src=Path(row['source'])
    course=read(src/'episode.json')
    assert course['seed']==seed and course['natural_start'] and course['warm_prefix'] is None and not course['continues']
    assert sha256(src/'episode.json')==row['record_sha256']
    assert sha256(src/'trajectory.npz')==row['trajectory_sha256']==course['trajectory_sha256']
    with np.load(src/'trajectory.npz',allow_pickle=False) as archive:
        data={key:archive[key] for key in ('features','action','mask','frame','stage','option','option_decision')}
    assert not data['option'].any()
    x=data['features']; stage=data['stage']
    model=torch.jit.load(str(path)).eval()
    legal=(stage==7)&((x[:,8]>.5)|(x[:,11]>.5))&(x[:,3]==0)&data['option_decision'].astype(bool)
    decisions=np.flatnonzero(legal)
    proposal=None
    inspected=0
    with torch.inference_mode():
        for index in decisions:
            inputs=torch.from_numpy(x[index])
            option=int(model(inputs)[0].argmax())
            inspected+=1
            if option:
                proposal=(int(index),option)
                break
    stem=out/f'seed-{seed}'
    meta={'seed':seed,'Phi_clear':course['normal_cleared'],'single_row_decisions_checked':inspected,
        'source_record_sha256':row['record_sha256'],'source_trajectory_sha256':row['trajectory_sha256'],'first_proposal':proposal}
    if proposal is None:
        assert inspected==len(decisions)
        stem.mkdir(exist_ok=False)
        value={**meta,'same_as_Phi_by_complete_online_scan':True,'arms':[]}
        save_json(stem/'verification.json',value)
        return value
    index,option=proposal
    assert option%2==1 and 0<option<37
    proposed=((option-1)//2)*4+(int(data['action'][index])//2%2)*2
    assert proposed!=data['action'][index]
    options=[0,option]
    episodes=batch_campaigns(stem,[seed]*2,path,src,course,data,index,options)
    arms=[]; count=0
    for ep in episodes:
        c=ep['forced_option']
        root=stem/f'option-{c:02d}'/f'campaign-{seed}'
        review=stem/f'audit-{c:02d}'
        evidence=audit(root,path,review,replay=True)
        assert ep['end']!='frame_cap' and evidence['all_replayed576_equal'] and evidence['native_final_equal']
        assert evidence['all_actual72_inputs_equal'] and evidence['all_option_memory_equal']
        for cfg in (root/'game'/'th08.cfg',review/'engine'/'game'/'th08.cfg'):
            decoded=decode(cfg)
            assert all(decoded.get(k)==0 for k in FIELDS),str(cfg)
            count+=1
        arms.append({'option':c,'normal_cleared':ep['normal_cleared'],'audited_controls':evidence['decisions'],
            'source':str(root),'episode_sha256':sha256(root/'episode.json'),'audit_sha256':sha256(review/'verification.json')})
    assert {a['option'] for a in arms}==set(options)
    value={**meta,'frame':int(data['frame'][index-1]),'private_audio_configs_muted':count,'arms':sorted(arms,key=lambda a:a['option'])}
    save_json(stem/'verification.json',value)
    return value


def main(args):
    identity()
    locations=read(args.cohort/'plan.json'); observations=read(args.cohort/'verification.json')
    protected=read(args.base/'plan.json')['protected_never_gradient']
    fit=read(args.base/'verification.json')
    path=args.base/'local_risk.ts'; checkpoint=sha256(path)
    assert locations['training_only'] and observations['training_only'] and observations['all_actions_are_frozen_reference']
    assert len(locations['seeds'])==observations['actual_audited_games']==16
    assert set(locations['seeds']).isdisjoint(protected) and checkpoint==fit['models']['local_risk']['checkpoint_sha256']
    for row in observations['rows']:
        old=args.cohort/'audit'/f"Phi-{row['seed']}"/'verification.json'
        assert sha256(old)==row['proof_sha256'] and read(old)['all_actual72_inputs_equal']
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,args.out/Path(__file__).name)
    save_json(args.out/'plan.json',{'training_only':True,'seeds':locations['seeds'],'cohort_sha256':sha256(args.cohort/'verification.json'),
        'source_sha256':sha256(__file__),'checkpoint_sha256':checkpoint,'Phi_sha256':sha256(REFERENCE),
        'ordinary_sha256':sha256(BINARY),'SDL_AUDIODRIVER':'dummy',
        'scope':'first causal proposal on actual reference prefix, evaluate it and defer with the same frozen local-risk continuation'})
    rows=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        work=[pool.submit(measure,r,path,checkpoint,args.out) for r in observations['rows']]
        for finished in as_completed(work):
            rows.append(finished.result())
            save_json(args.out/'progress.json',{'audited_roots':len(rows),'full_native_replays':sum(len(r['arms']) for r in rows)})
    pairs=[r for r in rows if len(r['arms'])==2]
    assert len(rows)==16
    report={'training_only':True,'actual_gradient_updates':0,'audited_roots':len(rows),'actual_pairs':len(pairs),
        'full_native_replays':sum(len(r['arms']) for r in rows),'actual_controls':sum(a['audited_controls'] for r in rows for a in r['arms']),
        'proposed_over_defer':sum(r['arms'][1]['normal_cleared'] and not r['arms'][0]['normal_cleared'] for r in pairs),
        'defer_over_proposed':sum(r['arms'][0]['normal_cleared'] and not r['arms'][1]['normal_cleared'] for r in pairs),
        'private_audio_configs_muted':sum(r.get('private_audio_configs_muted',0) for r in rows)}
    save_json(args.out/'verification.json',{**report,'rows':sorted(rows,key=lambda r:r['seed'])})
    print('fresh first-proposal terminal pairs',report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cohort','base','out'):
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
