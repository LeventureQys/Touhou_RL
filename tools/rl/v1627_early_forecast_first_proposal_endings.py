"""Measure full native endings for the exact first act of each early forecast gate."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v1058_terminal_branch_teacher import RECIPE
from tools.rl.v1508_early_stage_paired_endings import initialize, finish, prior_actions
from tools.rl.v1509_early_stage_paired_audit import reference, source_arrays
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1567_stage5_coverage_endings import check
from tools.rl.v1626_early_forecast_natural_audit import read
from touhou_rl.training_arena.logic import sha256

import torch


def trial(out, row, options):
    src=Path(row['source']); ep=read(src/'episode.json'); model=reference()
    assert sha256(src/'episode.json')==row['source_record_sha256']
    assert sha256(src/'trajectory.npz')==row['trajectory_sha256']==ep['trajectory_sha256']
    assert row['Phi_clear']==ep['normal_cleared'] and ep['seed']==row['seed']
    d=source_arrays(str(src)); labels={}; measurements={}
    for name,p in options:
        if p is None:
            labels[name]={'normal_cleared':row['Phi_clear'],'same_original_natural_history':True}
            continue
        i,a,stage=p['index'],p['action'],p['stage']
        key=(i,a)
        if key in measurements:
            labels[name]=measurements[key]
            continue
        assert stage in (4,5) and d['stage'][i]==d['stage'][i+4]==stage
        assert d['features'][i,3]==0 and d['features'][i,8]>.5 and d['frame'][i-1]==p['native_frame']
        assert d['action'][i]==p['prior_action'] and a!=p['prior_action'] and a%2==0
        case=out/f"seed-{row['seed']}-index-{i}-action-{a}"
        case.mkdir()
        arm='physical8'
        slot=initialize((case/arm,ep,d,i,arm,a))
        env=slot['env']; reason='terminal'
        try:
            with torch.inference_mode():
                while True:
                    s=slot['state']; status=slot['status']; n=slot['count']
                    if env.done or ((n+i)%32==0 and (status['supervisor']==9 or status['retry_menu'])):
                        assert env.frames<180000
                        break
                    assert env.frames<180000 and (n>=4 or s['stage']==stage)
                    x=slot['vector']
                    ref=int(prior_actions(model,x[None,:])[0]); current=a if n<4 else ref
                    mask=action_mask(current)
                    st,x2,cd,info,native=env.fast_step(current,mask,slot['cooldown'],RECIPE,2)
                    values={'features':x,'action':current,'mask':mask,'frame':env.frames,'stage':s['stage'],
                        'reference_action':ref,'forced_steps_before':max(0,4-n),
                        'native_deaths_delta':max(0.,st['deaths']-s['deaths']),
                        'native_bombs_spent':max(0.,s['bombs_remaining']-st['bombs_remaining']),'reward':0.}
                    for k,v in values.items():
                        slot['arrays'][k][n]=v
                    slot.update(state=st,vector=x2,cooldown=cd,status=native,count=n+1)
                    if native['stage']!=slot['visited'][-1]:
                        slot['visited'].append(native['stage'])
                        slot['events'].append({'frame':env.frames,'event':'stage_enter','native':dict(native),'state':dict(st)})
                    if info['terminated']:
                        reason='engine_exit'
                        break
            game=finish(slot,src,ep,i,reason)
        finally:
            if env.client is not None:
                env.close()
        proof=check((case/arm,case/'audit',True))
        assert proof['all_NN_actions_masks_memory_rewards_equal'] and proof['native_full576_replayed']
        assert game['normal_cleared']==proof['normal_cleared']
        record={'normal_cleared':proof['normal_cleared'],'controls':proof['decisions'],'first_proposal':p,
            'entry6B':proof.get('entry6B'),'audit_sha256':sha256(case/'audit'/'verification.json'),'path':str(case)}
        measurements[key]=labels[name]=record
    return {'seed':row['seed'],'Phi_clear':row['Phi_clear'],'policies':labels,'actual_arms':list(measurements.values())}


def main(source,out):
    identity()
    proof=read(source/'verification.json'); p=read(source/'plan.json')
    assert proof['actual_unseen_training_roots']==8 and p['training_only'] and proof['training_only']
    assert set(p['seeds'])=={r['seed'] for r in proof['rows']} and all(37400<=s<37432 for s in p['seeds'])
    names=p['head_order']
    assert len(names)==3
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'training_only':True,'source_proposal_proof_sha256':sha256(source/'verification.json'),
        'source_sha256':sha256(__file__),'binary_sha256':sha256(BINARY),'Phi_sha256':sha256(REFERENCE),
        'SDL_AUDIODRIVER':'dummy','seeds':p['seeds'],'scope':'one distinct actual first action for 8 frames, then frozen Phi to native terminal'})
    rows=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(trial,out,r,[(n,x['first_proposal']) for n,x in zip(names,r['gates'])]) for r in proof['rows']]
        for f in as_completed(futures):
            rows.append(f.result())
            save_json(out/'progress.json',{'actual_origins':len(rows),'rows':rows})
    rows.sort(key=lambda r:r['seed'])
    result={'training_only':True,'actual_training_roots':len(rows),'gradient_updates':0,'Phi_clears':sum(r['Phi_clear'] for r in rows),
        'candidate_clears':{name:sum(r['policies'][name]['normal_cleared'] for r in rows) for name in names},
        'actual_full576_replayed_endings':sum(len(r['actual_arms']) for r in rows),
        'actual_controls':sum(a['controls'] for r in rows for a in r['actual_arms']),'rows':rows}
    save_json(out/'verification.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a.source,a.out)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
