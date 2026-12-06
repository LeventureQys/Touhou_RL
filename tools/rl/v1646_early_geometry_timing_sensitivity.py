"""Shift exactly the same measured eight-frame action by two native decisions."""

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

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1627_early_forecast_first_proposal_endings import trial
from tools.rl.v1636_early_terminal_credit_fit import read
from touhou_rl.training_arena.logic import sha256

SHIFTS=(-2,2)


def proposals(row):
    source=Path(row['source']); base=row['proposals']['geometry8']
    i=base['index']; action=base['action']; phase=base['stage']
    assert sha256(source/'episode.json')==row['source_record_sha256']
    assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
    accepted=[]; omitted=[]
    with np.load(source/'trajectory.npz',allow_pickle=False) as d:
        x,act,stage,frame=(d[k] for k in ('features','action','stage','frame'))
        for shift in SHIFTS:
            j=i+shift; prior=int(act[j]); lead=6-shift
            legal=(x[j,3]==0 and x[j,8]>.5 and stage[j]==stage[j+4]==phase
                and action!=prior and action//2%2==prior//2%2)
            if not legal:
                omitted.append({'lead':lead,'index':j,'prior_action':prior,'action':action,
                    'stage':int(stage[j]),'zero_Bomb':bool(x[j,3]==0),'live':bool(x[j,8]>.5)})
                continue
            accepted.append((f'lead{lead}',{'index':j,'action':action,'stage':phase,'prior_action':prior,
                'native_frame':int(frame[j-1]),'decision_lead_before_hit_action':lead,'same_action_as_lead6':True}))
    return accepted,omitted


def main(a):
    identity()
    p,v=(read(a.source/x) for x in ('plan.json','verification.json'))
    assert p['training_only'] and v['training_only'] and p['lead_native_decisions']==6
    assert v['actual_roots']==8 and v['native_replayed_endings']==16 and v['candidate_clears']['geometry8']==8
    assert all(37700<=r['seed']<37732 for r in p['selected'])
    jobs=[]; skips=[]
    for r in sorted(p['selected'],key=lambda w:w['seed']):
        verified=next(w for w in v['rows'] if w['seed']==r['seed'])['policies']['geometry8']
        assert verified['normal_cleared'] and verified['first_proposal']==r['proposals']['geometry8']
        proof=Path(verified['path'])/'audit'/'verification.json'
        assert sha256(proof)==verified['audit_sha256'] and read(proof)['native_full576_replayed']
        options,omitted=proposals(r)
        jobs.append((r,options)); skips.extend({'seed':r['seed'],**m} for m in omitted)
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    save_json(a.out/'plan.json',{'training_only':True,'source_sha256':sha256(__file__),
        'lead6_proof_sha256':sha256(a.source/'verification.json'),'Phi_sha256':sha256(REFERENCE),
        'ordinary_sha256':sha256(BINARY),'SDL_AUDIODRIVER':'dummy','skipped_invalid_comparisons':skips,
        'all_selected_variants':{str(r['seed']):opts for r,opts in jobs},
        'scope':'same physical action, lead4 versus lead8 before the baseline hit action; one eight-frame correction then frozen Phi'})
    rows=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        for f in as_completed([pool.submit(trial,a.out,r,options) for r,options in jobs]):
            rows.append(f.result())
            save_json(a.out/'progress.json',{'actual_roots':len(rows),'rows':rows})
    rows.sort(key=lambda r:r['seed'])
    result={'training_only':True,'actual_roots':len(rows),'lead6_clears':8,'Phi_clears':v['Phi_clears'],
        'native_replayed_arms':sum(len(r['actual_arms']) for r in rows),'actual_controls':sum(m['controls'] for r in rows for m in r['actual_arms']),
        'lead_clears':{label:{'available':sum(label in r['policies'] for r in rows),
                            'clears':sum(r['policies'][label]['normal_cleared'] for r in rows if label in r['policies'])} for label in ('lead4','lead8')},
        'rows':rows,'gradient_updates':0}
    assert result['native_replayed_arms']==16-len(skips)
    save_json(a.out/'verification.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a)
    except Exception as e:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(e)})
        raise
