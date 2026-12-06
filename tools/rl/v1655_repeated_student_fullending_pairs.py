"""Re-test short on-policy improvements through the native campaign ending."""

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
from tools.rl.v1377_fullending_option_teacher import batch_campaigns
from tools.rl.v1378_fullending_teacher_audit import audit
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from touhou_rl.training_arena.logic import sha256


def paired(case,source_meta,checkpoint,out,start_stages=(4,5),allowed_options=None,*,alternatives=1,ending_batch=None,required_options=()):
    source=Path(source_meta['source']); row=read(source/'episode.json'); seed=row['seed']; i=case['source_index']
    assert sha256(source/'episode.json')==source_meta['source_record_sha256']==case['original_episode_sha256']
    assert row['trajectory_sha256']==source_meta['trajectory_sha256']==sha256(source/'trajectory.npz')
    with np.load(source/'trajectory.npz',allow_pickle=False) as z:
        data={n:z[n] for n in ('features','action','mask','frame','stage','option','option_decision')}
    current=int(data['option'][i]); assert current==case['original_option']; assert int(data['stage'][i])==case['stage']
    trace=Path(case['trace']); assert sha256(trace)==case['trace_sha256']
    with np.load(trace,allow_pickle=False) as z:
        options=z['current_option_ids']; scores=z['native_scores']
        assert np.array_equal(z['initial_features'],data['features'][i])
    # If the best arm is the current one, test the next real alternative too.
    ordered=sorted(range(len(options)),key=lambda k:(tuple(scores[k]),int(options[k])))
    alternatives_ranked=[int(options[k]) for k in ordered if options[k]!=current and (allowed_options is None or options[k] in allowed_options)]
    assert alternatives_ranked and alternatives>0
    alt=alternatives_ranked[0]
    ordinal={int(c):j for j,c in enumerate(options)}
    assert set(required_options).issubset(ordinal)
    choices=sorted({0,current,*alternatives_ranked[:alternatives],*required_options})
    folder=out/f'seed-{seed}-index-{i}'
    episodes=[]
    batch=ending_batch or len(choices)
    for offset in range(0,len(choices),batch):
        group=choices[offset:offset+batch]
        episodes.extend(batch_campaigns(folder,[seed]*len(group),checkpoint,source,row,data,i,group,start_stages=start_stages))
    assert {r['forced_option'] for r in episodes}==set(choices) and all(r['end']!='frame_cap' for r in episodes)
    results=[]
    for r in episodes:
        c=r['forced_option']; origin=folder/f'option-{c:02d}'/f'campaign-{seed}'; review=folder/f'audit-{c:02d}'
        checked=audit(origin,checkpoint,review,replay=True,start_stages=start_stages)
        assert checked['all_actual72_inputs_equal'] and checked['all_option_memory_equal'] and checked['native_events_and_terminal_reward_equal']
        assert checked['all_replayed576_equal'] and checked['native_final_equal']
        if c==current:
            with np.load(origin/'trajectory.npz',allow_pickle=False) as replay:
                for k in ('features','action','mask','frame','stage','option','option_decision'):
                    assert np.array_equal(replay[k],data[k][i:]),(seed,k,'unchanged student suffix')
            assert row['normal_cleared']==r['normal_cleared'] and row['final_native_status']==r['final_native_status']
        results.append({'option':c,'normal_cleared':r['normal_cleared'],'controls':checked['decisions'],
            'independent_replay_sha256':sha256(review/'verification.json'),'episode_sha256':sha256(origin/'episode.json'),
            'measured_short_native_score':scores[ordinal[c]].tolist(),'exact_source_suffix':c==current,'source':str(origin)})
    value={'seed':seed,'branch_index':i,'stage':case['stage'],'actual_student_option':current,'short_suggested_alternative':alt,
        'source_student_clear':row['normal_cleared'],'arms':results}
    save_json(folder/'verification.json',value)
    return value


def main(a):
    identity()
    short=read(a.short/'verification.json'); student=read(a.student/'verification.json'); plan=read(a.student/'plan.json')
    assert short['training_only'] and student['training_only'] and short['original_96_all_equal']
    ck=a.fit/'terminal.ts'; fixed=sha256(ck); assert fixed==plan['checkpoint_sha256']
    fit=read(a.fit/'plan.json'); assert set(plan['seeds']).isdisjoint(fit['protected_never_gradient'])
    inputs={r['seed']:r for r in student['rows']}; picked=[]
    for s in plan['seeds']:
        cases=[r for r in short['rows'] if r['seed']==s]
        picked.append(min(cases,key=lambda r:(not r['alternative_strict_short_improvement_exists'],r['source_index'])))
    assert len(picked)==4
    a.out.mkdir(exist_ok=False)
    files=(Path(__file__),Path('tools/rl/v1377_fullending_option_teacher.py'),Path('tools/rl/v1378_fullending_teacher_audit.py'))
    sources={}
    for p in files:
        shutil.copy2(p,a.out/p.name)
        sources[p.relative_to(ROOT).as_posix() if p.is_absolute() else p.as_posix()]=sha256(p)
    save_json(a.out/'plan.json',{'training_only':True,'student_proof_sha256':sha256(a.student/'verification.json'),
        'paired_short_proof_sha256':sha256(a.short/'verification.json'),'source_sha256':sources,'checkpoint_sha256':fixed,
        'Phi_sha256':sha256(REFERENCE),'ordinary_sha256':sha256(BINARY),'SDL_AUDIODRIVER':'dummy',
        'queries':[(r['seed'],r['source_index']) for r in picked],
        'scope':'same natural input prefix, change one eight-frame option, then same frozen student to actual native ending'})
    rows=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        for f in as_completed([pool.submit(paired,r,inputs[r['seed']],ck,a.out) for r in picked]):
            rows.append(f.result())
            save_json(a.out/'progress.json',{'source_roots_done':len(rows),'audited_endings':sum(len(r['arms']) for r in rows)})
    rows.sort(key=lambda r:r['seed'])
    score={'training_only':True,'actual_origins':len(rows),'actual_replayed_ending_arms':sum(len(r['arms']) for r in rows),
        'actual_controls':sum(m['controls'] for r in rows for m in r['arms']),'exact_unchanged_full_suffixes':len(rows),
        'alternative_win_changes':sum(m['normal_cleared']!=r['source_student_clear'] for r in rows for m in r['arms']),
        'gradient_updates':0,'rows':rows}
    save_json(a.out/'verification.json',score)
    print('verified full ending on-policy alternatives',{k:v for k,v in score.items() if k!='rows'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('fit','student','short','out'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a)
    except Exception as e:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(e)})
        raise
