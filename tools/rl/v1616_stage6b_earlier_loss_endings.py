"""Test complete Normal outcomes before an earlier stockless 6B hit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE, BINARY
from tools.rl.v1377_fullending_option_teacher import main as collect
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1614_last_stage_native_endings import validate
from touhou_rl.training_arena.logic import sha256


def read(p):
    return json.loads(p.read_text())


def cases(survey, windows):
    origins, prior = (read(r/'verification.json') for r in (survey,windows))
    assert origins['training_only'] and prior['training_only']
    assert origins['source_cohort_sha256']==prior['input_cohort_sha256']
    picker = extract(prior['rows'])
    checkpoint = Path(origins['eight_frame_wrapper'])
    assert sha256(checkpoint)==origins['eight_frame_wrapper_sha256']
    references = {c['seed']:c for c in origins['rows']}
    selected=[]
    for reason in ('ending_without_verified_clear','game_over'):
        case=next(r for r in origins['rows'] if r['native_end']==reason and r['seed'] in picker)
        hit=picker[case['seed']]
        source=Path(references[case['seed']]['source'])
        assert sha256(source/'episode.json')==case['source_record_sha256'] and sha256(source/'trajectory.npz')==case['trajectory_sha256']
        index=hit['lead12_without_bomb']
        assert index is not None and index<case['last_hit'] and hit['control_row']<case['last_hit']
        with np.load(source/'trajectory.npz',allow_pickle=False) as d:
            assert d['stage'][index]==7 and d['option_decision'][index] and d['features'][index,3]==0
            reference=int(d['action'][index])
            focus=reference//36
            options=[0]+[1+2*(9*focus+move) for move in range(9)]
        selected.append({**case,'earlier_hit':hit,'source_index':index,'native_choices':options})
    return selected, checkpoint


def extract(rows):
    outcome={}
    for r in rows:
        if r['Phi_clear']:
            continue
        event=next((h for h in r['hit_events'] if h['lives_before']>0 and h['Bomb_before']==0
            and h['observed_death_within64_frames'] and h['lead12_without_bomb'] is not None),None)
        if event is not None:
            outcome[r['seed']]=event
    return outcome


def main(survey, windows, out):
    identity()
    chosen,checkpoint=cases(survey,windows)
    assert len(chosen)==2 and all(37400<=p['seed']<37432 for p in chosen)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    paths=(Path(__file__).relative_to(ROOT).as_posix(),'tools/rl/v1614_last_stage_native_endings.py',
        'tools/rl/v1377_fullending_option_teacher.py','tools/rl/v1378_fullending_teacher_audit.py',
        'tools/rl/v1095_private_fork_probe.py','touhou_rl/training_arena/campaign_logic.py')
    sources={p:sha256(p) for p in paths}
    save_json(out/'plan.json',{'training_only':True,'seeds':[r['seed'] for r in chosen],'cases':chosen,
        'source_sha256':sources,'survey_sha256':sha256(survey/'verification.json'),
        'resource_windows_sha256':sha256(windows/'verification.json'),
        'checkpoint_sha256':sha256(checkpoint),'Phi_sha256':sha256(REFERENCE),'binary_sha256':sha256(BINARY),
        'SDL_AUDIODRIVER':'dummy','scope':'first earlier stockless hit causing a death while at least one reserve life remains; preserve original focus and shot'})
    rows=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        for c in chosen:
            assert all(sha256(p)==v for p,v in sources.items())
            p=out/f"seed-{c['seed']}"
            collect(SimpleNamespace(source=Path(c['source']),checkpoint=checkpoint,out=p,
                index=c['source_index'],choices=c['native_choices'],batch=5))
            wins=set(read(p/'results.json')['winning_options'])
            assert 0 not in wins
            first_alt=c['native_choices'][1]
            checks=list(pool.map(validate,[(p/f'option-{a:02d}'/f"campaign-{c['seed']}",checkpoint,p/f'audit-{a:02d}',
                a in wins|{0,first_alt}) for a in c['native_choices']]))
            assert checks[0]['original_complete_suffix_exact']
            assert wins=={a['forced_option'] for a in checks if a['normal_cleared']}
            rows.append({'seed':c['seed'],'index':c['source_index'],'winning_options':sorted(wins),'actual_ending_labels':len(checks),
                'decisions':sum(r['decisions'] for r in checks),'complete_native_replays':sum(r.get('all_replayed576_equal',False) for r in checks),
                'all_control_and_outcome_audits_passed':True,'checks':checks})
            save_json(out/'progress.json',{'actual_finished_states':len(rows),'actual_ending_labels':sum(r['actual_ending_labels'] for r in rows)})
    result={'actual_training_origins':len(rows),'actual_ending_labels':sum(r['actual_ending_labels'] for r in rows),
        'actual_winning_options':sum(len(r['winning_options']) for r in rows),'actual_controls':sum(r['decisions'] for r in rows),
        'actual_complete_native_replays':sum(r['complete_native_replays'] for r in rows),'training_only':True,'gradient_updates':0}
    save_json(out/'verification.json',{**result,'rows':rows})
    print('earlier 6B endings verified',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('survey','windows','out'):
        parser.add_argument('--'+name,required=True,type=Path)
    a=parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a.survey,a.windows,a.out)
    except Exception as e:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(e)})
        raise
