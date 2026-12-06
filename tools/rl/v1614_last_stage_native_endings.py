"""Measure native late-6B rescue coverage on previously unseen training failures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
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
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import BINARY, REFERENCE
from tools.rl.v1377_fullending_option_teacher import main as collect
from tools.rl.v1378_fullending_teacher_audit import audit
from tools.rl.v1541_west8_trigger_endings import identity
from touhou_rl.training_arena.logic import sha256

OPTIONS = [0] + list(range(1,36,2))


def read(p):
    return json.loads(p.read_text())


@lru_cache(maxsize=1)
def origin_trace(source):
    with np.load(Path(source)/'trajectory.npz',allow_pickle=False) as d:
        return {k:d[k] for k in ('features','action','mask','frame','stage','native_deaths_delta','native_bombs_spent','reward')}


def validate(job):
    source, checkpoint, out, replay = job
    result = audit(source,checkpoint,out,replay=replay)
    assert result['all_actual72_inputs_equal'] and result['all_option_memory_equal']
    assert result['native_events_and_terminal_reward_equal']
    if replay:
        assert result['native_final_equal'] and result['all_replayed576_equal']
    row = read(source/'episode.json')
    with np.load(source/'trajectory.npz',allow_pickle=False) as d:
        assert not d['option'][4:].any(), 'continuation has to follow unmodified Phi'
        if row['forced_option']==0:
            origin=row['warm_prefix']
            original=origin_trace(origin['source'])
            original_row=read(Path(origin['source'])/'episode.json')
            j=origin['source_decisions']
            for k,v in original.items():
                assert np.array_equal(d[k],v[j:]),(k,'exact original ending')
            assert row['final_native_status']==original_row['final_native_status']
            assert row['normal_cleared']==original_row['normal_cleared']
            assert all(row['final_state'][k]==v for k,v in original_row['final_state'].items() if k!='stage_generation')
            result['original_complete_suffix_exact']=True
            save_json(out/'verification.json',result)
    return result


def main(survey, out):
    identity()
    doc=read(survey/'verification.json')
    assert doc['training_only'] and len(doc['rows'])==9
    selected=[]
    for reason in ('ending_without_verified_clear','game_over'):
        selected.append(next(r for r in doc['rows'] if r['native_end']==reason and set(r['legal_starts'])=={'4','12'}))
    assert all(37400<=r['seed']<37432 for r in selected)
    checkpoint=Path(doc['eight_frame_wrapper'])
    assert sha256(checkpoint)==doc['eight_frame_wrapper_sha256']
    current, reference=(torch.jit.load(str(p)).eval() for p in (checkpoint,REFERENCE))
    assert current.commitment_steps==4 and current.option_count==37
    assert all(torch.equal(t,current.reference.state_dict()[k]) for k,t in reference.state_dict().items())
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    sources=(Path(__file__).relative_to(ROOT).as_posix(),'tools/rl/v1377_fullending_option_teacher.py',
        'tools/rl/v1378_fullending_teacher_audit.py','tools/rl/v1095_private_fork_probe.py',
        'touhou_rl/training_arena/campaign_logic.py','touhou_rl/training_arena/logic.py')
    locked={p:sha256(p) for p in sources}
    save_json(out/'plan.json',{'training_only':True,'selected':selected,'forced_options':OPTIONS,
        'followup':'actual native ending; one legal 8-frame alternative, then dynamic Phi',
        'source_sha256':locked,'survey_sha256':sha256(survey/'verification.json'),
        'ordinary_binary_sha256':sha256(BINARY),'phi_sha256':sha256(REFERENCE),
        'checkpoint_sha256':sha256(checkpoint),'SDL_AUDIODRIVER':'dummy'})
    states=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        for row in selected:
            source=Path(row['source'])
            assert row['source_record_sha256']==sha256(source/'episode.json')
            assert row['trajectory_sha256']==sha256(source/'trajectory.npz')
            for lead,index in row['legal_starts'].items():
                assert all(sha256(p)==h for p,h in locked.items())
                arms=out/f"seed-{row['seed']}-lead-{lead}"
                collect(SimpleNamespace(source=source,checkpoint=checkpoint,out=arms,index=index,choices=OPTIONS,batch=6))
                info=read(arms/'results.json')
                winning=set(info['winning_options'])
                assert not winning.intersection({0})
                jobs=[(arms/f'option-{a:02d}'/f"campaign-{row['seed']}",checkpoint,arms/f'audit-{a:02d}',
                    a in winning|{0,1}) for a in OPTIONS]
                checks=list(pool.map(validate,jobs))
                assert checks[0]['original_complete_suffix_exact']
                assert winning=={r['forced_option'] for r in checks if r['normal_cleared']}
                states.append({'seed':row['seed'],'lead_decisions':int(lead),'source_index':index,'winning_options':sorted(winning),
                    'original_suffix_exact':True,'all_choices_audited':True,'run':str(arms),'checks':checks,
                    'actual_controls':sum(r['decisions'] for r in checks),
                    'native_replays':sum(r.get('all_replayed576_equal',False) for r in checks)})
                save_json(out/'progress.json',{'completed_states':len(states),'actual_ending_labels':len(OPTIONS)*len(states),
                    'states_with_wins':sum(bool(r['winning_options']) for r in states)})
    assert len(states)==4
    result={'actual_failed_training_roots':len(selected),'actual_states':len(states),'actual_full_endings':len(states)*len(OPTIONS),
        'actual_suffix_controls':sum(r['actual_controls'] for r in states),'native_full576_replays':sum(r['native_replays'] for r in states),
        'states_with_rescues':sum(bool(r['winning_options']) for r in states),
        'actual_winning_actions':sum(len(r['winning_options']) for r in states),
        'training_only':True,'new_greedy_policy_evaluated':False,'gradient_updates':0}
    save_json(out/'verification.json',{**result,'states':states})
    print('late-6B terminal branches verified',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--survey',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args.survey,args.out)
    except Exception as e:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(e)})
        raise
