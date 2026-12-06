"""Test whether measured short-bench hit differences survive to the native ending."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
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
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1557_stage5_first_trigger_endings import paired_endings
from tools.rl.v1567_stage5_coverage_endings import check,start
from tools.rl.v1572_stage5_timing_contrasts import baseline
from tools.rl.v1591_stage5_action_hit_probe import HORIZON
from touhou_rl.training_arena.logic import sha256


def read(p):
    return json.loads(p.read_text())


def priority(candidate, prior):
    arm=candidate['forced_action']
    return ((arm%2)!=(prior%2), (arm//36)!=(prior//36), (arm//2)%2!=(prior//2)%2, arm)


def make_plan(pilot, expanded, outcomes):
    old=read(outcomes/'verification.json')
    known={(r['seed'],r['index'],r['action']) for r in old['rows'] if r['terminal'] is not None}
    cases={c['seed']:c for c in read(expanded/'plan.json')['cases']}
    protect, recovery = [], []
    for directory in (pilot,expanded):
        doc=read(directory/'verification.json')
        assert doc['training_only']
        for row in doc['rows']:
            seed, index = row['seed'], row['index']
            assert 37400<=seed<37432 and row['parent_origin_unchanged']
            assert row['source_record_sha256']==cases[seed]['record_sha256']
            assert row['source_trajectory_sha256']==cases[seed]['trajectory_sha256']
            arms=row['native_branches']
            assert arms[0]['arm']=='Phi'
            waiting=[(j,a) for j,a in enumerate(arms[1:],1) if (seed,index,a['forced_action']) not in known]
            safer=[(j,a) for j,a in waiting if a['first_hit_frames'] is None]
            hit=[(j,a) for j,a in waiting if a['first_hit_frames'] is not None]
            if not safer or not hit:
                continue
            if arms[0]['first_hit_frames'] is None and (directory!=expanded or not row['source_Phi_clear']):
                continue
            selected=[min(safer,key=lambda pair:priority(pair[1],row['prior_action'])),
                min(hit,key=lambda pair:(pair[1]['first_hit_frames'],priority(pair[1],row['prior_action'])))]
            assert selected[0][1]['forced_action']!=selected[1][1]['forced_action']
            record={**row,'case':cases[seed],'arms':{name:{'index_in_short_archive':j,**a}
                for name,(j,a) in zip(('short_no_hit','short_hit'),selected)}}
            if arms[0]['first_hit_frames'] is None:
                protect.append(record)
            else:
                recovery.append(record)
    protect=sorted(protect,key=lambda a:(a['seed'],a['index']))
    picked=[]
    for rec in protect:
        if rec['seed'] not in {r['seed'] for r in picked}:
            picked.append(rec)
    planned=recovery+picked[:4]
    assert len(planned)==len({(r['seed'],r['index']) for r in planned})
    assert recovery and picked
    return planned


def short_parity(folder, arm, proof):
    short=Path(proof['trace'])
    long=folder/'trajectory.npz'
    short_j=arm['index_in_short_archive']
    assert sha256(short)==proof['trace_sha256']
    ep=read(folder/'episode.json')
    assert sha256(long)==ep['trajectory_sha256'] and ep['forced_action']==arm['forced_action']
    with np.load(short,allow_pickle=False) as x,np.load(long,allow_pickle=False) as y:
        assert np.array_equal(x['actions'][short_j],y['action'][:HORIZON])
        features=y['features'][:HORIZON+1]
        assert np.array_equal(features[:-1],x['observations'][short_j])
        assert np.array_equal(features[1:,8:12].argmax(-1),x['player_states'][short_j])
        assert np.array_equal(features[1:,5]*4,x['deaths'][short_j])
        assert np.array_equal(features[1:,3]*8,x['bombs'][short_j])


def main(pilot, expanded, outcomes, out):
    identity()
    selection=make_plan(pilot,expanded,outcomes)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    files=(Path(__file__).relative_to(ROOT).as_posix(),'tools/rl/v1557_stage5_first_trigger_endings.py',
        'tools/rl/v1567_stage5_coverage_endings.py','tools/rl/v1508_early_stage_paired_endings.py',
        'tools/rl/v1509_early_stage_paired_audit.py','touhou_rl/training_arena/campaign_logic.py')
    locked={p:sha256(p) for p in files}
    save_json(out/'plan.json',{'training_only':True,'selected':selection,'source_sha256':locked,
        'short_native_proof':{str(p):sha256(p/'verification.json') for p in (pilot,expanded,outcomes)},
        'Phi_sha256':sha256(REFERENCE),'SDL_AUDIODRIVER':'dummy',
        'scope':'actual endings on pairs measured to differ at 32 frames; exclude already known endings'})
    model=torch.jit.load(str(REFERENCE)).eval()
    audits, scored=[],[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as auditors:
        for off in range(0,len(selection),2):
            group=selection[off:off+2]
            assert all(sha256(p)==h for p,h in locked.items())
            jobs, roots={},{}
            for r in group:
                source,ep,d=baseline(r['case'])
                key=(r['seed'],r['index'])
                place=out/f"seed-{r['seed']}-row-{r['index']}"
                place.mkdir()
                roots[key]=r,place
                jobs[key]=[(place/name,ep,d,r['index'],name,arm['forced_action'],source) for name,arm in r['arms'].items()]
            finished=paired_endings([j for a in jobs.values() for j in a],model,start)
            requests=[]
            output_by_seed_frame={(r['seed'],r['frame']):(r,p) for r,p in roots.values()}
            for r in finished:
                case,place=output_by_seed_frame[(r['seed'],r['origin_frame'])]
                name=r['arm']
                short_parity(place/name,case['arms'][name],case)
                requests.append((place/name,place/f'audit-{name}',True))
            checked=list(auditors.map(check,requests))
            assert all(r['native_full576_replayed'] and r['all_NN_actions_masks_memory_rewards_equal'] for r in checked)
            for r in group:
                hits={x['arm']:x for x in checked if x['seed']==r['seed'] and x['origin_state']['frame']==r['frame']}
                a,b=hits['short_no_hit'],hits['short_hit']
                assert a['origin_state']==b['origin_state'] and a['origin_native']==b['origin_native']
                scored.append({'seed':r['seed'],'source_index':r['index'],'Phi_clear':r['source_Phi_clear'],
                    'Phi_hit32':r['native_branches'][0]['first_hit_frames'] is not None,
                    'same_origin_ordinary32_frame_parity':True,'no_hit_clear':a['normal_cleared'],
                    'hit_clear':b['normal_cleared'],'no_hit_6B_entry':a['entry6B'],'hit_6B_entry':b['entry6B']})
            audits.extend(checked)
            save_json(out/'progress.json',{'audited_pairs':len(scored),'audited_branches':len(audits),'rows':scored})
    assert len(scored)==len(selection) and len(audits)==2*len(selection)
    report={'actual_pairs':len(scored),'actual_native_endings':len(audits),
        'actual_controls':sum(r['decisions'] for r in audits),'actual_native_replays':len(audits),
        'no_hit_only_win':sum(r['no_hit_clear'] and not r['hit_clear'] for r in scored),
        'hit_only_win':sum(r['hit_clear'] and not r['no_hit_clear'] for r in scored),
        'same_endings':sum(r['hit_clear']==r['no_hit_clear'] for r in scored),'training_only':True,'new_optimizer_updates':0}
    save_json(out/'verification.json',{**report,'rows':scored,'audits':audits})
    print('short-hit pairs measured to full endings',report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('pilot','expanded','outcomes','out'):
        parser.add_argument('--'+name,required=True,type=Path)
    a=parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a.pilot,a.expanded,a.outcomes,a.out)
    except Exception as e:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(e)})
        raise
