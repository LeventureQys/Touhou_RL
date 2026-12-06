"""Probe short action alternatives on the repeated student's actual trajectories."""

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
from tools.rl.v906_logic_rescue import AttachedBranches
from tools.rl.v1095_private_fork_probe import restore
from tools.rl.v1371_onpolicy_option_counterfactuals import probe_group, independent_case
from tools.rl.v1541_west8_trigger_endings import BINARY, GAME, REFERENCE, identity
from tools.rl.v1591_stage5_action_hit_probe import FORK_BINARY, FORK_SHA
from tools.rl.v1636_early_terminal_credit_fit import read
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv, risk_active
from touhou_rl.training_arena.logic import sha256

HORIZON=48
CHOICES=[0]+list(range(1,37,2))


def probe(task,start_stages=(4,5)):
    entry,ix,model_path,expected_sha,output=task
    torch.set_num_threads(1)
    assert sha256(model_path)==expected_sha
    model=torch.jit.load(str(model_path)).eval()
    source=Path(entry['source']); episode=read(source/'episode.json')
    assert episode['natural_start'] and episode['warm_prefix'] is None and not episode['continues']
    assert sha256(source/'episode.json')==entry['source_record_sha256'] and episode['checkpoint_sha256']==expected_sha
    assert sha256(source/'trajectory.npz')==entry['trajectory_sha256']==episode['trajectory_sha256']
    with np.load(source/'trajectory.npz',allow_pickle=False) as f:
        arrays={k:f[k] for k in ('features','action','mask','frame','stage','option','option_decision','native_deaths_delta')}
    with CampaignLogicEnv(FORK_BINARY,GAME,output/'parent') as parent:
        state,x,previous,cd=restore(parent,episode,arrays,ix)
        assert risk_active(state) and arrays['option_decision'][ix] and state['stage'] in start_stages
        frozen=AttachedBranches(parent); h=frozen.hash(); s=parent.state(); debug=parent.client.debug()
        assert debug['threads']=='1' and debug['subthread']==debug['setupState']=='0'
        template=frozen.park(); rows=[]
        for start in range(0,len(CHOICES),6):
            rows.extend(probe_group(parent,template,output/f'branches-{start}',CHOICES[start:start+6],previous,cd,model,x,HORIZON))
            assert frozen.hash()==h and parent.state()==s
        original=int(arrays['option'][ix]); assert original in CHOICES
        expected=next(row for row in rows if row['option_id']==original)
        n=len(expected['actions'])
        # Verify the complete 96-frame path of the unmodified student, not
        # only the first few inputs held by its initial option.
        assert n==HORIZON and np.array_equal(expected['actions'],arrays['action'][ix:ix+n])
        assert np.array_equal(expected['features'],arrays['features'][ix:ix+n])
        ranked=sorted(rows,key=lambda r:(tuple(r['score']),r['option_id']))
        winner=int(ranked[0]['option_id'])
        replay_ids=sorted({0,original,winner})
        audits=[independent_case(episode,arrays,ix,next(r for r in rows if r['option_id']==c),output/f'audit-{c:02d}') for c in replay_ids]
        assert frozen.hash()==h and parent.state()==s
    trace=output/'trace.npz'
    actions=np.full((len(rows),HORIZON),-1,np.int16)
    lengths=np.array([len(r['actions']) for r in rows],np.int16)
    for j,r in enumerate(rows):
        actions[j,:lengths[j]]=r['actions']
    scores=np.asarray([r['score'] for r in rows])
    np.savez_compressed(trace,initial_features=x,physical_controls=actions,actual_lengths=lengths,
        current_option_ids=np.asarray(CHOICES),native_scores=scores)
    result={'seed':episode['seed'],'source_index':ix,'stage':int(arrays['stage'][ix]),'option_ids':CHOICES,
        'original_option':original,'source_student_clear':episode['normal_cleared'],'best_native_short_option':winner,
        'original_prefix96_exact':True,'parent_state_and_hash_unchanged':True,
        'alternative_strict_short_improvement_exists':tuple(ranked[0]['score'][:5])<tuple(expected['score'][:5]),
        'original_short_fatal':bool(expected['score'][2]),'best_short_fatal':bool(ranked[0]['score'][2]),
        'audits':audits,'trace_sha256':sha256(trace),'trace':str(trace),'original_episode_sha256':entry['source_record_sha256']}
    save_json(output/'verification.json',result)
    print('on-policy branch',episode['seed'],ix,original,winner,flush=True)
    return result


def main(a):
    identity(); assert sha256(FORK_BINARY)==FORK_SHA
    p=read(a.source/'plan.json'); v=read(a.source/'verification.json'); f=read(a.fit/'plan.json')
    assert p['training_only'] and v['training_only'] and v['actual_roots']==v['native_full_replays']==4
    assert set(p['seeds']).isdisjoint(f['protected_never_gradient'])
    model=a.fit/'terminal.ts'; fixed=sha256(model)
    assert fixed==p['checkpoint_sha256']==read(a.fit/'verification.json')['models']['terminal']['checkpoint_sha256']
    selected=[]
    for entry in v['rows']:
        src=Path(entry['source']); proof=a.source/'audit'/f"student-{entry['seed']}"/'verification.json'
        assert sha256(proof)==entry['proof_sha256'] and read(proof)['all_replayed576_equal']
        assert sha256(src/'trajectory.npz')==entry['trajectory_sha256']
        with np.load(src/'trajectory.npz',allow_pickle=False) as d:
            s=d['stage']; c=d['option']; n=np.arange(len(s)); decision=d['option_decision'].astype(bool)
            pool=np.flatnonzero(decision&np.isin(s,[4,5])&(n>=2)&(n+64<len(s)))
            pool=pool[s[pool]==s[pool+64]]
            changes=pool[c[pool]>0]
            indices=changes[[0,-1]] if len(changes)>1 else np.unique(np.r_[changes,pool[len(pool)//2]])
        for i in indices:
            selected.append((entry,int(i),model,fixed,a.out/f"seed-{entry['seed']}-index-{i}"))
    assert len(selected) in range(4,9)
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    save_json(a.out/'plan.json',{'training_only':True,'seeds':p['seeds'],'source_proof_sha256':sha256(a.source/'verification.json'),
        'checkpoint_sha256':fixed,'Phi_sha256':sha256(REFERENCE),'ordinary_sha256':sha256(BINARY),'fork_sha256':FORK_SHA,
        'source_sha256':{q:sha256(q) for q in ('tools/rl/v1654_repeated_policy_onpolicy_branches.py','tools/rl/v1371_onpolicy_option_counterfactuals.py')},
        'SDL_AUDIODRIVER':'dummy','indices':[[task[0]['seed'],task[1]] for task in selected],
        'scope':'exact student decoder and continuation; first legal movement arm changes; real native96, not a full-game policy outcome'})
    cases=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        for f in as_completed([pool.submit(probe,task) for task in selected]):
            cases.append(f.result())
            save_json(a.out/'progress.json',{'actual_states':len(cases),'actual_branches':len(cases)*len(CHOICES)})
    cases.sort(key=lambda r:(r['seed'],r['source_index']))
    save_json(a.out/'verification.json',{'training_only':True,'actual_states':len(cases),'actual_branches':len(cases)*len(CHOICES),
        'independent_native_replays':sum(len(r['audits']) for r in cases),'original_96_all_equal':all(r['original_prefix96_exact'] for r in cases),
        'actual_strict_local_improvements':sum(r['alternative_strict_short_improvement_exists'] for r in cases),
        'gradient_updates':0,'rows':cases})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('source','fit','out'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
