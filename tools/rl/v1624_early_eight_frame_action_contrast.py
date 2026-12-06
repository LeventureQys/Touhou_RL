"""Verify eight-frame execution against the existing 32-frame teacher action labels."""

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

from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v906_logic_rescue import AttachedBranches
from tools.rl.v1058_terminal_branch_teacher import RECIPE
from tools.rl.v1194_reactive_full_teacher import query
from tools.rl.v1541_west8_trigger_endings import BINARY, GAME, REFERENCE, identity
from tools.rl.v1591_stage5_action_hit_probe import FORK_BINARY, FORK_SHA
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv


def read(path):
    return json.loads(path.read_text())


def restore(env, seed, ep, prefix, previous, last, cd, expected):
    assert env.reset(seed)==ep['reset_state'] and env.reset_reply['hash']==ep['reset_hash']
    _, info=env.sequence(prefix[:-2]); assert not info['terminated']
    env.observe(previous,cd,RECIPE)
    state,x,cd,info,status=env.fast_step(last,int(prefix[-1]),cd,RECIPE,2)
    assert len(prefix)==env.frames and not info['terminated'] and status['retries']==status['practice']==0
    assert np.array_equal(x,expected)
    return state,x,cd


def audit(destination, row, initial, expected):
    horizon=len(expected['actions'])
    assert horizon==16
    with PhaseLogicEnv(BINARY,GAME,destination) as env:
        state,x,cd=restore(env,*initial)
        deaths=state['deaths']; fatal_at=17
        for i,action in enumerate(expected['actions']):
            assert np.array_equal(x,expected['observations'][i])
            before=state
            state,x,cd,info,native=env.fast_step(action,action_mask(action),cd,RECIPE,2)
            assert not info['terminated'] and state['stage']==row['stage']
            fatal=(before['player_state'] in (0,3) and state['player_state']==2 and state['bombs_remaining']<=0) or state['deaths']>deaths
            if fatal:
                fatal_at=min(fatal_at,i)
        assert fatal_at==expected['fatal_at'] and native==expected['status']
        assert all(v==expected['state'][k] for k,v in state.items() if k!='stage_generation')
    return env.audio


def measure(job):
    seed, entry, source, rows, out=job
    ep=read(source/'episode.json')
    assert ep['seed']==seed and ep['normal_cleared'] and ep['checkpoint_sha256']==sha256(REFERENCE)
    assert sha256(source/'episode.json')==entry['episode_sha256']
    assert sha256(source/'independent-audit'/'verification.json')==entry['independent_replay_sha256']
    assert sha256(source/'trajectory.npz')==ep['trajectory_sha256']
    torch.set_num_threads(1)
    model=torch.jit.load(str(REFERENCE)).eval()
    with np.load(source/'trajectory.npz',allow_pickle=False) as d:
        features, actions, masks, frames=(d[k] for k in ('features','action','mask','frame'))
    steps=np.diff(np.r_[0,frames]); assert ((steps>=0)&(steps<=2)).all()
    prefixes=np.repeat(masks,steps).astype(np.uint16)
    checks=[]
    for row in rows:
        i=row['index']; expected=np.asarray(row['observation522'],dtype=np.float32)
        assert steps[i-1]==2 and np.array_equal(expected,features[i])
        args=(seed,ep,prefixes[:frames[i-1]],int(actions[i-2]),int(actions[i-1]),round(float(features[i-1,393])*32),expected)
        folder=out/f'seed-{seed}-index-{i}'
        choices=[None if a<0 else a for a in row['physical_action']]
        assert len(choices)==len(set(choices))==37 and choices[0] is None
        with PhaseLogicEnv(FORK_BINARY,GAME,folder/'parent') as env:
            state,vector,cd=restore(env,*args)
            assert state['player_state']==0 and state['stage']==row['stage'] and state['bombs_remaining']==0
            attached=AttachedBranches(env)
            original_hash=attached.hash()
            debug=env.client.debug()
            assert debug['threads']=='1' and debug['setupState']==debug['subthread']=='0'
            template=attached.park()
            arms=[]
            for j in range(0,len(choices),8):
                arms.extend(query(env,template,folder/f'fork-{j}',choices[j:j+8],int(actions[i-1]),cd,model,16,4))
            assert attached.hash()==original_hash and state==env.state()
        assert all(len(a['actions'])==16 and a['state']['stage']==row['stage'] for a in arms)
        assert [a['choice'] for a in arms]==choices and arms[0]['fatal_at']==row['fatal_held32'][0]<16
        n8=np.array([a['fatal_at'] for a in arms]); n32=np.array(row['fatal_held32'])
        differs=(n8<16)!=(n32<16)
        picked = choices.index(None if row['teacher_selected']<0 else row['teacher_selected'])
        replayed = {0,picked}
        for direction in (True,False):
            sample=np.flatnonzero(differs & ((n8<16)==direction))
            if len(sample):
                replayed.add(int(sample[0]))
        audio={str(j):audit(folder/f'normal-{j}',row,args,arms[j]) for j in sorted(replayed)}
        trace=folder/'comparison.npz'
        np.savez_compressed(trace,initial=vector,physical_actions=row['physical_action'],fatal_held32=n32,
            fatal_held8_then_phi=n8,actions=np.asarray([r['actions'] for r in arms]),final522=np.stack([r['vector'] for r in arms]))
        result={k:row[k] for k in ('seed','index','stage','physical_action','teacher_selected','fatal_held32')}
        result.update(fatal_held8_then_phi=n8.tolist(),parent_unchanged=True,native_controls_replayed=len(replayed)*16,
            independently_replayed_arm_indices=sorted(replayed),trace_sha256=sha256(trace),normal_audio=audio,parent_audio=env.audio)
        save_json(folder/'verification.json',result)
        checks.append(result)
        print('native eight-frame action contrast',seed,row['stage'],i,int(differs.sum()),flush=True)
    return checks


def main(teacher,data,out):
    identity()
    assert sha256(FORK_BINARY)==FORK_SHA
    manifest=read(teacher/'verification.json'); assert manifest['training_only'] and manifest['actual_roots']==2
    proof=read(data/'verification.json'); assert proof['training_only'] and proof['seeds']==[37408,37409]
    archive=data/'local_actions.npz'; assert sha256(archive)==proof['data_sha256']
    selected=[]
    with np.load(archive,allow_pickle=False) as d:
        x=d['features']; seeds=d['seed']; stage=d['stage']
        for seed in proof['seeds']:
            for s in (4,5):
                candidates=np.flatnonzero((seeds==seed)&(stage==s)&(x[:,3]==0)&(x[:,8]>.5))
                assert len(candidates)>=6
                for j in candidates[np.linspace(1,len(candidates)-2,3,dtype=int)]:
                    selected.append({'seed':seed,'index':int(d['source_index'][j]),'stage':s,
                        'observation522':x[j,:522].tolist(),'physical_action':d['physical_action'][j].tolist(),
                        'fatal_held32':d['native_first_fatal_step'][j].tolist(),'teacher_selected':int(d['teacher_selected_action'][j])})
    assert len(selected)==12
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'training_only':True,'source_sha256':sha256(__file__),'Phi_sha256':sha256(REFERENCE),
        'ordinary_sha256':sha256(BINARY),'fork_sha256':FORK_SHA,'SDL_AUDIODRIVER':'dummy',
        'two_seeds_each_two_stages_three_spread_origins':[{k:r[k] for k in ('seed','stage','index')} for r in selected],
        'new_data_proof_sha256':sha256(data/'verification.json'),'teacher_proof_sha256':sha256(teacher/'verification.json'),
        'measured_horizon_frames':32,'force_then_phi_frames':8})
    jobs=[]
    for entry in manifest['rows']:
        seed=entry['seed']
        jobs.append((seed,entry,teacher/f'seed-{seed}',[r for r in selected if r['seed']==seed],out))
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        measured=[r for shard in pool.map(measure,jobs) for r in shard]
    old=np.asarray([r['fatal_held32'] for r in measured])<16
    new=np.asarray([r['fatal_held8_then_phi'] for r in measured])<16
    save_json(out/'verification.json',{'training_only':True,'actual_origins':len(measured),'actual_native_arms':new.size,
        'hold32_risky_to_eight_safe':int(np.sum(old&~new)), 'hold32_safe_to_eight_risky':int(np.sum(~old&new)),
        'ordinary_native_replays':sum(len(r['independently_replayed_arm_indices']) for r in measured),
        'unchanged_dynamic_phi_origins':int(np.sum(old[:,0]==new[:,0])),'rows':measured,'gradient_updates':0})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('teacher','data','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a.teacher,a.data,a.out)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
