"""Replay actual teacher inputs through Stage 5, then use frozen Phi to Ending."""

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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v912_normal_campaign import cleared
from tools.rl.v938_full_campaign_hashes import replay
from tools.rl.v1058_terminal_branch_teacher import RECIPE
from tools.rl.v1541_west8_trigger_endings import BINARY, GAME, REFERENCE, identity
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv


def read(p):
    return json.loads(p.read_text())


def measure(job, allowed_seeds=range(37400,37432)):
    teacher, out, approved = job
    seed = approved['seed']
    source, folder = teacher/f'seed-{seed}', out/f'seed-{seed}'
    ep = read(source/'episode.json')
    assert ep['seed']==seed and seed in allowed_seeds and ep['normal_cleared']
    assert sha256(source/'episode.json')==approved['episode_sha256']
    assert sha256(source/'independent-audit'/'verification.json')==approved['independent_replay_sha256']
    assert sha256(source/'trajectory.npz')==ep['trajectory_sha256']
    assert ep['checkpoint_sha256']==sha256(REFERENCE)
    torch.set_num_threads(1)
    model = torch.jit.load(str(REFERENCE)).eval()
    with np.load(source/'trajectory.npz',allow_pickle=False) as trace:
        index = int(np.flatnonzero(trace['stage']==7)[0])
        events = [0,1,2,4,5,7]
        assert list(dict.fromkeys(trace['stage'][:index+1]))==events
        frames = np.diff(np.r_[0,trace['frame'][:index]])
        assert frames[-1]==2 and ((0<=frames)&(frames<=2)).all()
        prefix = np.repeat(trace['mask'][:index],frames).astype(np.uint16)
        last, previous = int(trace['action'][index-1]), int(trace['action'][index-2])
        cooldown = round(float(trace['features'][index-1,393])*32)
        origin = trace['features'][index].copy()
    masks, row_actions, observations, frame_counts = [], [], [], []
    with PhaseLogicEnv(BINARY,GAME,folder/'online') as env, torch.inference_mode():
        assert env.reset(seed)==ep['reset_state'] and env.reset_reply['hash']==ep['reset_hash']
        _, replay_info = env.sequence(prefix[:-2])
        assert not replay_info['terminated']
        env.observe(previous,cooldown,RECIPE)
        state, obs, cooldown, info, native = env.fast_step(last,int(prefix[-1]),cooldown,RECIPE,2)
        assert not info['terminated'] and env.frames==len(prefix) and state['stage']==7
        assert np.array_equal(obs,origin)
        entry = dict(state)
        while native['supervisor']!=9 and not native['retry_menu'] and not env.done:
            assert env.frames<180000 and state['stage']==7
            action = int(model(torch.from_numpy(obs))[0].argmax())
            mask = action_mask(action)
            before = env.frames
            observations.append(obs.copy())
            state, obs, cooldown, info, native = env.fast_step(action,mask,cooldown,RECIPE,2)
            row_actions.append(action)
            masks.append(mask)
            frame_counts.append(env.frames-before)
        won = cleared(native,events)
        frame_count = env.frames
        assert native['practice']==native['retries']==0 and masks
    trace_path = folder/'Phi-actions.npz'
    np.savez_compressed(trace_path,features=np.stack(observations),action=row_actions,
        masks=masks,actual_frames=frame_counts)
    full = np.r_[prefix,np.repeat(masks,frame_counts)].astype(np.uint16)
    assert len(full)==frame_count
    saved = folder/'actual_full_inputs.npy'
    np.save(saved,full)
    ordinary = replay(BINARY,GAME,folder/'replay',seed,full)
    assert ordinary['status']==native and ordinary['frames']==len(full)
    assert all(state[k]==v for k,v in ordinary['state'].items() if k!='stage_generation')
    result = {'seed':seed,'Phi_natural_cleared':False,'full_teacher_cleared':True,
        'teacher_until_6B_then_Phi_cleared':won,'frames':frame_count,'actual_6B_Phi_decisions':len(masks),
        'verified_first_6B_observation522':True,'first_6B_state':entry,'final_native_status':native,
        'action_trace_sha256':sha256(trace_path),'full_input_sha256':sha256(saved),
        'independent_frame_trace_sha256':ordinary['trace_sha256'],'audio':env.audio+ordinary['audio']}
    save_json(folder/'verification.json',result)
    return result


def main(teacher,out):
    identity()
    proof=read(teacher/'verification.json')
    assert proof['training_only'] and proof['actual_roots']==proof['teacher_clears']==2
    assert [r['seed'] for r in proof['rows']]==[37408,37409]
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'teacher_proof_sha256':sha256(teacher/'verification.json'),
        'source_sha256':sha256(__file__),'training_only':True,'Phi_sha256':sha256(REFERENCE),
        'binary_sha256':sha256(BINARY),'SDL_AUDIODRIVER':'dummy','scope':'replace teacher by frozen Phi on its first observed 6B frame'})
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        rows=list(pool.map(measure,[(teacher,out,row) for row in proof['rows']]))
    result={'training_only':True,'actual_audited_cases':len(rows),
        'cleared_after_6B_switch':sum(r['teacher_until_6B_then_Phi_cleared'] for r in rows),
        'gradient_updates':0,'rows':rows}
    save_json(out/'verification.json',result)
    print('teacher prefix and frozen Phi on 6B verified',[(r['seed'],r['teacher_until_6B_then_Phi_cleared']) for r in rows],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args.teacher,args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
