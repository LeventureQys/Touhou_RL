"""Check real binary-policy CPU rollouts against CUDA before any PPO update."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def owner():
    found=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:
            with (path/'cmdline').open('rb')as f:command=f.read(65536).split(b'\0')
            if b'tools/rl/v1301_binary_campaign_ppo.py'not in command:continue
            assert (path/'cwd').resolve()==ROOT.resolve()
            raw=(path/'stat').read_text();fields=raw[raw.rfind(')')+2:].split()
            if fields[0]!='Z':found.append((int(path.name),int(fields[19])))
        except (FileNotFoundError,ProcessLookupError):pass
    assert len(found)==1,found
    return found[0]


def same(pid,start):
    try:
        raw=Path(f'/proc/{pid}/stat').read_text();fields=raw[raw.rfind(')')+2:].split()
        return int(fields[19])==start and fields[0]!='Z'
    except (FileNotFoundError,ProcessLookupError):return False


def main(args):
    args.out.mkdir(exist_ok=False);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    checkpoint=args.source/'initial.ts';identity=sha256(checkpoint)
    pid,start=owner();deadline=time.monotonic()+21600
    save_json(args.out/'plan.json',{'owned_controller_pid':pid,'start_ticks':start,'checkpoint_sha256':identity,
        'panels':[list(range(36700,36708)),list(range(36708,36716))],
        'scope':'pause exact sampler controller briefly after each completed8, validate real CUDA log probabilities/support before PPO, then resume; do not stop other jobs or change game state'})
    gpu=None
    for panel,first in enumerate((36700,36708)):
        seeds=list(range(first,first+8))
        while not all((args.source/'sample'/f'campaign-{s}'/'episode.json').exists()for s in seeds):
            assert same(pid,start),'Sampler ended; inspect actual terminal status before retry'
            if time.monotonic()>deadline:raise TimeoutError('native sample panel incomplete')
            time.sleep(1)
        assert same(pid,start)
        assert not (args.source/'on-policy-audit/verification.json').exists(),'PPO may already have started; do not claim a pre-update barrier'
        os.kill(pid,signal.SIGSTOP)
        passed=False
        try:
            assert sha256(checkpoint)==identity
            if gpu is None:gpu=torch.jit.load(str(checkpoint),map_location='cuda').eval()
            rows=sampled=disagreements=0;maximum=0.;sources=[]
            with torch.no_grad():
                for seed in seeds:
                    folder=args.source/'sample'/f'campaign-{seed}'
                    record=json.loads((folder/'episode.json').read_text())
                    assert record['checkpoint_sha256']==identity and record['seed']==seed and record['mode']=='sample'
                    assert record['warm_prefix']is None and record['end']!='frame_cap'
                    assert sha256(folder/'trajectory.npz')==record['trajectory_sha256']
                    with np.load(folder/'trajectory.npz',allow_pickle=False)as d:
                        x=d['features'].copy();actions=d['action'].copy();mask=d['stochastic'].copy().astype(bool);old=d['log_prob'].copy()
                    for begin in range(0,len(x),512):
                        end=begin+512;values=torch.from_numpy(x[begin:end]).cuda()
                        logits=gpu(values)[0]
                        actual=torch.from_numpy(actions[begin:end]).long().cuda()
                        active=torch.from_numpy(mask[begin:end]).cuda()
                        logp=logits.log_softmax(-1).gather(-1,actual[:,None]).squeeze(-1)
                        if bool(active.any()):
                            error=(logp[active]-torch.from_numpy(old[begin:end]).cuda()[active]).abs()
                            maximum=max(maximum,float(error.max()));sampled+=int(active.sum())
                            disagreements+=int((error>1e-4).sum())
                        rows+=len(values)
                    sources.append({'seed':seed,'episode_sha256':sha256(folder/'episode.json'),'trajectory_sha256':record['trajectory_sha256']})
            assert disagreements==0 and maximum<1e-4,(disagreements,maximum)
            assert same(pid,start)
            save_json(args.out/f'panel-{panel}.json',{'sources':sources,'owned_controller_pid':pid,'start_ticks':start,
                'actual_decisions':rows,'actual_sampled_log_probabilities_checked':sampled,'maximum_cuda_recorded_log_probability_error':maximum,
                'probability_mismatches':disagreements,'checkpoint_sha256':identity,
                'scope':'CUDA probability equality on all actual stochastic choices in completed natural CPU rollouts; before PPO; native observations/inputs unchanged'})
            passed=True
            print('binary real on-policy CUDA probabilities verified',panel,rows,sampled,maximum,flush=True)
        finally:
            if same(pid,start):
                if not passed:os.kill(pid,signal.SIGINT)
                os.kill(pid,signal.SIGCONT)
    save_json(args.out/'verification.json',{'checkpoint_sha256':identity,'panels':2,'all_actual_cuda_probabilities_checked_before_update':True,
        'controller_resumed':True,'goal_complete':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('.tmp_v1301_binary_campaign_ppo_20261201'))
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
