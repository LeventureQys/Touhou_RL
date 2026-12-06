"""Collect64 additional natural training roots with real reactive teachers and full proofs."""
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v1103_fork_teacher import BINARY
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1268_full_normal_teacher_expansion_20261130')
STOP=threading.Event();LOCK=threading.Lock();CHILDREN={}

def run(command,log_path):
    env=dict(os.environ);env['SDL_AUDIODRIVER']='dummy'
    with log_path.open('w')as log:
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        with LOCK:CHILDREN[proc.pid]=proc
        try:
            sent=False
            while True:
                try:return proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    if STOP.is_set()and not sent:
                        os.killpg(proc.pid,signal.SIGINT);sent=True
        finally:
            with LOCK:CHILDREN.pop(proc.pid,None)

def one(seed):
    folder=OUT/f'seed-{seed}';folder.mkdir();attempts=[]
    for attempt,horizon in enumerate((48,96)):
        if STOP.is_set():return{'seed':seed,'interrupted':True,'attempts':attempts}
        source=folder/f'attempt-{attempt}'
        command=[sys.executable,'-u','tools/rl/v1194_reactive_full_teacher.py','--seed',str(seed),'--out',str(source),'--horizon',str(horizon)]
        began=time.time();code=run(command,folder/f'attempt-{attempt}.log')
        record={'attempt':attempt,'horizon_frames':2*horizon,'source':str(source),'collector_exit_code':code,'wall_seconds':time.time()-began}
        path=source/'episode.json'
        if code==0 and path.exists():
            row=json.loads(path.read_text());record.update(normal_cleared=row['normal_cleared'],frames=row['frames'],deaths=row['deaths'],
                source_record_sha256=sha256(path),trajectory_sha256=row['trajectory_sha256'])
            assert all(all(cfg[k]==0 for k in('musicMode','playSounds','musicVolume','sfxVolume'))for cfg in row['audio'])
            assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
            assert row['checkpoint_sha256']==sha256(REFERENCE) and row['reset_state']['stage']==0
            if row['normal_cleared']and not STOP.is_set():
                proof=folder/f'proof-{attempt}'
                check=run([sys.executable,'-u','tools/rl/v1119_mpc_full_hashes.py','--source',str(source),'--out',str(proof)],folder/f'proof-{attempt}.log')
                record['proof_exit_code']=check
                if check==0:
                    result=json.loads((proof/'verification.json').read_text());assert result['all_per_frame_hashes_equal']and result['per_frame_mismatches']==0
                    record.update(proof=str(proof),verification_sha256=sha256(proof/'verification.json'))
        attempts.append(record)
        save_json(folder/'attempts.json',{'seed':seed,'attempts':attempts})
        if record.get('normal_cleared')or code!=0:break
    chosen=next((r for r in attempts if r.get('proof_exit_code')==0),None)
    return{'seed':seed,'attempts':attempts,'verified_normal_clear':chosen is not None,
        'selected_source':None if chosen is None else chosen['source'],'selected_proof':None if chosen is None else chosen['proof']}

def main():
    OUT.mkdir(exist_ok=False)
    seeds=list(range(36628,36692));protocol=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())
    old=json.loads(Path('.tmp_v1141_collision_labels_20261130/manifest.json').read_text());old_seeds={r['seed']for r in old['baseline_sources']}
    assert len(seeds)==64 and not set(seeds)&old_seeds and not set(seeds)&set(protocol['development_roots'])and max(seeds)<38000
    save_json(OUT/'plan.json',{'training_roots':seeds,'workers':4,'reference_sha256':sha256(REFERENCE),'teacher_binary_sha256':sha256(BINARY),
        'collector_source_sha256':sha256(ROOT/'tools/rl/v1194_reactive_full_teacher.py'),
        'initial_future_frames':96,'one_native_failure_retry_future_frames':192,
        'audio':'all parent/fork/proof instances require private60bytecfg four fields0, SDL_AUDIODRIVER=dummy, checks before/after; native Ready/loader isolation unchanged',
        'scope':'additional known training roots only, natural first stage and resources, actual teacher fullNormal outcomes then three-build full-input proofs; not state-only student or final95% evaluation'})
    records=[];remaining=iter(seeds);pool=ThreadPoolExecutor(max_workers=4);pending={}
    try:
        for _ in range(4):
            seed=next(remaining);pending[pool.submit(one,seed)]=seed
        while pending:
            done,_=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
            for future in done:
                seed=pending.pop(future)
                try:record=future.result()
                except Exception as error:record={'seed':seed,'execution_error':repr(error),'verified_normal_clear':False}
                records.append(record)
                save_json(OUT/'progress.json',{'records':records,'completed':len(records),'total':64,
                    'verified_teacher_clears':sum(r.get('verified_normal_clear',False)for r in records)})
                print('expanded full Normal teacher',seed,record.get('verified_normal_clear'),len(records),'/64',flush=True)
                if not STOP.is_set():
                    seed=next(remaining,None)
                    if seed is not None:pending[pool.submit(one,seed)]=seed
        save_json(OUT/'manifest.json',{'records':records,'training_roots':seeds,'completed':len(records),
            'verified_teacher_clears':sum(r.get('verified_normal_clear',False)for r in records),
            'scope':'real additional training-teacher outcomes, failures/alternate horizon attempts retained; not one frozen NN capability or new final roots'})
    except KeyboardInterrupt:
        STOP.set()
        with LOCK:
            for proc in CHILDREN.values():
                if proc.poll()is None:os.killpg(proc.pid,signal.SIGINT)
        raise
    finally:
        STOP.set();pool.shutdown(wait=True,cancel_futures=True)

if __name__=='__main__':main()
