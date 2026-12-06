"""Replay every recorded decision using persistent native observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,load_policy,save_json
from touhou_rl.training_arena.fast_logic import FastLogicEnv
from touhou_rl.training_arena.logic import LogicEnv,sha256


def replay(job):
    binary,reference,game,source,folder,checkpoint=job
    source,folder=Path(source),Path(folder)
    row=json.loads((source/"episode.json").read_text())
    assert row["warm_prefix"] is None
    assert sha256(source/"trajectory.npz")==row["trajectory_sha256"]
    with np.load(source/"trajectory.npz",allow_pickle=False) as data:
        x,actions,masks,frames=[data[key].copy() for key in ("features","action","mask","frame")]
    torch.set_num_threads(1);model=load_policy(checkpoint);recipe=Recipe(**row["recipe"])
    maximum=np.zeros(394,np.float64);mismatches=[];actions_differ=0;hashes=[]
    started=time.perf_counter()
    with FastLogicEnv(binary,game,folder/"fast") as env:
        state=env.reset(row["seed"])
        assert env.reset_reply["hash"]==row["reset_hash"]
        state,vector,_=env.observe(2,0,recipe);cooldown=0
        channel=env.channel
        for i,(action,mask,frame) in enumerate(zip(actions,masks,frames)):
            error=np.abs(vector-x[i]);maximum=np.maximum(maximum,error)
            if error.max()>1e-5 and len(mismatches)<16:
                bad=np.flatnonzero(error>1e-5)
                mismatches.append({"row":i,"frame":env.frames,"indices":bad.tolist(),"errors":error[bad].tolist()})
            with torch.inference_mode():selected=int(model(torch.from_numpy(vector))[0].argmax())
            actions_differ+=selected!=int(action)
            state,vector,cooldown,info,status=env.fast_step(int(action),int(mask),cooldown,recipe,int(frame)-env.frames)
            assert env.channel is channel
            assert env.frames==int(frame)
            hashes.append(int(info["reply"]["hash"],16))
        final=state;audio=env.audio
    fast_seconds=time.perf_counter()-started
    native_hashes=np.asarray(hashes,dtype=np.uint64)
    np.save(folder/"fast_hashes.npy",native_hashes)
    reference_hashes=[];started=time.perf_counter()
    with LogicEnv(reference,game,folder/"reference") as env:
        env.reset(row["seed"])
        for mask,frame in zip(masks,frames):
            state,info=env.step(int(mask),int(frame)-env.frames)
            reference_hashes.append(int(info["reply"]["hash"],16))
        reference_audio=env.audio
    reference_hashes=np.asarray(reference_hashes,dtype=np.uint64)
    np.save(folder/"reference_hashes.npy",reference_hashes)
    bad_hashes=np.flatnonzero(native_hashes!=reference_hashes)
    assert not len(bad_hashes),(row["seed"],bad_hashes[:8].tolist())
    physical=lambda value:{k:v for k,v in value.items() if k!="stage_generation"}
    assert physical(final)==physical(row["final_state"])==physical(state)
    result={"source":str(source),"source_sha256":row["trajectory_sha256"],"seed":row["seed"],
            "decisions":len(x),"frames":int(frames[-1]),"max_base_error":float(maximum[:339].max()),
            "max_risk_error":float(maximum[339:].max()),"max_error_by_feature":maximum.tolist(),
            "examples":mismatches,"actions_differ":actions_differ,"hash_mismatches":len(bad_hashes),
            "final_physics_equal":True,"fast_seconds":fast_seconds,"reference_step_only_seconds":time.perf_counter()-started,
            "fast_seconds_per_decision":fast_seconds/len(x),"original_online_seconds":row["seconds"],
            "observed_speed_ratio":row["seconds"]/fast_seconds,"native_final_status":status,
            "audio":audio+reference_audio,"channel_identity_preserved":True}
    save_json(folder/"verification.json",result)
    print("fast full replay",row["seed"],len(x),"features",result["max_base_error"],result["max_risk_error"],
          "action differences",actions_differ,"hash differences",len(bad_hashes),"seconds",fast_seconds,flush=True)
    return result


def main(args):
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/"runner_source.py")
    jobs=[tuple(map(str,(args.binary,args.reference,args.game,source,args.out/f"case-{i}",args.checkpoint))) for i,source in enumerate(args.sources)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:rows=list(pool.map(replay,jobs))
    save_json(args.out/"verification.json",{"binary_sha256":sha256(args.binary),"reference_sha256":sha256(args.reference),
              "checkpoint_sha256":sha256(args.checkpoint),"cases":rows,"all_action_and_hash_equal":all(not r["actions_differ"] and not r["hash_mismatches"] for r in rows),
              "scope":"every recorded 2-frame action and tracked-state hash; speed comparison spans different process loads"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","reference","game","checkpoint","out"):parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--sources",type=Path,nargs="+",required=True)
    parser.add_argument("--workers",type=int,default=2)
    main(parser.parse_args())
