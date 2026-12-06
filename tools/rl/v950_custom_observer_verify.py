"""Verify ECL observation coverage and unchanged complete native replay hashes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import LogicEnv,sha256
from touhou_rl.training_arena.custom_lasers import read_custom_lasers,custom_path_margin


def verify(job):
    binary,reference,game,meta,folder,native_hits=job
    folder=Path(folder);source=Path(meta["source"])
    original=json.loads((source/"episode.json").read_text())
    assert sha256(source/"trajectory.npz")==meta["source_trajectory_sha256"]
    with np.load(source/"trajectory.npz",allow_pickle=False) as data:
        masks,frames,x,stages=[data[key].copy() for key in ("mask","frame","features","stage")]
    starts=np.r_[0,frames[:-1]];timeline=np.repeat(masks,frames-starts).astype(np.int64)
    hits=np.flatnonzero((x[1:,10]>.5)&(x[:-1,8]>.5)&(stages[:-1]==4))
    selected=hits[:6]
    records=[];traces=[]
    with LogicEnv(binary,game,folder/"observer") as env:
        state=env.reset(meta["seed"]);assert env.reset_reply["hash"]==meta["reset_hash"]
        assert not read_custom_lasers(env)
        for i in selected:
            origin=int(starts[i])
            if origin>env.frames:
                state,info=env.sequence(timeline[env.frames:origin]);traces.append(info["hashes"])
            before=env.state();hash_before=env.client.request("HASH")
            beams=read_custom_lasers(env)
            assert beams==read_custom_lasers(env)
            assert env.state()==before and env.client.request("HASH")==hash_before
            position=np.array([before["player_x"],before["player_y"]],np.float32)
            paths=np.broadcast_to(position,(1,1,2)).copy()
            margin=float(custom_path_margin(paths,np.array([0.],np.float32),[(b,np.zeros(2),0.) for b in beams])[0])
            records.append({"frame":origin,"old_predicted_margin":float(x[i,339+(int(np.argmax(x[i,339:393:3])))*3]*16+4),
                            "actual_custom_lasers":[asdict(b) for b in beams],"stationary_custom_margin":margin,
                            "read_only_equal":True})
            records[-1]["during"]=[]
            for offset in range(int(frames[i]-starts[i])):
                state,info=env.sequence(timeline[env.frames:env.frames+1]);traces.append(info["hashes"])
                records[-1]["during"].append({"state":dict(state),"custom":[asdict(b) for b in read_custom_lasers(env)],
                                             "native_hit":env.client.request("SIMHIT") if native_hits else None})
        if env.frames<len(timeline):
            state,info=env.sequence(timeline[env.frames:]);traces.append(info["hashes"])
        actual=np.concatenate(traces)
        np.save(folder/"observer_hashes.npy",actual)
        final=env.state()
        assert {k:v for k,v in final.items() if k!="stage_generation"}=={k:v for k,v in original["final_state"].items() if k!="stage_generation"}
        audio=list(env.audio)
    with LogicEnv(reference,game,folder/"reference") as env:
        env.reset(meta["seed"])
        _,info=env.sequence(timeline)
        expected=info["hashes"]
        np.save(folder/"reference_hashes.npy",expected)
        assert np.array_equal(actual,expected),(meta["seed"],np.flatnonzero(actual!=expected)[:8].tolist())
        audio.extend(env.audio)
    result={"seed":meta["seed"],"frames":len(actual),"tracked_hash_mismatches":0,"source_trajectory_sha256":meta["source_trajectory_sha256"],
            "observations":records,"audio":audio}
    save_json(folder/"verification.json",result)
    print("custom observer verified",meta["seed"],len(actual),"frames",sum(bool(row["actual_custom_lasers"]) for row in records),"covered samples",flush=True)
    return result


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.out/"runner_source.py")
    manifest=json.loads((args.cache/"manifest.json").read_text())
    jobs=[(str(args.binary),str(args.reference),str(args.game),meta,str(args.out/f"seed-{meta['seed']}"),args.native_hits)
          for meta in manifest["prefixes"] if meta["seed"] in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:rows=list(pool.map(verify,jobs))
    save_json(args.out/"verification.json",{"observer_binary_sha256":sha256(args.binary),"reference_sha256":sha256(args.reference),
              "frames_verified":sum(row["frames"] for row in rows),"mismatches":0,"episodes":rows,
              "scope":"complete recorded native campaigns, no physics changes; read-only script-owned collision geometry"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","reference","game","cache","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=[28800,28802,29407,29707])
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--native-hits",action="store_true")
    main(parser.parse_args())
