"""Compare every tracked frame hash on complete successful Normal inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import native_status
from touhou_rl.training_arena.logic import LogicEnv,sha256


def replay(binary,game,folder,seed,actions):
    with LogicEnv(binary,game,folder) as env:
        env.reset(seed)
        state,info=env.sequence(actions)
        status=native_status(env)
    np.save(folder/"hashes.npy",info["hashes"])
    return {"state":state,"status":status,"audio":env.audio,"frames":info["frames"],
            "hashes":info["hashes"],"trace_sha256":sha256(folder/"hashes.npy")}


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.out/"runner_source.py")
    results=[]
    for number,source in enumerate(args.sources):
        record=json.loads((source/"episode.json").read_text())
        assert record["normal_cleared"]
        assert sha256(source/"trajectory.npz")==record["trajectory_sha256"]
        with np.load(source/"trajectory.npz",allow_pickle=False) as data:
            frames=data["frame"].copy()
            masks=data["mask"].copy()
        actions=np.repeat(masks,frames-np.r_[0,frames[:-1]]).astype(np.uint16)
        case=args.out/f"case-{number}"
        case.mkdir()
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(replay,binary,args.game,case/label,record["seed"],actions)
                  for label,binary in (("headless",args.binary),("draw",args.reference))]
            actual,reference=[job.result() for job in jobs]
        mismatch=np.flatnonzero(actual["hashes"]!=reference["hashes"])
        assert actual["frames"]==reference["frames"]==record["frames"]
        assert not len(mismatch),(record["seed"],mismatch[:8].tolist())
        assert actual["state"]==reference["state"]
        assert actual["status"]==reference["status"]
        assert actual["status"]["cleared"]==1 and actual["status"]["supervisor"]==9
        # stage_generation is relative to the first instrumented observation
        # in each stage, so its origin can differ between 1f and 2f capture.
        differences={key:{"online":record["final_state"][key],"per_frame":value}
                     for key,value in actual["state"].items() if value!=record["final_state"][key]}
        assert set(differences).issubset({"stage_generation"}),differences
        result={"source":str(source),"source_trajectory_sha256":record["trajectory_sha256"],
                "seed":record["seed"],"frames":record["frames"],"per_frame_hash_mismatches":0,
                "headless_trace_sha256":actual["trace_sha256"],"draw_trace_sha256":reference["trace_sha256"],
                "native_final_status":actual["status"],"state_equal_between_builds":True,
                "capture_origin_differences_from_online":differences,"audio":actual["audio"]+reference["audio"]}
        results.append(result)
        print("complete Normal hashes",record["seed"],record["frames"],"all match",flush=True)
    save_json(args.out/"verification.json",{"binary_sha256":sha256(args.binary),
              "draw_reference_sha256":sha256(args.reference),"cases":results,
              "total_frames":sum(row["frames"] for row in results),"all_frame_hashes_equal":True,
              "scope":"same cooperative loader; per-frame 25-field hashes; original online state matched except any explicitly reported observer-relative RNG generation origin"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","reference","game","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--sources",type=Path,nargs="+",required=True)
    main(parser.parse_args())
