"""Cache and verify actual early-stage inputs for a frozen campaign policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v912_normal_campaign import campaign_features,native_status
from tools.rl.v915_normal_risk import action_observations
from touhou_rl.training_arena.logic import LogicEnv,sha256


def build_one(job):
    binary,game,source,out=job
    source,out=Path(source),Path(out)
    record=json.loads((source/"episode.json").read_text())
    assert sha256(source/"trajectory.npz")==record["trajectory_sha256"]
    with np.load(source/"trajectory.npz",allow_pickle=False) as data:
        x,actions,masks,frames,stages=[data[key].copy() for key in ("features","action","mask","frame","stage")]
    intro=int(np.flatnonzero((stages>=3)&(x[:,11]>.5)&(x[:,169]<.02))[0])
    index=int(np.flatnonzero((np.arange(len(x))>intro)&(stages==stages[intro])&(x[:,8]>.5))[0])
    counts=frames[:index]-np.r_[0,frames[:index-1]]
    prefix=np.repeat(masks[:index],counts).astype(np.uint16)
    previous=int(actions[index-1])
    attempts=np.flatnonzero((actions[:index]%2==1)&(x[:index,3]>0))
    cooldown=max(0,32-(len(prefix)-int(frames[attempts[-1]]))) if len(attempts) else 0
    assert cooldown==round(float(x[index,393])*32)
    recipe=Recipe(**record["recipe"])
    with LogicEnv(binary,game,out) as env:
        reset=env.reset(record["seed"])
        assert env.reset_reply["hash"]==record["reset_hash"] and reset==record["reset_state"]
        state,info=env.sequence(prefix)
        world=env.hazards()
        vector,physical=campaign_features(state,world,previous)
        extra,_=action_observations(state,world,physical,recipe,cooldown)
        assert np.allclose(np.r_[vector,extra],x[index],atol=1e-6,rtol=0),(record["seed"],index)
        status=native_status(env)
        assert status["stage"] in (3,4) and status["setup"]==0 and status["retries"]==0
    np.save(out/"prefix.npy",prefix)
    np.save(out/"expected_observation.npy",x[index])
    events=[item for item in record["events"] if item["frame"]<=len(prefix)]
    metadata={"seed":record["seed"],"source":str(source),"source_record_sha256":sha256(source/"episode.json"),
              "source_trajectory_sha256":record["trajectory_sha256"],"frames":len(prefix),"source_decisions":index,"folder":str(out),
              "previous":previous,"cooldown":cooldown,"state":state,"native_status":status,
              "reset_hash":record["reset_hash"],"reset_state":record["reset_state"],"events":events,
              "prefix_sha256":sha256(out/"prefix.npy"),"observation_sha256":sha256(out/"expected_observation.npy"),
              "recipe":recipe.__dict__,"audio":env.audio,
              "scope":"actual original inputs replayed by native logic; no resource or state writes; former evaluation seed is now training"}
    save_json(out/"metadata.json",metadata)
    print("native prefix verified",record["seed"],len(prefix),"frames",flush=True)
    return metadata


def main(args):
    args.out.mkdir(parents=True,exist_ok=args.resume)
    snapshot=args.out/("recovery_source.py" if args.resume else "runner_source.py")
    if snapshot.exists():
        raise ValueError("use a new recovery snapshot name")
    shutil.copy2(__file__,snapshot)
    sources=[]
    for root in args.sources:
        sources.extend(sorted(path.parent for path in root.glob("campaign-*/episode.json")))
    jobs=[]
    rows=[]
    for path in sources:
        source=json.loads((path/"episode.json").read_text())
        seed=source["seed"]
        existing=next(iter(args.out.glob(f"seed-{seed}*/metadata.json")),None)
        if existing:
            row=json.loads(existing.read_text())
            assert row["source_trajectory_sha256"]==source["trajectory_sha256"]
            assert sha256(existing.parent/"prefix.npy")==row["prefix_sha256"]
            row["folder"]=str(existing.parent)
            rows.append(row)
            continue
        destination=args.out/f"seed-{seed}"
        if destination.exists():
            destination=args.out/f"seed-{seed}-attempt-1"
        jobs.append((str(args.binary),str(args.game),str(path),str(destination)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows.extend(pool.map(build_one,jobs))
    rows.sort(key=lambda row:row["seed"])
    save_json(args.out/"manifest.json",{"binary_sha256":sha256(args.binary),"prefixes":rows,
              "training_roots":[row["seed"] for row in rows],"scope":"training prefix cache; not independent final evaluation"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--sources",type=Path,nargs="+",required=True)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--resume",action="store_true")
    main(parser.parse_args())
