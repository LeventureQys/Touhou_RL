"""Replay native label origins to attach current entity ages and types."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v965_closed_loop_labels import observation
from touhou_rl.training_arena.logic import LogicEnv,sha256
from touhou_rl.training_arena.entity_features import ENTITY_FEATURES,entity_features


def enrich(job):
    binary,game,report,folder=job
    source=Path(report["source"]);folder=Path(folder)
    original=json.loads((source/"episode.json").read_text())
    assert sha256(source/"trajectory.npz")==report["source_trajectory_sha256"]
    with np.load(source/"trajectory.npz",allow_pickle=False) as data:
        x,actions,masks,frames=[data[key].copy() for key in ("features","action","mask","frame")]
    warm=original.get("warm_prefix")
    prefix=np.load(Path(warm["folder"])/"prefix.npy",allow_pickle=False) if warm else np.empty(0,np.int64)
    starts=np.r_[len(prefix),frames[:-1]]
    timeline=np.r_[prefix,np.repeat(masks,frames-starts)].astype(np.int64)
    recipe=Recipe(**original["recipe"])
    values=[];extras=[];danger=[];hit=[];deaths=[];bombs=[];indices=[];selections=[];baseline_action=[];baseline_danger=[]
    with LogicEnv(binary,game,folder/"native") as env:
        env.reset(original["seed"]);assert env.reset_reply["hash"]==original["reset_hash"]
        for record in report["states"]:
            i=record["row"];origin=record["frame"];prime=origin-2
            assert origin==int(starts[i])
            if prime>env.frames:env.sequence(timeline[env.frames:prime])
            if prime>=env.frames:
                observation(env,env.state(),int(actions[i-2]),recipe,int(round(x[i-1,393]*32)))
            if env.frames<origin:env.sequence(timeline[env.frames:origin])
            state=env.state();vector=observation(env,state,int(actions[i-1]),recipe,int(round(x[i,393]*32)))
            assert np.allclose(vector,record["features"],atol=1e-6,rtol=0),(original["seed"],i)
            extra=entity_features(state,env.hazards())
            values.append(vector);extras.append(extra);indices.append(i);selections.append(record.get("selection","pre_hit"))
            danger.append([v["danger"] for v in record["alternatives"]])
            hit.append([v["hit"] for v in record["alternatives"]])
            deaths.append([v["deaths"] for v in record["alternatives"]])
            bombs.append([v["bombs_spent"] for v in record["alternatives"]])
            baseline_action.append(record["baseline"]["actions"][0]);baseline_danger.append(record["baseline"]["danger"])
        if env.frames<len(timeline):env.sequence(timeline[env.frames:])
        final=env.state()
        assert {k:v for k,v in final.items() if k!="stage_generation"}=={k:v for k,v in original["final_state"].items() if k!="stage_generation"}
        audio=env.audio
    np.savez_compressed(folder/"dataset.npz",features=np.array(values,np.float32),entities=np.array(extras,np.float32),
                        danger=np.array(danger,np.float32),hit=np.array(hit,np.float32),deaths=np.array(deaths,np.float32),
                        bombs=np.array(bombs,np.float32),row=np.array(indices,np.int64),baseline_action=np.array(baseline_action,np.int64),
                        baseline_danger=np.array(baseline_danger,np.float32))
    metadata={"source":str(source),"seed":original["seed"],"source_trajectory_sha256":original["trajectory_sha256"],
              "states":len(values),"entity_features":ENTITY_FEATURES,"selections":selections,
              "dataset":str(folder/"dataset.npz"),"dataset_sha256":sha256(folder/"dataset.npz"),
              "native_features_equal":True,"parent_final_physics_equal":True,"audio":audio}
    save_json(folder/"metadata.json",metadata)
    print("entity label enrichment",original["seed"],len(values),flush=True)
    return metadata


def main(args):
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/"runner_source.py")
    shutil.copy2(ROOT/"touhou_rl/training_arena/entity_features.py",args.out/"entity_features.py")
    records=[];sources=[]
    for root in args.labels:
        path=root/"results.json";result=json.loads(path.read_text())
        assert result["states"]>0
        records.extend(result["reports"]);sources.append({"path":str(path),"sha256":sha256(path)})
    jobs=[(str(args.binary),str(args.game),report,str(args.out/f"source-{i}")) for i,report in enumerate(records)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:rows=list(pool.map(enrich,jobs))
    save_json(args.out/"results.json",{"sources":sources,"binary_sha256":sha256(args.binary),"reports":rows,
              "states":sum(row["states"] for row in rows),"entity_features":ENTITY_FEATURES,
              "scope":"additional current observations only; original native outcomes unchanged; training roots, not final acceptance"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--labels",type=Path,nargs="+",required=True)
    parser.add_argument("--workers",type=int,default=4)
    main(parser.parse_args())
