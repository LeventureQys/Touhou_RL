"""Independently audit state-policy decisions and replay them on the frozen engine."""

import argparse
from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import StatePolicy, action_mask, features, save_json
from touhou_rl.training_arena.logic import LogicEnv, sha256


def audit(args):
    args.out.mkdir(parents=True,exist_ok=False)
    report=json.loads((args.source/"results.json").read_text())
    plan=report["plan"]
    source_root=Path(plan["source"])
    pending=[source_root]
    pending.extend(Path(entry["path"]).parent for entry in plan["checkpoints"].values() if entry)
    inspected=set()
    train_roots=set()
    while pending:
        root=pending.pop()
        if root in inspected:
            continue
        inspected.add(root)
        source=json.loads((root/"results.json").read_text())["plan"]
        for key in ("train_seeds","development_seeds","holdout_seeds","reinforcement_seeds",
                    "new_training_roots","development","holdout"):
            train_roots.update(source.get(key,[]))
        for key in ("source","resume_from"):
            if source.get(key):
                pending.append(Path(source[key]))
    assert not train_roots.intersection(plan["seeds"])
    records=report["episodes"]
    selected=Path(plan["checkpoints"]["selected"]["path"])
    assert sha256(selected)==plan["checkpoints"]["selected"]["sha256"]
    model=StatePolicy().eval()
    model.load_state_dict(torch.load(selected,weights_only=True,map_location="cpu"))
    neural_decisions=0
    for arm,rows in records.items():
        assert len(rows)==len(plan["seeds"])
        for row in rows:
            folder=args.source/f"{arm}-{row['seed']}"
            assert sha256(folder/"trajectory.npz")==row["trajectory_sha256"]
            assert row["termination_rule"]=="native game-over flag or native exit"
            assert all(sound["muted"] for sound in row["audio"])
            with np.load(folder/"trajectory.npz",allow_pickle=False) as data:
                assert len(data["action"])==row["decisions"]
                assert int(data["frame"][-1])==row["frames"]
                assert np.all((data["action"]>=0)&(data["action"]<72))
                assert np.array_equal(data["mask"],[action_mask(a) for a in data["action"]])
                if arm=="selected":
                    # Use the same single-state inference entry point as the controller.
                    with torch.inference_mode():
                        actual=[int(model(torch.from_numpy(x).float())[0].argmax())
                                for x in data["features"]]
                    assert np.array_equal(actual,data["action"]),row["seed"]
                    neural_decisions+=len(actual)
    replays=[]
    for seed in (plan["seeds"][0],plan["seeds"][7],plan["seeds"][-1]):
        expected=next(row for row in records["selected"] if row["seed"]==seed)
        with np.load(args.source/f"selected-{seed}/trajectory.npz",allow_pickle=False) as data:
            masks=data["mask"].copy()
            frames=data["frame"].copy()
            observations=data["features"].copy()
            actions=data["action"].copy()
        with LogicEnv(args.reference,args.game,args.out/f"replay-{seed}") as env:
            state=env.reset(seed)
            assert env.reset_reply["hash"]==expected["reset_hash"]
            previous=2
            checked=0
            for i,(mask,frame) in enumerate(zip(masks,frames,strict=True)):
                if i%32==0:
                    vector,_=features(state,env.hazards(),previous)
                    assert np.allclose(vector,observations[i],atol=1e-6,rtol=0),(seed,i)
                    checked+=1
                count=int(frame)-(int(frames[i-1]) if i else 0)
                if count:
                    reply=env.client.step(int(mask),count)
                    assert int(reply["advanced"])==count
                state=env.state()
                previous=int(actions[i])
            assert state==expected["final_state"],seed
        replays.append({"seed":seed,"frames":expected["frames"],"decisions":len(actions),
                        "full_observation_checks":checked,"final_state_equal":True})
        print("replay",replays[-1],flush=True)
    result={"source":str(args.source),"source_result_sha256":sha256(args.source/"results.json"),
            "selected_checkpoint":str(selected),"selected_sha256":sha256(selected),
            "selected_neural_decisions_verified":neural_decisions,"root_split_disjoint":True,
            "episodes_checked":sum(len(rows) for rows in records.values()),"independent_replays":replays,
            "source_experiments_checked":[str(path) for path in sorted(inspected)],
            "reference_sha256":sha256(args.reference)}
    save_json(args.out/"verification.json",result)
    print("verified",neural_decisions,"network decisions",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","reference","game","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    audit(args)
