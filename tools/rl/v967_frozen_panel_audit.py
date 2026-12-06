"""Audit complete greedy campaigns without reclassifying development as final."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import action_mask,load_policy,save_json
from tools.rl.v912_normal_campaign import cleared,summary
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/"runner_source.py")
    config=json.loads(args.config.read_text());checkpoint=Path(config["checkpoint"])
    assert sha256(checkpoint)==config["checkpoint_sha256"]
    torch.set_num_threads(1);model=load_policy(checkpoint)
    records=[];episodes=[]
    for seed in args.seeds:
        folder=args.source/f"{args.label}-{seed}"
        row=json.loads((folder/"episode.json").read_text())
        assert row["checkpoint_sha256"]==sha256(checkpoint)
        assert row["mode"]=="student" and row["action_source"]=="neural policy"
        assert row["start_stage"]==0 and row["warm_prefix"] is None and row["stochastic_decisions"]==0
        assert row["reset_state"]["lives_remaining"]==2 and row["reset_state"]["bombs_remaining"]==3
        assert row["normal_cleared"]==cleared(row["final_native_status"],row["visited_stages"])
        assert row["final_native_status"]["retries"]==row["final_native_status"]["practice"]==0
        assert all(all(sound[key]==0 for key in ("musicMode","playSounds","musicVolume","sfxVolume")) for sound in row["audio"])
        assert sha256(folder/"trajectory.npz")==row["trajectory_sha256"]
        with np.load(folder/"trajectory.npz",allow_pickle=False) as data:
            x,action,masks,stages,frames=[data[key].copy() for key in ("features","action","mask","stage","frame")]
        assert len(action)==row["decisions"] and int(frames[-1])==row["frames"]
        assert np.array_equal(masks,np.array([action_mask(int(a)) for a in action]))
        with torch.inference_mode():
            actual=torch.cat([model(torch.from_numpy(chunk).float())[0].argmax(-1) for chunk in np.array_split(x,max(1,len(x)//512))]).numpy()
            differences=np.flatnonzero(actual!=action)
            for i in differences:actual[i]=int(model(torch.from_numpy(x[i]).float())[0].argmax())
        assert np.array_equal(actual,action),(seed,"neural action audit")
        early={}
        if args.early_reference:
            baseline=args.early_reference/f"initial-dev-{seed}"
            with np.load(baseline/"trajectory.npz",allow_pickle=False) as data:
                old_x,old_action,old_stage,old_frame=[data[key].copy() for key in ("features","action","stage","frame")]
            stop=int(np.flatnonzero(stages>=3)[0]);old_stop=int(np.flatnonzero(old_stage>=3)[0])
            assert stop==old_stop
            assert np.array_equal(action[:stop],old_action[:stop])
            assert np.array_equal(x[:stop],old_x[:stop]) and np.array_equal(frames[:stop],old_frame[:stop])
            early={"first_three_stages_exactly_equal":True,"decisions":stop}
        records.append({"seed":seed,"normal_cleared":row["normal_cleared"],"native_end":row["end"],
                        "decisions":len(action),"neural_actions_equal":True,"single_row_rechecks":len(differences),
                        "trajectory_sha256":row["trajectory_sha256"],"early_policy":early})
        episodes.append(row)
    result={"source":str(args.source),"checkpoint_sha256":sha256(checkpoint),"config_sha256":sha256(args.config),
            "episodes":records,"summary":summary(episodes),"neural_actions_verified":sum(row["decisions"] for row in records),
            "scope":args.scope}
    save_json(args.out/"verification.json",result)
    print("full frozen panel audited",result["summary"],result["neural_actions_verified"],"actions",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","config","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--label",default="initial-dev")
    parser.add_argument("--seeds",type=int,nargs="+",default=list(range(35000,35008)))
    parser.add_argument("--early-reference",type=Path)
    parser.add_argument("--scope",default="complete online development panel; no continues; not the independent 64-seed stable acceptance")
    main(parser.parse_args())
