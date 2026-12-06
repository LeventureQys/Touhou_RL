"""Check native prefix rollouts against complete recorded Normal trajectories."""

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
from tools.rl.v912_normal_campaign import episode
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.out/"runner_source.py")
    manifest=json.loads((args.cache/"manifest.json").read_text())
    by_seed={row["seed"]:row for row in manifest["prefixes"]}
    recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)
    seeds=[28800,28802]
    jobs=[(str(args.binary),str(args.game),str(args.out/f"campaign-{seed}"),seed,str(args.checkpoint),
           "student",recipe,180000,0,2,True,.1,3,by_seed[seed]["folder"]) for seed in seeds]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(episode,jobs))
    checks=[]
    for row in rows:
        seed=row["seed"];meta=by_seed[seed]
        source=Path(meta["source"])
        expected=json.loads((source/"episode.json").read_text())
        differences={key:(value,expected["final_state"][key]) for key,value in row["final_state"].items() if value!=expected["final_state"][key]}
        assert set(differences).issubset({"stage_generation"}),differences
        assert row["end"]==expected["end"] and row["visited_stages"]==expected["visited_stages"]
        with np.load(args.out/f"campaign-{seed}/trajectory.npz",allow_pickle=False) as current, np.load(source/"trajectory.npz",allow_pickle=False) as original:
            for key in ("features","action","mask","stage","frame"):
                assert np.array_equal(current[key],original[key][meta["source_decisions"]:]),(seed,key)
            assert np.isclose(current["reward"].sum(),row["return"])
        checks.append({"seed":seed,"end":row["end"],"native_prefix_frames":meta["frames"],
                       "late_decisions":row["decisions"],"all_late_inputs_and_actions_equal":True,
                       "observer_origin_differences":differences,"audio":row["audio"]})
    save_json(args.out/"verification.json",{"checkpoint_sha256":sha256(args.checkpoint),"checks":checks,
              "scope":"native prefix replay with naturally carried resources; source seeds are training, not independent validation"})
    print("warm rollout verified",[(row["seed"],row["end"]) for row in checks],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","cache","checkpoint","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    main(parser.parse_args())
