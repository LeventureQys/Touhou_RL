"""Run a frozen, hash-verified full Normal policy configuration."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import Recipe, save_json
from tools.rl.v912_normal_campaign import episode, summary
from touhou_rl.training_arena.logic import sha256


def main(args):
    config = json.loads(args.config.read_text())
    checkpoint, binary = Path(config["checkpoint"]), Path(config["binary"])
    if sha256(checkpoint) != config["checkpoint_sha256"] or sha256(binary) != config["binary_sha256"]:
        raise ValueError("frozen policy or simulator identity mismatch")
    for filename,expected in config.get("observation_source_sha256",{}).items():
        if sha256(ROOT/filename)!=expected:
            raise ValueError(f"frozen observation source identity mismatch: {filename}")
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.out/"runner_source.py")
    shutil.copy2(args.config,args.out/"policy_config.json")
    recipe=Recipe(**config["recipe"])
    plan={"config":str(args.config),"config_sha256":sha256(args.config),
          "checkpoint":str(checkpoint),"checkpoint_sha256":sha256(checkpoint),
          "binary":str(binary),"binary_sha256":sha256(binary),"teacher_recipe":recipe.__dict__,
          "seeds":args.seeds,"decision_frames":config["decision_frames"],"cap":config["cap"],
          "observation_source_sha256":config.get("observation_source_sha256",{}),
          "difficulty":"Normal","team":0,"resources":"natural, no continues, no stage resets"}
    save_json(args.out/"plan.json",plan)
    jobs=[(str(binary),str(args.game),str(args.out/f"campaign-{seed}"),seed,str(checkpoint),
           "student",recipe,config["cap"],0,config["decision_frames"],True) for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(episode,jobs))
    save_json(args.out/"results.json",{"plan":plan,"episodes":rows,"summary":summary(rows)})
    print("frozen Normal policy",summary(rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("configs/normal/campaign_temporal.json"))
    parser.add_argument("--game",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seeds",type=int,nargs="+",required=True)
    parser.add_argument("--workers",type=int,default=4)
    main(parser.parse_args())
