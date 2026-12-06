"""Audit native on-policy rewards, probabilities, PRNG samples and preserved actor."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import load_policy, save_json
from touhou_rl.training_arena.logic import sha256


def audit(args):
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.out/"runner_source.py")
    torch.set_num_threads(1)
    progress=json.loads((args.source/"progress.json").read_text())
    plan=json.loads((args.source/"plan.json").read_text())
    records=[]
    for round_number in range(1,len(progress["rounds"])+1):
        weight=args.source/("initial.ts" if round_number==1 else f"ppo-{round_number-1}.ts")
        model=load_policy(weight)
        for folder in sorted(args.source.glob(f"sample-{round_number}-*")):
            row=json.loads((folder/"episode.json").read_text())
            assert row["mode"]=="sample" and row["reward_version"].endswith("v2")
            assert row["checkpoint_sha256"]==sha256(weight)
            assert sha256(folder/"trajectory.npz")==row["trajectory_sha256"]
            with np.load(folder/"trajectory.npz",allow_pickle=False) as data:
                features = data["features"].copy()
                actions = data["action"].copy()
                recorded_logs = data["log_prob"].copy()
                rewards = data["reward"].copy()
                assert np.isclose(rewards.sum(),row["return"])
                with torch.inference_mode():
                    logits=torch.cat([model(torch.from_numpy(part).float())[0] for part in np.array_split(
                        features,max(1,len(features)//512))])
                    logs=Categorical(logits=logits).log_prob(torch.from_numpy(actions).long()).numpy()
                error=float(np.max(np.abs(logs-recorded_logs)))
                assert error<1e-4,(row["seed"],error)
                torch.manual_seed(91200+row["seed"])
                actual_model=load_policy(weight)
                count=min(1024,len(actions))
                with torch.inference_mode():
                    for i in range(count):
                        scores=actual_model(torch.from_numpy(features[i]).float())[0]
                        expected=int(Categorical(logits=scores).sample())
                        assert expected==int(actions[i]),(row["seed"],i)
            records.append({"seed":row["seed"],"checkpoint_sha256":sha256(weight),"decisions":row["decisions"],
                            "max_logprob_difference":error,"prng_actions_reproduced":count,
                            "reward_sum_equal":True,"native_end":row["end"]})
    initial=load_policy(args.source/"initial.ts")
    foundation=load_policy(plan["foundation"])
    assert not torch.count_nonzero(initial.adapter.weight) and not torch.count_nonzero(initial.adapter.bias)
    for key,value in foundation.state_dict().items():
        assert torch.equal(value,initial.base.state_dict()[key]),key
    updates=[]
    initial_state=initial.state_dict()
    for number in range(1,len(progress["rounds"])+1):
        weight=args.source/f"ppo-{number}.ts"
        state=load_policy(weight).state_dict()
        changed=[key for key in state if not torch.equal(state[key],initial_state[key])]
        assert any(key.startswith("adapter.") for key in changed)
        assert any(key.startswith("critic.") for key in changed)
        assert not any(key.startswith("base.") for key in changed)
        updates.append({"round":number,"checkpoint_sha256":sha256(weight),"changed_parameters":changed,
                        "native_update_statistics":progress["rounds"][number-1]["update"]})
    result={"source":str(args.source),"plan_sha256":sha256(args.source/"plan.json"),"rollouts":records,
            "on_policy_decisions_verified":sum(row["decisions"] for row in records),
            "prng_actions_reproduced":sum(row["prng_actions_reproduced"] for row in records),"updates":updates,
            "initial_actor_exactly_equivalent_to_foundation":True,
            "equivalence_reason":"adapter is exactly zero and every frozen base tensor equals the foundation; critic does not influence actions",
            "foundation_sha256":sha256(plan["foundation"]),"initial_wrapper_sha256":sha256(args.source/"initial.ts")}
    save_json(args.out/"audit.json",result)
    print("Normal PPO verified",result["on_policy_decisions_verified"],"decisions",result["prng_actions_reproduced"],"PRNG samples",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    audit(parser.parse_args())
