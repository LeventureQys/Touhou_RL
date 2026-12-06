"""Independently check masked low-temperature native PPO trajectories."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.distributions import Categorical

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import load_policy,save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.out/"runner_source.py")
    torch.set_num_threads(1)
    progress=json.loads((args.source/"progress.json").read_text())
    plan=json.loads((args.source/"plan.json").read_text())
    records=[];updates=[]
    initial=load_policy(args.source/"initial.ts")
    foundation=load_policy(plan["foundation"])
    resumed=plan["critic_warm_start"].get("resumed")
    if resumed:
        checkpoint=torch.load(resumed,map_location="cpu",weights_only=True)
        for key,value in checkpoint["model"].items():assert torch.equal(value,initial.state_dict()[key]),key
    else:
        assert not torch.count_nonzero(getattr(initial.adjustment,"2").weight)
        assert not torch.count_nonzero(getattr(initial.adjustment,"2").bias)
    for key,value in foundation.state_dict().items():
        assert torch.equal(value,initial.base.state_dict()[key]),key
    for position,round_record in enumerate(progress["rounds"][:args.rounds]):
        round_number=round_record["round"]
        weight=args.source/("initial.ts" if position==0 else f"policy-{round_number-1}.ts")
        model=load_policy(weight)
        for folder in sorted(args.source.glob(f"sample-{round_number}-*")):
            row=json.loads((folder/"episode.json").read_text())
            assert row["mode"]=="sample" and row["sample_from_stage"]==3
            assert row["checkpoint_sha256"]==sha256(weight)
            assert sha256(folder/"trajectory.npz")==row["trajectory_sha256"]
            prefix=Path(row["warm_prefix"]["folder"])
            meta=json.loads((prefix/"metadata.json").read_text())
            assert sha256(prefix/"metadata.json")==row["warm_prefix"]["metadata_sha256"]
            assert meta["seed"]==row["seed"]
            with np.load(folder/"trajectory.npz",allow_pickle=False) as data:
                cached={key:data[key].copy() for key in data.files}
            x=cached["features"].astype(np.float32);actions=cached["action"].astype(np.int64)
            active=(cached["stage"]>=3)&(x[:,8]>.5)
            assert np.array_equal(active,cached["stochastic"])
            assert int(active.sum())==row["stochastic_decisions"]
            assert np.isclose(cached["reward"].sum(),row["return"])
            assert cached["frame"][0]==meta["frames"]+row["decision_frames"]
            assert int(cached["native_deaths_delta"].sum())==row["deaths"]-meta["state"]["deaths"]
            max_error=0.
            with torch.inference_mode():
                for start in range(0,len(x),512):
                    stop=min(start+512,len(x));scores=model(torch.from_numpy(x[start:stop]))[0]
                    local=active[start:stop]
                    logs=np.zeros(stop-start,dtype=np.float64)
                    if local.any():
                        logs[local]=Categorical(logits=scores[local]/row["sampling_temperature"]).log_prob(torch.from_numpy(actions[start:stop][local])).numpy()
                    assert np.array_equal(scores[~local].argmax(-1).numpy(),actions[start:stop][~local])
                    max_error=max(max_error,float(np.max(np.abs(logs-cached["log_prob"][start:stop]))))
            assert max_error<1e-4,(folder,max_error)
            torch.manual_seed(row.get("sampling_rng_seed",91200+row["seed"]))
            replay=load_policy(weight);draws=0
            with torch.inference_mode():
                for i in range(len(x)):
                    if not active[i]:continue
                    scores=replay(torch.from_numpy(x[i]))[0]
                    actual=int(Categorical(logits=scores/row["sampling_temperature"]).sample())
                    assert actual==int(actions[i]),(folder,i,actual,actions[i])
                    draws+=1
                    if draws==args.draws:break
            records.append({"seed":row["seed"],"round":round_number,"checkpoint_sha256":sha256(weight),
                            "native_decisions":len(x),"stochastic_decisions":int(active.sum()),
                            "max_logprob_difference":max_error,"exact_prng_draws":draws,
                            "native_deaths_accounted":True,"prefix_metadata_sha256":sha256(prefix/"metadata.json"),
                            "native_end":row["end"],"audio":row["audio"]})
        state=load_policy(args.source/f"policy-{round_number}.ts").state_dict()
        changed=[key for key,value in state.items() if not torch.equal(value,initial.state_dict()[key])]
        assert any(key.startswith("adjustment.") for key in changed)
        assert any(key.startswith("critic.") for key in changed)
        assert not any(key.startswith("base.") for key in changed)
        updates.append({"round":round_number,"checkpoint_sha256":sha256(args.source/f"policy-{round_number}.ts"),"changed_parameters":changed})
    result={"source":str(args.source),"plan_sha256":sha256(args.source/"plan.json"),"rollouts":records,"updates":updates,
            "native_decisions_verified":sum(row["native_decisions"] for row in records),
            "exact_prng_draws":sum(row["exact_prng_draws"] for row in records),
            "initial_actor_exactly_equals_foundation":not bool(resumed),
            "initial_restored_checkpoint_equal":bool(resumed)}
    save_json(args.out/"audit.json",result)
    print("stable training audited",result["native_decisions_verified"],"decisions",result["exact_prng_draws"],"draws",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--rounds",type=int,default=1)
    parser.add_argument("--draws",type=int,default=1024)
    main(parser.parse_args())
