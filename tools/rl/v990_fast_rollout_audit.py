"""Independently recompute native batched rollout actions and event rewards."""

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
from tools.rl.v912_normal_campaign import cleared
from touhou_rl.training_arena.logic import sha256


def audit(source,checkpoint,draws):
    row=json.loads((source/"episode.json").read_text());assert sha256(source/"trajectory.npz")==row["trajectory_sha256"]
    assert row["checkpoint_sha256"]==sha256(checkpoint)
    assert row["warm_prefix"] is None and row["start_stage"]==0
    assert row["reset_state"]["stage"]==0 and row["final_native_status"]["retries"]==row["final_native_status"]["practice"]==0
    assert row["normal_cleared"]==cleared(row["final_native_status"],row["visited_stages"])
    assert all(all(cfg[key]==0 for key in ("musicMode","playSounds","musicVolume","sfxVolume")) for cfg in row["audio"])
    with np.load(source/"trajectory.npz",allow_pickle=False) as data:part={key:data[key].copy() for key in data.files}
    x=part["features"];n=len(x);state=row["final_state"];mask=part["stochastic"].astype(bool)
    assert row["sample_from_stage"] in (3,7)
    expected_mask=(part["stage"]>=row["sample_from_stage"])&(x[:,8]>.5) if row["mode"]=="sample" else np.zeros(n,bool)
    assert np.array_equal(mask,expected_mask)
    assert np.array_equal(part["mask"],np.array([action_mask(a) for a in part["action"]]))
    died=np.maximum(0,np.r_[x[1:,5]*4,state["deaths"]]-x[:,5]*4)
    spent=np.maximum(0,x[:,3]*8-np.r_[x[1:,3]*8,state["bombs_remaining"]])
    changed=np.r_[part["stage"][1:],state["stage"]]!=part["stage"]
    assert np.allclose(part["native_deaths_delta"],died,atol=1e-6,rtol=0)
    assert np.allclose(part["native_bombs_spent"],spent,atol=1e-6,rtol=0)
    assert np.array_equal(part["native_stage_change"],changed)
    advanced=np.diff(np.r_[0,part["frame"]])
    reward=.00001*advanced-3*died-.03*spent+10*changed
    reward[-1]+=100 if row["normal_cleared"] else 0 if row["end"]=="frame_cap" else -8
    assert np.allclose(part["reward"],reward,atol=2e-5,rtol=0)
    assert np.isclose(part["reward"].sum(),row["return"],atol=1e-5)
    model=load_policy(checkpoint);torch.set_num_threads(1)
    generator=torch.Generator().manual_seed(row["sampling_rng_seed"])
    max_log_error=0.;draw_count=0;greedy_count=0
    for start in range(0,n,512):
        end=min(n,start+512);samples=torch.from_numpy(x[start:end]).float()
        with torch.inference_mode():
            logits,_=model(samples);top=logits.topk(2,dim=-1).values
            for index in torch.nonzero(top[:,0]-top[:,1]<1e-4).flatten().tolist():logits[index]=model(samples[index])[0]
            actions=torch.from_numpy(part["action"][start:end]).long();active=torch.from_numpy(mask[start:end])
            assert torch.equal(logits.argmax(-1)[~active],actions[~active])
            greedy_count+=int((~active).sum())
            if active.any():
                scaled=logits/row["sampling_temperature"];probabilities=scaled.softmax(-1)
                logprob=scaled.log_softmax(-1).gather(-1,actions[:,None]).squeeze(-1)
                error=(logprob[active]-torch.from_numpy(part["log_prob"][start:end])[active]).abs()
                max_log_error=max(max_log_error,float(error.max()))
                for index in torch.nonzero(active).flatten().tolist():
                    if draw_count>=draws:break
                    selected=int(torch.multinomial(probabilities[index],1,generator=generator))
                    assert selected==int(actions[index]),(row["seed"],start+index,"sampling generator mismatch")
                    draw_count+=1
    assert max_log_error<1e-4,max_log_error
    result={"source":str(source),"record_sha256":sha256(source/"episode.json"),"seed":row["seed"],"decisions":n,
            "deterministic_actions_checked":greedy_count,"stochastic_probabilities_checked":int(mask.sum()),
            "sampling_draws_exact":draw_count,"max_log_probability_error":max_log_error,"deaths":float(died.sum()),
            "bombs_spent":float(spent.sum()),"reward_recomputed":True,"native_flags_valid":True,"normal_cleared":row["normal_cleared"]}
    print("fast rollout audited",row["seed"],n,"draws",draw_count,"log error",max_log_error,flush=True)
    return result


def main(args):
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/"runner_source.py")
    rows=[audit(source,args.checkpoint,args.draws) for source in args.sources]
    save_json(args.out/"verification.json",{"checkpoint_sha256":sha256(args.checkpoint),"episodes":rows,
              "decisions":sum(r["decisions"] for r in rows),"rng_draws":sum(r["sampling_draws_exact"] for r in rows),
              "scope":"behavior and rewards from recorded native observations; no independent physics or stability claim"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint","out"):parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--sources",type=Path,nargs="+",required=True)
    parser.add_argument("--draws",type=int,default=1024)
    main(parser.parse_args())
