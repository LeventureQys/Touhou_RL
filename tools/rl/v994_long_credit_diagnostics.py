"""Measure exploration and terminal-credit reach on actual training rollouts."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import load_policy,save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/"runner_source.py")
    torch.set_num_threads(1);model=load_policy(args.checkpoint);rows=[];samples=[]
    for source in args.sources:
        row=json.loads((source/"episode.json").read_text())
        assert row["mode"]=="sample" and row["checkpoint_sha256"]==sha256(args.checkpoint)
        assert sha256(source/"trajectory.npz")==row["trajectory_sha256"]
        with np.load(source/"trajectory.npz",allow_pickle=False) as data:
            x,stage,action,active=[data[key].copy() for key in ("features","stage","action","stochastic")]
        indices=np.flatnonzero(active)[::8];samples.append(x[indices])
        credit={}
        for lam in [.998,.9995,.9999,1.]:
            weights=(.99995*lam)**np.arange(len(x)-1,-1,-1)
            credit[str(lam)]={str(s):{"mean":float(weights[(stage==s)&active.astype(bool)].mean()),
                                       "start":float(weights[np.flatnonzero(stage==s)[0]])}
                              for s in sorted(set(stage)) if ((stage==s)&active.astype(bool)).any()}
        with torch.inference_mode():
            logits=torch.cat([model(torch.from_numpy(chunk).float())[0] for chunk in np.array_split(x[indices],max(1,len(indices)//512))])
        rows.append({"seed":row["seed"],"source_sha256":row["trajectory_sha256"],"cleared":row["normal_cleared"],
                     "sampled_decisions":int(active.sum()),"sampled_subset_greedy_fraction":float((logits.argmax(-1).numpy()==action[indices]).mean()),
                     "terminal_delta_coefficient":credit})
    x=torch.from_numpy(np.concatenate(samples)).float();temperatures={}
    with torch.inference_mode():
        logits=torch.cat([model(chunk)[0] for chunk in x.split(512)])
        for temp in [.1,.2,.25,.5,1.]:
            logp=(logits/temp).log_softmax(-1);p=logp.exp();entropy=-(p*logp).sum(-1)
            temperatures[str(temp)]={"mean_entropy":float(entropy.mean()),"mean_greedy_probability":float(p.max(-1).values.mean()),
                                     "mean_effective_actions":float(entropy.exp().mean())}
    result={"checkpoint_sha256":sha256(args.checkpoint),"training_episodes":rows,"sampled_states":len(x),"temperatures":temperatures,
            "credit_half_life_decisions":{str(lam):float(np.log(.5)/np.log(.99995*lam)) for lam in [.998,.9995,.9999,1.]},
            "scope":"observed-state exploration and exact GAE terminal-delta coefficient; no claim that a different lambda or temperature improves clears"}
    save_json(args.out/"diagnostics.json",result)
    print("actual exploration",temperatures,"credit half life",result["credit_half_life_decisions"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint","out"):parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--sources",type=Path,nargs="+",required=True)
    main(parser.parse_args())
