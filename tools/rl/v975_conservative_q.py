"""Calibrate when to use a learned native consequence correction."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


class ConservativeQPolicy(nn.Module):
    input_features: int
    uses_custom_lasers: bool
    motion_delay_frames: int
    minimum_risk: float
    minimum_advantage: float

    def __init__(self,checkpoint,minimum_risk,minimum_advantage):
        super().__init__();self.native=torch.jit.load(str(checkpoint),map_location="cpu").eval()
        self.input_features=394;self.uses_custom_lasers=True;self.motion_delay_frames=1
        self.minimum_risk=float(minimum_risk);self.minimum_advantage=float(minimum_advantage)

    def forward(self,features):
        floor,_=self.native.base(features[...,:394]);corrected,value=self.native(features)
        predicted=self.native.predictions(features)
        risk=predicted[...,0].sigmoid()+4*predicted[...,1].sigmoid()+.05*F.softplus(predicted[...,2])
        baseline=(floor.argmax(-1)//4).unsqueeze(-1);candidate=(corrected.argmax(-1)//4).unsqueeze(-1)
        old=risk.gather(-1,baseline).squeeze(-1);new=risk.gather(-1,candidate).squeeze(-1)
        use=(old>=self.minimum_risk)&(old-new>=self.minimum_advantage)
        return torch.where(use.unsqueeze(-1),corrected,floor),value


def main(args):
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/"runner_source.py")
    torch.set_num_threads(1)
    training=json.loads((args.training/"training.json").read_text())
    checkpoint=Path(training["checkpoint"]);assert sha256(checkpoint)==training["checkpoint_sha256"]
    model=torch.jit.load(str(checkpoint),map_location="cpu").eval()
    source=json.loads((args.data/"results.json").read_text());parts=[]
    for report in source["reports"]:
        if report["seed"] not in args.validation_seeds:continue
        assert sha256(report["dataset"])==report["dataset_sha256"]
        with np.load(report["dataset"],allow_pickle=False) as data:
            parts.append({key:data[key].copy() for key in ("features","danger","hit","deaths")})
    x=torch.from_numpy(np.concatenate([part["features"] for part in parts]))
    danger=torch.from_numpy(np.concatenate([part["danger"] for part in parts]))
    deaths=torch.from_numpy(np.concatenate([part["deaths"] for part in parts]))
    with torch.no_grad():
        floor=model.base(x)[0];corrected=model(x)[0];raw=model.predictions(x)
        risk=raw[...,0].sigmoid()+4*raw[...,1].sigmoid()+.05*F.softplus(raw[...,2])
        original=floor.argmax(-1)//4;candidate=corrected.argmax(-1)//4
        before=risk.gather(1,original[:,None]).squeeze(1);after=risk.gather(1,candidate[:,None]).squeeze(1)
    trials=[]
    for threshold in (0.,.5,1.,1.5,2.,2.5,3.,3.5,4.):
        for advantage in (0.,.1,.25,.5,.75,1.,1.5,2.):
            use=(before>=threshold)&(before-after>=advantage)
            chosen=torch.where(use,candidate,original)
            cost=danger.gather(1,chosen[:,None])
            trials.append({"minimum_risk":threshold,"minimum_advantage":advantage,
                           "mean_native_danger":float(cost.mean()),"native_death_cases":int((deaths.gather(1,chosen[:,None])>0).sum()),
                           "changes_from_baseline":int((chosen!=original).sum())})
    selected=min(trials,key=lambda row:(row["mean_native_danger"],row["native_death_cases"],row["changes_from_baseline"],-row["minimum_advantage"],-row["minimum_risk"]))
    policy=ConservativeQPolicy(checkpoint,selected["minimum_risk"],selected["minimum_advantage"])
    scripted=torch.jit.script(policy.eval())
    with torch.no_grad():
        for sample in (x[0],x[:8]):assert torch.allclose(policy(sample)[0],scripted(sample)[0],atol=1e-5)
    path=args.out/"conservative-q.ts";scripted.save(str(path))
    save_json(args.out/"selection.json",{"checkpoint":str(path),"checkpoint_sha256":sha256(path),"parent_sha256":sha256(checkpoint),
              "validation_seeds":args.validation_seeds,"states":len(x),"selected":selected,"trials":trials,
              "scope":"native label calibration only; full Normal evaluation still required; no native forks during inference"})
    print("conservative consequence policy",selected,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("data","training","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--validation-seeds",type=int,nargs="+",default=[28802,28803])
    main(parser.parse_args())
