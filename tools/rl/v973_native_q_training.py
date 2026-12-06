"""Learn native action consequences, select on seed-separated training labels."""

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

from tools.rl.v904_logic_learning import VELOCITY,save_json
from touhou_rl.training_arena.logic import sha256


class NativeQPolicy(nn.Module):
    input_features: int
    entity_feature_count: int
    uses_custom_lasers: bool
    motion_delay_frames: int

    def __init__(self,foundation,extra):
        super().__init__()
        self.input_features=394+extra;self.entity_feature_count=extra
        self.uses_custom_lasers=True;self.motion_delay_frames=1
        self.base=torch.jit.load(str(foundation),map_location="cpu").eval()
        for parameter in self.base.parameters():parameter.requires_grad_(False)
        self.context=nn.Sequential(nn.Linear(339+extra,128),nn.Tanh(),nn.Linear(128,96),nn.Tanh())
        self.consequences=nn.Sequential(nn.Linear(103,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh(),nn.Linear(64,3))
        scale=torch.ones(339+extra);scale[7]=.01
        self.register_buffer("normalization",scale)
        self.register_buffer("directions",torch.from_numpy(np.column_stack((VELOCITY/4,np.array([0.]*9+[1.]*9))).astype(np.float32)))
        self.register_buffer("indices",torch.arange(18));self.register_buffer("gain",torch.tensor(0.))

    @torch.jit.export
    def predictions(self,features):
        candidates=features[...,339:393].unflatten(-1,(18,3))
        values=torch.cat((features[...,:339],features[...,394:]),dim=-1)
        context=self.context((values*self.normalization).clamp(-8,8)).unsqueeze(-2)+torch.zeros_like(candidates[...,:1])
        directions=self.directions+torch.zeros_like(candidates)
        previous=(self.indices==(torch.round(features[...,12]*71).long()//4).unsqueeze(-1)).to(features.dtype)
        return self.consequences(torch.cat((context,candidates,directions,previous.unsqueeze(-1)),dim=-1))

    def forward(self,features):
        logits,value=self.base(features[...,:394])
        prediction=self.predictions(features)
        danger=prediction[...,0].sigmoid()+4*prediction[...,1].sigmoid()+.05*F.softplus(prediction[...,2])
        active=features[...,163:168].sum(-1,keepdim=True)*features[...,8:9]
        adjusted=(logits.unflatten(-1,(18,4))-self.gain*active.unsqueeze(-1)*danger.unsqueeze(-1)).flatten(-2)
        return adjusted,value


def evaluate(model,x,truth,hit,death,baseline_scores):
    with torch.no_grad():
        raw=model.predictions(x)
        probability=raw[...,:2].sigmoid()
        risk=probability[...,0]+4*probability[...,1]+.05*F.softplus(raw[...,2])
        scores=baseline_scores.unflatten(-1,(18,4)).amax(-1)
        cases=[]
        for gain in (0.,.25,.5,1.,2.,4.,8.):
            chosen=(scores-gain*risk).argmax(-1)
            consequence=truth.gather(1,chosen[:,None]).squeeze(1)
            cases.append({"gain":gain,"mean_native_danger":float(consequence.mean()),
                          "native_death_cases":int((death.gather(1,chosen[:,None])>0).sum()),
                          "native_hit_cases":int((hit.gather(1,chosen[:,None])>0).sum()),
                          "mean_native_regret":float((consequence-truth.amin(-1)).mean())})
        target=torch.stack((hit,death),dim=-1)
        brier=float(((probability-target)**2).mean())
        best=min(cases,key=lambda row:(row["mean_native_danger"],row["native_death_cases"],row["gain"]))
        return {"brier":brier,"best":best,"gains":cases,"oracle_danger":float(truth.amin(-1).mean())}


def fit(args,data,extra):
    folder=args.out/("entities" if extra else "compact");folder.mkdir()
    torch.manual_seed(97300+extra)
    model=NativeQPolicy(args.foundation,extra)
    features=torch.from_numpy(np.concatenate((data["features"],data["entities"]),axis=1) if extra else data["features"])
    danger=torch.from_numpy(data["danger"]);hit=torch.from_numpy(np.maximum(data["hit"],data["deaths"]>0).astype(np.float32))
    death=torch.from_numpy((data["deaths"]>0).astype(np.float32));bombs=torch.from_numpy(data["bombs"])
    validation=np.isin(data["seed"],args.validation_seeds);train=~validation
    assert train.any() and validation.any()
    train_index=torch.from_numpy(np.flatnonzero(train));val_index=torch.from_numpy(np.flatnonzero(validation))
    with torch.no_grad():
        scores=torch.stack([model.base(row[:394])[0] for row in features])
    baseline=scores.argmax(-1).numpy()
    assert np.array_equal(baseline,data["baseline_action"]),"training foundation differs from the label continuation"
    assert np.allclose(data["danger"][np.arange(len(baseline)),baseline//4],data["baseline_danger"],atol=1e-6),"baseline counterfactual anchor"
    parameters=list(model.context.parameters())+list(model.consequences.parameters())
    optimizer=torch.optim.AdamW(parameters,lr=.0007,weight_decay=.003)
    best=None;best_state=None;history=[]
    for number in range(1,args.updates+1):
        selected=train_index[torch.randint(len(train_index),(64,))]
        output=model.predictions(features[selected])
        classification=F.binary_cross_entropy_with_logits(output[...,:2],torch.stack((hit[selected],death[selected]),dim=-1))
        resources=F.smooth_l1_loss(F.softplus(output[...,2]),bombs[selected])
        loss=classification+.05*resources
        optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(parameters,1.);optimizer.step()
        if number%args.interval==0 or number==args.updates:
            metrics=evaluate(model,features[val_index],danger[val_index],hit[val_index],death[val_index],scores[val_index])
            record={"update":number,"loss":float(loss.detach()),"validation":metrics}
            history.append(record)
            key=(metrics["best"]["mean_native_danger"],metrics["best"]["native_death_cases"],metrics["brier"])
            if best is None or key<best:
                best=key
                with torch.no_grad():model.gain.fill_(metrics["best"]["gain"])
                best_state={name:value.detach().clone() for name,value in model.state_dict().items()}
                save_json(folder/"best-validation.json",record)
            save_json(folder/"progress.json",{"history":history,"best":best})
    model.load_state_dict(best_state);model.eval()
    scripted=torch.jit.script(model)
    with torch.no_grad():
        for x in (features[0],features[:8]):assert torch.allclose(model(x)[0],scripted(x)[0],atol=1e-5)
    checkpoint=folder/"native-q.ts";scripted.save(str(checkpoint))
    result={"checkpoint":str(checkpoint),"checkpoint_sha256":sha256(checkpoint),"entity_features":extra,
            "train_states":int(train.sum()),"validation_states":int(validation.sum()),"gain":float(model.gain),
            "validation":evaluate(model,features[val_index],danger[val_index],hit[val_index],death[val_index],scores[val_index]),
            "history":history,"scope":"native action labels on held-out training roots; not full-campaign performance"}
    save_json(folder/"training.json",result)
    print("native consequence fit",extra,"gain",result["gain"],"validation",result["validation"]["best"],flush=True)
    return result


def main(args):
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/"runner_source.py")
    torch.set_num_threads(1)
    source=json.loads((args.data/"results.json").read_text());parts=[];hashes=[];seen=set();duplicates=0
    for report in source["reports"]:
        path=Path(report["dataset"]);assert sha256(path)==report["dataset_sha256"]
        with np.load(path,allow_pickle=False) as arrays:part={key:arrays[key].copy() for key in arrays.files}
        keep=[]
        for i,row in enumerate(part["row"]):
            key=(report["source_trajectory_sha256"],int(row))
            if key in seen:duplicates+=1
            else:seen.add(key);keep.append(i)
        part={key:value[keep] for key,value in part.items()}
        part["seed"]=np.repeat(report["seed"],len(part["features"]))
        parts.append(part);hashes.append({"path":str(path),"sha256":sha256(path)})
    data={key:np.concatenate([part[key] for part in parts]) for key in parts[0]}
    assert data["features"].shape[1]==394 and data["entities"].shape[1]==120
    assert not set(data["seed"]).intersection(range(35000,35008))
    plan={"data":str(args.data),"data_sha256":sha256(args.data/"results.json"),"datasets":hashes,
          "unique_source_rows":len(data["features"]),"duplicate_pilot_rows_removed":duplicates,
          "foundation":str(args.foundation),"foundation_sha256":sha256(args.foundation),"updates":args.updates,
          "validation_seeds":args.validation_seeds,"training_seeds":sorted(set(data["seed"].tolist())-set(args.validation_seeds)),
          "target":"actual native 64-frame closed-loop hit, death and Bomb outcomes; first action held two frames",
          "selection":"seed-separated native label danger and calibration; full Normal evaluation required afterwards"}
    save_json(args.out/"plan.json",plan)
    results=[fit(args,data,extra) for extra in (0,120)]
    save_json(args.out/"results.json",{"plan":plan,"results":results})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("data","foundation","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--validation-seeds",type=int,nargs="+",default=[28802,28803])
    parser.add_argument("--updates",type=int,default=5000)
    parser.add_argument("--interval",type=int,default=250)
    main(parser.parse_args())
