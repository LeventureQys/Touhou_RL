"""Use local color pixels to estimate bullet velocity and correct a dangerous move."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v900_th08_pixel_transfer as pilot
from tools.rl.v901_flight_student import FlightStudent
from tools.rl.v901_native_fit import LocalVision
from tools.rl.v901_native_probe import crop_field
from tools.rl.v901_stage_eval import NATIVE_SPEC,NATIVE_DIGEST


class NativeStudent(FlightStudent):
    needs_boxed_rgb=True

    def __init__(self):
        super().__init__()
        self.local=LocalVision()
        self.register_buffer("local_threshold",torch.tensor(.55))

    @torch.inference_mode()
    def act_native(self,play,previous,current):
        broad,entities,_=self.forecast(play*255)
        prior,bomb=self.choose(play,broad,entities)
        idx=entities[0,0].argmax().item()
        origin=((idx%48)*8-60,(idx//48)*8-60)
        crop=np.concatenate((crop_field(previous,origin),crop_field(current,origin)),axis=0)
        logits,flow,loc=self.local(torch.from_numpy(crop[None]))
        prob=logits[0].sigmoid()
        iy,ix=torch.where(prob>.40)
        if not len(ix):
            return prior,bomb
        weights=prob[iy,ix]
        if len(ix)>512:
            keep=weights.topk(512).indices
            ix,iy,weights=ix[keep],iy[keep],weights[keep]
        cell=loc[0].argmax().item()
        center=play.new_tensor([(cell%64)*2+.5,(cell//64)*2+.5])
        # A distant second sprite is an ambiguous local player detection.
        if (center-63.5).norm()>24:
            center=play.new_tensor([63.5,63.5])
        times=play.new_tensor([2.,4.,8.,12.,16.,20.,24.])
        paths=center[None,None,:]+self.velocities[:,None,:]*times[None,:,None]
        paths[:,:,0].clamp_(8-origin[0],376-origin[0])
        paths[:,:,1].clamp_(16-origin[1],432-origin[1])
        points=torch.stack((ix*2+.5,iy*2+.5),1)
        speed=flow[0,:,iy,ix].T.clamp(-10,10)
        future=points[:,None,:]+speed[:,None,:]*times[None,:,None]
        d2=(paths[:,None]-future[None]).square().sum(-1)
        risk=((-.5*d2/(3.5**2)).exp()*weights[None,:,None]*
              play.new_tensor([1.,1.,.98,.92,.86,.78,.70])).amax((1,2))
        if risk[prior]>=self.local_threshold:
            best=(risk+.035*(self.velocities-self.velocities[prior]).norm(dim=1)).argmin().item()
            if risk[best]+.13<risk[prior]:
                self.heading=best
                return best,bomb
        return prior,bomb


def package(base,probe,out):
    out.mkdir(parents=True,exist_ok=False)
    meta=json.loads((probe/"probe.json").read_text())["models"]
    reference=base/"flight45_1.pt"
    expected=next(v["sha256"] for v in json.loads((base/"training.json").read_text())["models"] if v["arm"]=="flight45")
    if pilot.sha(reference)!=expected or pilot.sha(probe/"rgb.pt")!=meta["rgb"]["sha256"]:
        raise ValueError("native policy parent")
    pilot.atomic_json(out/"plan.json",{"base_sha":expected,"local_sha":meta["rgb"]["sha256"],
                      "obs_spec_version":NATIVE_SPEC,"obs_spec_digest":NATIVE_DIGEST,
                      "evidence":"compare actual Normal Stage 2 starts at fixed weights"})
    net=NativeStudent()
    missing,extra=net.load_state_dict(torch.load(reference,weights_only=True,map_location="cpu"),strict=False)
    if extra or any(k!="local_threshold" and not k.startswith("local.") for k in missing):
        raise ValueError((missing,extra))
    net.local.load_state_dict(torch.load(probe/"rgb.pt",weights_only=True,map_location="cpu"))
    models=[]
    for name,t in (("native40",.40),("native60",.60)):
        net.local_threshold.fill_(t)
        path=out/f"{name}_1.pt"
        torch.save(net.state_dict(),path)
        models.append({"arm":name,"init":1,"sha256":pilot.sha(path)})
    pilot.atomic_json(out/"training.json",{"architecture":"native_student","models":models,
                     "obs_spec_version":NATIVE_SPEC,"obs_spec_digest":NATIVE_DIGEST})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","probe","out"):
        p.add_argument(f"--{k}",required=True,type=Path)
    a=p.parse_args()
    package(a.base,a.probe,a.out)
