"""Current ECL laser rectangles exported without changing game transitions."""

from dataclasses import dataclass
import math
import struct

import numpy as np

from touhou_rl.v400.gym.protocol import _parse


@dataclass(frozen=True)
class CustomLaser:
    slot: int
    kind: int
    center: tuple[float,float]
    size: tuple[float,float]
    origin: tuple[float,float]
    angle: float


def read_custom_lasers(env):
    env.disconnect()
    row=_parse(env.client.request("SIMCUSTOM"))
    if row.get("simcustom")!="1" or int(row["frame"])!=env.frames:
        raise RuntimeError(f"custom laser observation unavailable: {row}")
    result=[]
    for encoded in row["rectangles"].split(","):
        if not encoded:continue
        fields=encoded.split(":")
        if len(fields)!=9:raise RuntimeError("invalid custom collision rectangle")
        values=[struct.unpack("<f",struct.pack("<I",int(value,16)))[0] for value in fields[2:]]
        if not np.isfinite(values).all():raise RuntimeError("nonfinite custom collision geometry")
        result.append(CustomLaser(int(fields[0]),int(fields[1]),tuple(values[:2]),tuple(values[2:4]),tuple(values[4:6]),values[6]))
    if len(result)!=int(row["count"]):raise RuntimeError("custom collision count mismatch")
    if result and int(row["observed_frame"])!=env.frames:
        raise RuntimeError("stale custom collision frame")
    return result


class CustomLaserTracker:
    """Estimate motion from past observations; never request a native future."""

    def __init__(self):
        self.frame=None
        self.rows=[]
        self.previous={}

    def observe(self,env):
        if self.frame==env.frames:return self.rows
        current=read_custom_lasers(env)
        elapsed=env.frames-self.frame if self.frame is not None else 0
        rows=[]
        for beam in current:
            velocity=np.zeros(2,np.float32);angular=0.
            previous=self.previous.get((beam.kind,beam.slot))
            if previous and 0<elapsed<=4 and np.linalg.norm(np.array(beam.origin)-previous.origin)<64:
                velocity=(np.array(beam.origin)-previous.origin)/elapsed
                difference=(beam.angle-previous.angle+math.pi)%(2*math.pi)-math.pi
                angular=float(np.clip(difference/elapsed,-.05,.05))
            rows.append((beam,velocity,angular))
        self.previous={(beam.kind,beam.slot):beam for beam in current}
        self.frame=env.frames;self.rows=rows
        return rows


def custom_path_margin(paths,times,observations):
    result=np.full(paths.shape[0],24.,np.float32)
    for beam,velocity,angular in observations:
        origins=np.array(beam.origin)+times[:,None]*velocity
        centers=np.array(beam.center)+times[:,None]*velocity
        angle=beam.angle+times*angular
        delta=paths-origins[None]
        cosine,sine=np.cos(-angle),np.sin(-angle)
        x=origins[None,:,0]+delta[...,0]*cosine-delta[...,1]*sine
        y=origins[None,:,1]+delta[...,0]*sine+delta[...,1]*cosine
        along=np.abs(x-centers[None,:,0])-beam.size[0]/2-1.825
        across=np.abs(y-centers[None,:,1])-beam.size[1]/2-1.825
        gap=np.maximum(along,across).min(-1)
        result=np.minimum(result,gap)
    return result.astype(np.float32)


def action_observations(env,state,world,physical,recipe,cooldown):
    from tools.rl.v904_logic_learning import VELOCITY
    from tools.rl.v915_normal_risk import action_observations as ordinary_observations
    values,utility=ordinary_observations(state,world,physical,recipe,cooldown)
    tracker=getattr(env,"custom_laser_tracker",None)
    if tracker is None:
        tracker=CustomLaserTracker();env.custom_laser_tracker=tracker
    custom=tracker.observe(env)
    if not custom:return values,utility
    times=np.array((1,2,4,8,12,16,24,32,48),np.float32)
    times=times[times<=recipe.horizon]
    paths=physical[0]+VELOCITY[:,None]*times[None,:,None]
    paths[...,0].clip(8,376,out=paths[...,0]);paths[...,1].clip(16,432,out=paths[...,1])
    margin=custom_path_margin(paths,times,custom)
    candidates=values[:54].reshape(18,3)
    candidates[:,0]=np.minimum(candidates[:,0],np.clip(margin-recipe.margin,-12,16)/16)
    utility=candidates@np.array((16.,-recipe.aim*448,-.12),np.float32)
    return values,utility
