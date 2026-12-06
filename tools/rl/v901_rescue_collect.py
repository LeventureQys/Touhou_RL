"""Capture causal playfield stacks around real hit and respawn windows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v900_th08_pixel_transfer as pilot
from tools.rl.v901_boss_aim import AimStudent
from tools.rl.v901_boss_cycle import ENGINE,GAME
from touhou_rl.v400.labels.state import state_from_reply


class Capture:
    def __init__(self,folder):
        self.folder=folder
        self.labels=[]
        self.images=[]
        self.hit=None
        self.initial_deaths=None

    def capture(self,client,frame,buffer):
        state=state_from_reply(client.request("STATE"))
        dying=state["player_state"]==2
        if dying and self.hit is None:
            self.hit=frame
            self.initial_deaths=state["deaths"]
        elif not dying:
            self.hit=None
        if not dying and frame%12:
            return
        digest,hframe=client.state_hash()
        if hframe!=frame:
            raise ValueError((frame,hframe))
        self.labels.append({"frame":frame,"hash":digest,"state":state["player_state"],
                            "deaths":state["deaths"],"stock":state["bombs_remaining"],
                            "age":None if not dying else frame-self.hit,
                            "armed_hit":bool(dying and state["bombs_remaining"]>0 and
                                             state["deaths"]==self.initial_deaths),
                            "xy":[state["player_x"],state["player_y"]]})
        self.images.append(buffer.stack().copy())

    def finish(self):
        np.save(self.folder/"hit_images.npy",np.stack(self.images),allow_pickle=False)
        pilot.atomic_json(self.folder/"hit_labels.json",self.labels)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    seeds=list(range(421,429))
    pilot.atomic_json(args.out/"plan.json",{"train":seeds[:6],"validation":seeds[6:],
                      "policy":"aimdry","shoot_pulse_decisions":48,"cap":19887})
    torch.set_num_threads(1)
    def work(worker):
        pilot.evaluate(args.out,ENGINE,GAME,dev=seeds[worker::4],arms=("aimdry",),constant=False,
                       weights=args.weights,inits=(1,),max_frames=19887,model_factory=AimStudent,
                       game_folder=f"game-{worker}",observer_factory=Capture,stop_on_death=False,
                       shoot_pulse_decisions=48)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(work,range(4)))
