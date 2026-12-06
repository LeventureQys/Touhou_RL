"""Collect synchronized hitboxes and pixels from the deployed flight policy."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v900_th08_pixel_transfer as pilot
from tools.rl.v901_boss_cycle import ENGINE,GAME
from tools.rl.v901_flight_student import FlightStudent
from tools.rl.v901_hazard_dataset import paint
from touhou_rl.v400.labels.state import state_from_reply
from touhou_rl.v400.teacher.engine import ENEMY_FLAG_BOSS


class Capture:
    def __init__(self,folder):
        self.folder=folder
        self.data={k:[] for k in ("screen","danger","player","boss","frame","stage","hash")}

    def capture(self,client,frame,buffer):
        if frame%8:
            return
        state=state_from_reply(client.request("STATE"))
        world=client.hazards()
        digest,hframe=client.state_hash()
        if (hframe!=frame or world.frame!=frame or world.enemy_count!=len(world.enemies) or
                world.bullet_count!=len(world.bullets)):
            raise ValueError((frame,hframe))
        living=[e for e in world.enemies if e.flags1 & ENEMY_FLAG_BOSS and 0<e.life<2**31]
        self.data["screen"].append(buffer.stack().copy())
        self.data["danger"].append(np.packbits(paint(world),axis=-1))
        self.data["player"].append((state["player_x"],state["player_y"]))
        self.data["boss"].append(living[0].position[:2] if living else (-1000,-1000))
        self.data["frame"].append(frame)
        self.data["stage"].append(state["stage"])
        self.data["hash"].append(digest)

    def finish(self):
        path=self.folder/"onpolicy.npz"
        np.savez_compressed(path,**{k:np.stack(v) for k,v in self.data.items()})
        pilot.atomic_json(self.folder/"onpolicy.json",{"rows":len(self.data["frame"]),"sha256":pilot.sha(path)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--workers",type=int,default=2,choices=range(1,5))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    # Separate starting roots across stages and reserve a full root in each.
    cells=[(stage,441+8*stage+i) for i in range(6) for stage in (0,1)]
    pilot.atomic_json(args.out/"plan.json",{"cells":cells,"validation":[446,454],
                      "interval":8,"shoot_pulse_decisions":48,"stage_targets":2,
                      "policy_sha":pilot.sha(args.weights/"flight45_1.pt")})
    torch.set_num_threads(1)
    def work(worker):
        for stage,seed in cells[worker::args.workers]:
            pilot.evaluate(args.out,ENGINE,GAME,dev=[seed],arms=("flight45",),inits=(1,),constant=False,
                           weights=args.weights,model_factory=FlightStudent,game_folder=f"game-{worker}",
                           observer_factory=Capture,stop_on_death=False,shoot_pulse_decisions=48,
                           max_frames=38000,stages_to_clear=2,start_stage=stage)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work,range(args.workers)))
