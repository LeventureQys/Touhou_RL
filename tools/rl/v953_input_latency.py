"""Measure actual action application timing in native branches of a real prefix."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import VELOCITY,action_mask,save_json
from tools.rl.v906_logic_rescue import AttachedBranches
from touhou_rl.training_arena.logic import LogicEnv,sha256
from touhou_rl.v400.labels.state import state_from_reply
from touhou_rl.v400.gym.protocol import _parse


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.out/"runner_source.py")
    cache=json.loads((args.cache/"manifest.json").read_text())
    meta=next(row for row in cache["prefixes"] if row["seed"]==28800)
    prefix=Path(meta["folder"])
    results=[]
    with LogicEnv(args.binary,args.game,args.out/"native") as env:
        env.reset(meta["seed"])
        initial,_=env.sequence(np.load(prefix/"prefix.npy",allow_pickle=False))
        assert initial["player_state"]==0
        engine=AttachedBranches(env);before=engine.hash();template=engine.park()
        for candidate in range(18):
            handle=engine.spawn(template)
            try:
                if args.custom_child:
                    reply=_parse(engine.child(handle,"SIMCUSTOM"))
                    assert reply["simcustom"]=="1" and int(reply["frame"])==env.frames
                states=[]
                for _ in range(2):
                    engine.child_step(handle,action_mask(candidate*4+2),1)
                    states.append(state_from_reply(engine.child(handle,"STATE")))
                start=np.array([initial["player_x"],initial["player_y"]])
                first=np.array([states[0]["player_x"],states[0]["player_y"]])
                second=np.array([states[1]["player_x"],states[1]["player_y"]])
                assert all(state["player_state"]==0 for state in states)
                assert np.allclose(first-start,VELOCITY[meta["previous"]//4],atol=1e-4,rtol=0),(candidate,first-start)
                assert np.allclose(second-first,VELOCITY[candidate],atol=1e-4,rtol=0),(candidate,second-first)
                results.append({"candidate":candidate,"previous_candidate":meta["previous"]//4,
                                "first_displacement":(first-start).tolist(),"second_displacement":(second-first).tolist(),
                                "first_uses_previous_action":True,"second_uses_new_action":True,
                                "child_observation_channel_verified":args.custom_child})
            finally:engine.child_quit(handle)
        assert engine.hash()==before and env.state()==initial
        audio=env.audio
    save_json(args.out/"verification.json",{"binary_sha256":sha256(args.binary),"prefix_metadata_sha256":sha256(prefix/"metadata.json"),
              "seed":meta["seed"],"initial":initial,"branches":results,"parent_unchanged":True,"audio":audio})
    print("native input latency verified",len(results),"candidates: one-frame action delay",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","cache","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--custom-child",action="store_true")
    main(parser.parse_args())
