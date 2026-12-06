"""Native rollout planning teacher with a learned neural prior for Normal."""

from itertools import groupby
from pathlib import Path

import numpy as np

from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v906_logic_rescue import AttachedBranches
from tools.rl.v912_normal_campaign import native_status
from touhou_rl.spec import BTN_BOMB
from touhou_rl.v400.labels.state import state_from_reply


class NativePlanner:
    def __init__(self, env):
        self.env = env
        self.engine = AttachedBranches(env)
        self.rows = []
        self.counts = {}
        self.last_query = -1000
        self.held = None
        self.held_until = 0

    def rollout(self, template, candidate, bomb):
        handle = self.engine.spawn(template)
        origin = self.env.frames
        advanced = 0
        try:
            masks = []
            for offset in range(32):
                shoot = int(((origin+offset)//4+1)%24 != 0)
                masks.append(action_mask(candidate*4+shoot*2+int(bomb and offset < 2)))
            for mask, group in groupby(masks):
                count = sum(1 for _ in group)
                reply = self.engine.child_step(handle, int(mask), count)
                advanced += int(reply["advanced"])
                if reply.get("exit") == "1":
                    break
            return {"candidate": candidate, "bomb": bomb, "advanced": advanced,
                    "state": state_from_reply(self.engine.child(handle, "STATE"))}
        finally:
            self.engine.child_quit(handle)

    def act(self, state, features, proposed):
        stage, frame = int(state["stage"]), int(state["frame"])
        if state["player_state"] != 0 or stage < 3:
            self.held = None
            return proposed
        if self.held is not None and frame < self.held_until:
            return self.held*4+(proposed%4)
        observations = features[339:393].reshape(18, 3)
        risk = float(observations[proposed//4, 0])
        if (frame-self.last_query < 12 or risk >= .5 or self.counts.get(stage, 0) >= 700):
            return proposed
        status = native_status(self.env)
        if status["setup"] != 0 or status["transition"] != 0:
            return proposed
        initial = self.env.state()
        before_hash = self.engine.hash()
        template = self.engine.park()
        outcomes = [self.rollout(template, candidate, False) for candidate in range(18)]

        def danger(row):
            final = row["state"]
            return max(0, final["deaths"]-initial["deaths"]) + .5*(final["player_state"] == 2)

        utility = observations @ np.array((16., -17.92, -.12))
        best = min(outcomes, key=lambda row: (danger(row), -utility[row["candidate"]]))
        if danger(best) > 0 and initial["bombs_remaining"] > 0:
            outcomes.append(self.rollout(template, best["candidate"], True))
            best = min(outcomes, key=lambda row: (danger(row), row["bomb"], -utility[row["candidate"]]))
        assert self.engine.hash() == before_hash and self.env.state() == initial
        self.last_query = frame
        self.counts[stage] = self.counts.get(stage, 0)+1
        self.held, self.held_until = best["candidate"], frame+4
        self.rows.append({"frame": frame, "stage": stage, "prior": int(proposed),
                          "selected_candidate": best["candidate"], "selected_bomb": best["bomb"],
                          "outcomes": [{"candidate": row["candidate"], "bomb": row["bomb"],
                                        "danger": danger(row), "state": row["state"]} for row in outcomes]})
        if len(self.rows) % 16 == 0:
            save_json(self.env.run_dir / "planning.json", {"horizon": 32, "counts": self.counts, "queries": self.rows})
        return best["candidate"]*4+((proposed%4)//2)*2+int(best["bomb"])

    def close(self):
        save_json(self.env.run_dir / "planning.json", {"horizon": 32, "counts": self.counts,
                  "queries": self.rows, "parent_unchanged_for_all_queries": True})
