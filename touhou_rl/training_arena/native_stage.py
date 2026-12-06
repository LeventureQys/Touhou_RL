"""Full first-stage pixel environment backed by the installed game engine."""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import uuid

import numpy as np

from tools.rl import v400_make_cfg
from tools.rl.v900_th08_pixel_transfer import audit, prepare_game, sha
from touhou_rl.v400.rl.env import EngineBackend, RlEnv, StepReply, action_to_cand_bomb
from touhou_rl.v400.student import obs_spec_v2, obs_spec_v3
from touhou_rl.v400.teacher.shoot import commit_frames, release_due

ENGINE_SHA = "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6"


class LoggedBackend(EngineBackend):
    """Keep the actual input and engine reply for every advanced logic frame."""

    def __init__(self, engine, data_dir, trace):
        super().__init__(engine, data_dir, shm_name=f"stage1_{os.getpid()}_{uuid.uuid4().hex[:10]}")
        self.trace = trace
        self.masks = deque()
        self.reset_reply = None
        self.elapsed = 0

    def reset(self, **kwargs):
        reply = self.client.reset(**kwargs)
        if reply.get("ready") != "1":
            raise RuntimeError(f"RESET failed: {reply}")
        self.reset_reply = reply
        self.elapsed = 0
        self.masks.clear()
        self.trace.write(json.dumps({"reset": reply, "args": kwargs}) + "\n")

    def step(self, mask, frames):
        if frames != 1:
            raise ValueError("native observations require consecutive one-frame renders")
        mask = self.masks.popleft() if self.masks else mask
        reply = self.client.step(mask, 1)
        advanced = int(reply.get("advanced", 0))
        self.elapsed += advanced
        self.trace.write(json.dumps({"elapsed": self.elapsed, "mask": int(mask), "reply": reply}) + "\n")
        return StepReply(advanced=advanced, exit=reply.get("exit") == "1",
                         game_over=reply.get("game_over") == "1")


class NativeStageEnv(RlEnv):
    """Gym-style two-frame decisions, consecutive obs-v3 pixels, natural stage end.

    Training reward may read the engine referee. Policy observations contain
    only the rendered playfield, HUD and preceding movement decisions.
    Each reset starts a fresh engine process, as required by EngineBackend.
    """

    def __init__(self, engine, game, run_dir, *, max_frames=24000):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.data = self.run_dir / "game"
        if sha(Path(engine)) != ENGINE_SHA:
            raise ValueError("engine identity differs from the existing stage evaluator")
        prepare_game(self.data, Path(game))
        (self.data / "th08.cfg").write_bytes(v400_make_cfg.build())
        self.audio = [audit(self.data)]
        self.trace = (self.run_dir / "frames.jsonl").open("x", encoding="utf-8")
        backend = LoggedBackend(engine, self.data.resolve(), self.trace)
        super().__init__(backend, max_frames=max_frames, stop_on_death=False)
        self._buffer = obs_spec_v3.ObservationBufferV3()
        self.history = obs_spec_v2.ActionHistoryBuffer()
        self.finished = True
        self.native_return = 0.
        self.native_terms = {}

    def _observe(self):
        play, hud = obs_spec_v3.encode_planes_v3(self.backend.pixels())
        self._buffer.push(play, hud)
        self.status.renders += 1
        return self.observation()

    def observation(self):
        return {**self._buffer.arrays(), "act_hist": self.history.rows()}

    def reset(self, seed=20000):
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed <= 65535:
            raise ValueError("seed must be an integer from 0 to 65535")
        (self.data / "th08.cfg").write_bytes(v400_make_cfg.build())
        self.audio.append(audit(self.data))
        self.history = obs_spec_v2.ActionHistoryBuffer()
        self.native_return = 0.
        self.native_terms = {}
        try:
            obs, info = super().reset(int(seed))
            self.audio.append(audit(self.data))
        except BaseException:
            self.close()
            raise
        self.finished = False
        return obs, info

    def step(self, action):
        if self.finished:
            raise RuntimeError("reset is required before stepping a completed episode")
        cand, bomb = action_to_cand_bomb(action)
        masks = commit_frames(cand, bomb=bomb, decision_frames=min(2, self.max_frames-self.status.frames),
                              release_shoot=release_due(self.status.decisions, 48))
        self.backend.masks.extend(mask for mask, count in masks for _ in range(count))
        before = self.status.deaths
        obs, _, terminated, truncated, info = super().step(action)
        self.history.push(cand)
        obs["act_hist"] = self.history.rows()
        self.finished = terminated or truncated
        terms = {"survive": info["step_reward_terms"]["survive"] * .00002,
                 "death": -2.0 * (self.status.deaths - before),
                 "clear": 20.0 * int(info["cleared"]),
                 "game_over": -4.0 * int(info["end"] == "game_over")}
        reward = float(sum(terms.values()))
        self.native_return += reward
        for name, amount in terms.items():
            self.native_terms[name] = self.native_terms.get(name, 0.) + amount
        return obs, reward, terminated, truncated, {**self.info(), "native_reward": terms}

    def info(self, **kwargs):
        result = super().info(**kwargs)
        result["episode_return"] = self.native_return
        result["reward_terms"] = dict(self.native_terms)
        return result

    def close(self):
        try:
            super().close()
        finally:
            if not self.trace.closed:
                self.trace.close()
                self.audio.append(audit(self.data))


def small_visual(obs):
    """Four 8x8 block-averaged frames, extracted exclusively from policy pixels."""
    return obs["play"].reshape(4, 8, 14, 8, 12).mean(axis=(2, 4)).reshape(-1).copy()
