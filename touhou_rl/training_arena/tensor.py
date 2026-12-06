"""Batched arena with independent tensor physics on CPU or CUDA."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .approach import ApproachTask
from .reference import DIAMOND
from .scenarios import (
    AIM, BULLETS, HEIGHT, HIGH, HISTORY, HUD_HEIGHT, LOW, PLAYER_RADIUS, PLAY_HEIGHT,
    PLAY_WIDTH, RADIUS, SCALE, SLOTS_PER_WAVE, STACK, TTL, VELOCITIES, VX,
    VY, WAVE_BLOCKS, WIDTH, X, Y, Event, Task, make_episode,
)


@dataclass(frozen=True)
class TensorObservation:
    play: torch.Tensor
    hud: torch.Tensor
    act_hist: torch.Tensor


@dataclass(frozen=True)
class TensorTransition:
    observation: TensorObservation | None
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    events: torch.Tensor


class TensorArena:
    def __init__(self, *, device: str | torch.device = "cpu", pixels: bool = True):
        self.device = torch.device(device)
        self.pixels = pixels
        self.episodes = ()
        self._velocity = self._tensor(VELOCITIES)
        self._low, self._high = self._tensor(LOW), self._tensor(HIGH)
        self._diamond = self._tensor(DIAMOND)
        self._slots = torch.arange(SLOTS_PER_WAVE, device=self.device)
        self._columns = torch.arange(PLAY_WIDTH, device=self.device)
        self._canvas = torch.full((PLAY_HEIGHT, PLAY_WIDTH), 18, dtype=torch.uint8, device=self.device)
        self._canvas[LOW[Y] // (2 * SCALE)] = 35
        self._canvas[HIGH[Y] // (2 * SCALE)] = 35

    def _tensor(self, data):
        return torch.as_tensor(data, device=self.device, dtype=torch.int32)

    def reset(self, seeds, tasks: Task | ApproachTask | list[Task | ApproachTask]) -> TensorObservation | None:
        seeds = tuple(seeds)
        tasks = (tasks,) * len(seeds) if isinstance(tasks, (Task, ApproachTask)) else tuple(tasks)
        if not seeds or len(seeds) != len(tasks):
            raise ValueError("supply one or more seeds, with one task per seed or a shared task")
        self.episodes = tuple(make_episode(seed, task) for seed, task in zip(seeds, tasks))
        n = len(seeds)
        frame_count = max(e.duration for e in self.episodes) + 1
        wave_count = max(len(e.waves) for e in self.episodes)
        goal = np.zeros((n, frame_count, 2), dtype=np.int32)
        window = np.zeros((n, frame_count), dtype=bool)
        waves = np.zeros((n, wave_count, SLOTS_PER_WAVE, 7), dtype=np.int32)
        for i, episode in enumerate(self.episodes):
            goal[i, :episode.duration + 1] = episode.goal
            window[i, :episode.duration + 1] = episode.open_window
            waves[i, :len(episode.waves)] = episode.waves
        self._goal, self._waves = self._tensor(goal), self._tensor(waves)
        self._window = torch.as_tensor(window, device=self.device)
        self._duration = self._tensor([e.duration for e in self.episodes])
        self._limit = self._tensor([e.limit for e in self.episodes])
        self._quota = self._tensor([e.quota for e in self.episodes])
        self._period = self._tensor([e.period for e in self.episodes])
        self._first_wave = self._tensor([e.first_wave for e in self.episodes])
        self._aim_width = self._tensor([(15 - e.task.difficulty) * SCALE for e in self.episodes])
        self._edge = self._tensor([e.task.name == "edge" for e in self.episodes]) != 0
        self._output = self._tensor([e.task.name == "window" for e in self.episodes]) != 0
        self._approach = self._tensor([e.task.name == "approach" for e in self.episodes]) != 0
        self._has_approach = any(isinstance(task, ApproachTask) for task in tasks)
        if self._has_approach:
            self._seams = self._tensor([getattr(e, "seams", (-1, -1)) for e in self.episodes])
        self._lane = torch.arange(n, device=self.device)
        self.position = self._tensor([e.start for e in self.episodes])
        self.shield = self._tensor([e.shield for e in self.episodes])
        self.projectiles = torch.zeros((n, BULLETS, 6), dtype=torch.int32, device=self.device)
        self.act_hist = torch.full((n, HISTORY), -1, dtype=torch.int32, device=self.device)
        for key in ("frame", "progress", "cooldown", "last_action", "events", "outcome"):
            setattr(self, key, torch.zeros(n, dtype=torch.int32, device=self.device))
        if self.pixels:
            frame = self.render()
            self.play = frame[:, None].expand(-1, STACK, -1, -1).contiguous()
        return self.observe()

    @property
    def done(self) -> torch.Tensor:
        return self.outcome != 0

    def get_events(self) -> torch.Tensor:
        return self.events.clone()

    def _advance(self, velocity: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        self.frame += active
        self.position = torch.maximum(
            torch.minimum(self.position + velocity * active[:, None], self._high), self._low
        )
        self.cooldown = (self.cooldown - active.to(torch.int32)).clamp_min(0)
        since_first = (self.frame - self._first_wave).clamp_min(0)
        wave = since_first // self._period
        spawn = active & (self.frame >= self._first_wave) & (since_first % self._period == 0)
        definitions = self._waves[self._lane, wave]
        incoming = definitions[..., :AIM].clone()
        aim = definitions[..., AIM] != 0
        offset = self.position[:, None] - incoming[..., :2]
        span = offset.abs().amax(dim=-1).clamp_min(1)
        aimed = offset * incoming[..., VY:VY + 1] // span[..., None]
        incoming[..., VX] += torch.where(aim, aimed[..., X], 0)
        incoming[..., VY] = torch.where(aim, aimed[..., Y], incoming[..., VY])
        slots = (wave[:, None] % WAVE_BLOCKS) * SLOTS_PER_WAVE + self._slots
        self.projectiles[self._lane[:, None], slots] = torch.where(
            spawn[:, None, None], incoming, self.projectiles[self._lane[:, None], slots]
        )

        bullets = self.projectiles
        moving = active[:, None] & (bullets[..., TTL] > 0)
        bullets[..., :2] += bullets[..., VX:VY + 1] * moving[..., None]
        delta = bullets[..., :2] - self.position[:, None]
        contact = moving & ((delta * delta).sum(dim=-1, dtype=torch.int32)
                            <= (bullets[..., RADIUS] + PLAYER_RADIUS).square())
        out = ((bullets[..., X] < -8 * SCALE) | (bullets[..., X] > (WIDTH + 8) * SCALE)
               | (bullets[..., Y] < -8 * SCALE) | (bullets[..., Y] > (HEIGHT + 8) * SCALE))
        bullets[..., TTL] = torch.where(
            active[:, None], torch.where(out, 0, (bullets[..., TTL] - 1).clamp_min(0)),
            bullets[..., TTL],
        )
        touched = contact.any(dim=1) & (self.cooldown == 0)
        protected = touched & (self.shield > 0)
        hit = touched & ~protected
        self.shield -= protected.int()
        self.cooldown = torch.where(protected, 16, self.cooldown)
        bullets[..., TTL] = torch.where(protected[:, None] & contact, 0, bullets[..., TTL])

        survived = active & ~hit
        offset = (self.position - self._goal[self._lane, self.frame]).abs()
        reached = survived & self._edge & (self.progress == 0) & (offset <= 7 * SCALE).all(dim=1)
        damage = (survived & self._output & self._window[self._lane, self.frame]
                  & (offset[:, X] <= self._aim_width) & (self.progress < self._quota))
        self.progress += (reached | damage)
        if self._has_approach:
            sector = survived & (self.frame[:, None] == self._seams).any(dim=1)
            self.progress += sector
        endpoint = survived & (self.frame == self._duration)
        success = endpoint & (self.progress >= self._quota)
        missed = endpoint & ~success
        timeout = survived & ~endpoint & (self.frame == self._limit)
        terminal = (hit.int() * int(Event.HIT) | success.int() * int(Event.SUCCESS)
                    | missed.int() * int(Event.GOAL_MISSED) | timeout.int() * int(Event.TIMEOUT))
        self.outcome |= terminal
        events = (terminal | protected.int() * int(Event.SHIELD) | reached.int() * int(Event.REACHED)
                  | damage.int() * int(Event.DAMAGE))
        if self._has_approach:
            events |= sector.int() * int(Event.SECTOR) | (success & self._approach).int() * int(Event.ENCOUNTER)
        return events

    def step(self, actions) -> TensorTransition:
        if not self.episodes:
            raise RuntimeError("reset the arena first")
        actions = torch.as_tensor(actions, device=self.device)
        if actions.shape != self.frame.shape or actions.dtype not in (torch.int32, torch.int64):
            raise ValueError("supply one integer action per lane")
        velocity = self._velocity.index_select(0, actions)
        active = ~self.done
        self.last_action = torch.where(active, actions.int(), self.last_action)
        history = torch.cat((self.act_hist[:, 1:], self.last_action[:, None]), dim=1)
        self.act_hist = torch.where(active[:, None], history, self.act_hist)
        self.events = self._advance(velocity, active)
        self.events |= self._advance(velocity, ~self.done)
        if self.pixels:
            play = torch.cat((self.play[:, 1:], self.render()[:, None]), dim=1)
            self.play = torch.where(active[:, None, None, None], play, self.play)
        reward = ((self.events & int(Event.SUCCESS)) != 0).float() - (
            (self.events & int(Event.HIT | Event.GOAL_MISSED)) != 0
        ).float()
        truncated = self.outcome == int(Event.TIMEOUT)
        return TensorTransition(self.observe(), reward, self.done & ~truncated, truncated, self.events)

    def observe(self) -> TensorObservation | None:
        if not self.episodes:
            raise RuntimeError("reset the arena first")
        if not self.pixels:
            return None
        fill_time = self.frame * PLAY_WIDTH // self._duration
        fill_progress = self.progress * PLAY_WIDTH // self._quota.clamp_min(1)
        fills = torch.stack((fill_time, fill_progress, self.shield * 14), dim=1)
        colors = self._tensor((135, 231, 200))[None, :, None]
        hud = torch.where(self._columns < fills[..., None], colors, 18).to(torch.uint8)
        return TensorObservation(self.play, hud.repeat_interleave(2, dim=1)[:, None], self.act_hist)

    def render(self) -> torch.Tensor:
        picture = self._canvas.flatten().repeat(len(self.episodes), 1)

        def stamp(points, value, visible, offsets=self._diamond):
            cells = points[..., None, :] // (2 * SCALE) + offsets
            cols, rows = cells[..., X], cells[..., Y]
            valid = ((cols >= 0) & (cols < PLAY_WIDTH) & (rows >= 0) & (rows < PLAY_HEIGHT)
                     & visible)
            indices = (rows * PLAY_WIDTH + cols).clamp(0, PLAY_WIDTH * PLAY_HEIGHT - 1)
            brightness = torch.where(valid, value, 0).to(torch.uint8)
            picture.scatter_reduce_(1, indices.flatten(1).long(), brightness.flatten(1),
                                    reduce="amax", include_self=True)

        goal = self._goal[self._lane, self.frame]
        target = torch.stack((goal[:, X], torch.full_like(goal[:, Y], 19 * SCALE)), dim=1)
        stamp(target[:, None], torch.where(self._window[self._lane, self.frame], 228, 102)[:, None, None],
              self._output[:, None, None])
        stamp(goal[:, None], 92, (self._edge | self._approach)[:, None, None])
        if self._has_approach:
            boss = self._tensor((64 * SCALE, 24 * SCALE)).expand(len(self.episodes), 1, 2)
            offsets = self._tensor(DIAMOND + ((-2, 0), (2, 0), (0, -2), (0, 2)))
            stamp(boss, 228, (self._approach & (self.outcome == int(Event.SUCCESS)))[:, None, None], offsets)
        stamp(self.projectiles[..., :2], 166, self.projectiles[..., TTL:] > 0)
        stamp(self.position[:, None], 255, (self.last_action < 9)[:, None, None]
              | (self._diamond == 0).all(dim=1))
        return picture.reshape(-1, PLAY_HEIGHT, PLAY_WIDTH)

    def snapshot(self) -> dict:
        if not self.episodes:
            raise RuntimeError("reset the arena first")
        fields = (
            "position", "projectiles", "act_hist", "frame", "progress", "cooldown",
            "last_action", "shield", "events", "outcome",
        )
        if self.pixels:
            fields = (*fields, "play")
        return {"episodes": [(e.seed, e.task) for e in self.episodes], "pixels": self.pixels,
                "state": {key: getattr(self, key).clone() for key in fields}}

    def restore(self, snapshot: dict) -> TensorObservation | None:
        if snapshot["pixels"] != self.pixels:
            raise ValueError("snapshot observation mode differs")
        seeds, tasks = zip(*snapshot["episodes"])
        self.reset(seeds, tasks)
        for key, value in snapshot["state"].items():
            setattr(self, key, value.to(self.device, copy=True))
        return self.observe()
