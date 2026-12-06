"""Single-episode reference physics and privileged diagnostic controller."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .scenarios import (
    AIM, BULLETS, HEIGHT, HIGH, HISTORY, HUD_HEIGHT, LOW, PLAYER_RADIUS, PLAY_HEIGHT,
    PLAY_WIDTH, RADIUS, SCALE, SLOTS_PER_WAVE, STACK, TTL, VELOCITIES, VX, VY,
    WAVE_BLOCKS, WIDTH, X, Y, Event, Task, make_episode,
)

DIAMOND = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass(frozen=True)
class Observation:
    play: np.ndarray
    hud: np.ndarray
    act_hist: np.ndarray


@dataclass(frozen=True)
class Transition:
    observation: Observation | None
    reward: int
    terminated: bool
    truncated: bool
    events: Event


class Arena:
    """Fixed-point arena with two game frames per decision and muted rendering."""

    def __init__(self, *, pixels: bool = True):
        self.pixels = pixels
        self.episode = None

    def reset(self, seed: int, task: Task) -> Observation | None:
        self.episode = make_episode(seed, task)
        self.position = np.asarray(self.episode.start, dtype=np.int32)
        self.projectiles = np.zeros((BULLETS, 6), dtype=np.int32)
        self.act_hist = np.full(HISTORY, -1, dtype=np.int32)
        self.frame = self.progress = self.cooldown = self.last_action = 0
        self.shield = self.episode.shield
        self.terminated = self.truncated = False
        self.events = Event.NONE
        self.outcome = Event.NONE
        if self.pixels:
            self.play = np.repeat(self.render()[None, ...], STACK, axis=0)
        return self.observe()

    def observe(self) -> Observation | None:
        if self.episode is None:
            raise RuntimeError("reset the arena first")
        if not self.pixels:
            return None
        hud = np.full((1, HUD_HEIGHT, PLAY_WIDTH), 18, dtype=np.uint8)
        hud[0, :2, :self.frame * PLAY_WIDTH // self.episode.duration] = 135
        if self.episode.quota:
            filled = self.progress * PLAY_WIDTH // self.episode.quota
            hud[0, 2:4, :filled] = 231
        hud[0, 4:, :self.shield * 14] = 200
        return Observation(self.play.copy(), hud, self.act_hist.copy())

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    def get_events(self) -> Event:
        return self.events

    def _advance(self, velocity: np.ndarray) -> Event:
        self.frame += 1
        e = self.episode
        self.position = np.clip(self.position + velocity, LOW, HIGH).astype(np.int32)
        self.cooldown = max(self.cooldown - 1, 0)
        if self.frame >= e.first_wave and (self.frame - e.first_wave) % e.period == 0:
            wave = (self.frame - e.first_wave) // e.period
            start = (wave % WAVE_BLOCKS) * SLOTS_PER_WAVE
            incoming = e.waves[wave, :, :AIM].copy()
            aim = e.waves[wave, :, AIM].astype(bool)
            delta = self.position - incoming[aim, :2]
            span = np.maximum(np.abs(delta).max(axis=1), 1)
            speed = incoming[aim, VY]
            incoming[aim, VX] += (delta[:, X] * speed) // span
            incoming[aim, VY] = (delta[:, Y] * speed) // span
            self.projectiles[start:start + SLOTS_PER_WAVE] = incoming

        bullets = self.projectiles
        active = bullets[:, TTL] > 0
        bullets[active, :2] += bullets[active, VX:VY + 1]
        delta = bullets[:, :2] - self.position
        contact = active & ((delta * delta).sum(axis=1) <= (bullets[:, RADIUS] + PLAYER_RADIUS)**2)
        in_field = ((bullets[:, X] >= -8 * SCALE) & (bullets[:, X] <= (WIDTH + 8) * SCALE)
                    & (bullets[:, Y] >= -8 * SCALE) & (bullets[:, Y] <= (HEIGHT + 8) * SCALE))
        bullets[:, TTL] = np.where(in_field, np.maximum(bullets[:, TTL] - 1, 0), 0)
        events = Event.NONE
        if contact.any() and not self.cooldown:
            if self.shield:
                self.shield -= 1
                self.cooldown = 16
                bullets[contact, TTL] = 0
                events |= Event.SHIELD
            else:
                self.terminated = True
                self.outcome = Event.HIT
                return Event.HIT

        offset = np.abs(self.position - e.goal[self.frame])
        if e.task.name == "edge" and self.progress == 0 and (offset <= 7 * SCALE).all():
            self.progress = 1
            events |= Event.REACHED
        if (e.task.name == "window" and e.open_window[self.frame]
                and offset[X] <= (15 - e.task.difficulty) * SCALE and self.progress < e.quota):
            self.progress += 1
            events |= Event.DAMAGE

        if e.task.name == "approach" and self.frame in e.seams:
            self.progress += 1
            events |= Event.SECTOR
        if self.frame == e.duration:
            self.terminated = True
            self.outcome = Event.SUCCESS if self.progress >= e.quota else Event.GOAL_MISSED
            if e.task.name == "approach" and self.outcome == Event.SUCCESS:
                events |= Event.ENCOUNTER
        elif self.frame == e.limit:
            self.truncated = True
            self.outcome = Event.TIMEOUT
        return events | self.outcome

    def step(self, action: int) -> Transition:
        if self.episode is None:
            raise RuntimeError("reset the arena first")
        if isinstance(action, bool) or not isinstance(action, Integral) or not 0 <= action < 18:
            raise ValueError("action must be an integer from 0 to 17")
        self.events = Event.NONE
        if not self.done:
            self.last_action = int(action)
            self.act_hist = np.append(self.act_hist[1:], np.int32(action))
            for _ in range(2):
                self.events |= self._advance(VELOCITIES[action])
                if self.done:
                    break
            if self.pixels:
                self.play = np.concatenate((self.play[1:], self.render()[None, ...]), axis=0)
        reward = int(bool(self.events & Event.SUCCESS)) - int(
            bool(self.events & (Event.HIT | Event.GOAL_MISSED))
        )
        return Transition(self.observe(), reward, self.terminated, self.truncated, self.events)

    def render(self) -> np.ndarray:
        """Render one grayscale frame from the current state."""
        picture = np.full((PLAY_HEIGHT, PLAY_WIDTH), 18, dtype=np.uint8)
        picture[LOW[Y] // (2 * SCALE)] = 35
        picture[HIGH[Y] // (2 * SCALE)] = 35

        def stamp(points, value, offsets=DIAMOND):
            for dx, dy in offsets:
                cols = points[:, X] // (2 * SCALE) + dx
                rows = points[:, Y] // (2 * SCALE) + dy
                valid = (cols >= 0) & (cols < PLAY_WIDTH) & (rows >= 0) & (rows < PLAY_HEIGHT)
                np.maximum.at(picture, (rows[valid], cols[valid]), value)

        e = self.episode
        if e.task.name == "window":
            target = np.array([[e.goal[self.frame, X], 19 * SCALE]])
            stamp(target, 228 if e.open_window[self.frame] else 102)
        elif e.task.name in ("edge", "approach"):
            stamp(e.goal[self.frame:self.frame + 1], 92)
        if e.task.name == "approach" and self.outcome == Event.SUCCESS:
            stamp(np.array([[64 * SCALE, 24 * SCALE]]), 228,
                  DIAMOND + ((-2, 0), (2, 0), (0, -2), (0, 2)))
        stamp(self.projectiles[self.projectiles[:, TTL] > 0, :2], 166)
        stamp(self.position[None], 255, ((0, 0),) if self.last_action >= 9 else DIAMOND)
        return picture

    def snapshot(self) -> dict:
        """Capture all mutable state needed for a branch replay."""
        if self.episode is None:
            raise RuntimeError("reset the arena first")
        fields = (
            "position", "projectiles", "act_hist", "frame", "progress", "cooldown",
            "last_action", "shield", "terminated", "truncated", "events", "outcome",
        )
        state = {name: getattr(self, name) for name in fields}
        if self.pixels:
            state["play"] = self.play
        return {"seed": self.episode.seed, "task": self.episode.task, "pixels": self.pixels,
                "state": {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in state.items()}}

    def restore(self, snapshot: dict) -> Observation | None:
        if snapshot["pixels"] != self.pixels:
            raise ValueError("snapshot observation mode differs")
        self.reset(snapshot["seed"], snapshot["task"])
        for name, value in snapshot["state"].items():
            setattr(self, name, value.copy() if isinstance(value, np.ndarray) else value)
        return self.observe()


def geometry_action(arena: Arena) -> int:
    """Score short projected moves using privileged projectile positions."""
    e = arena.episode
    horizon = np.arange(1, 16, dtype=np.int32)
    player = np.clip(
        arena.position + VELOCITIES[:, None, :] * horizon.clip(max=6)[None, :, None], LOW, HIGH
    )
    bullets = arena.projectiles[arena.projectiles[:, TTL] > 0]
    safety = np.zeros(len(VELOCITIES))
    if len(bullets):
        forecast = bullets[None, :, :2] + horizon[:, None, None] * bullets[None, :, VX:VY + 1]
        distance = np.linalg.norm(player[:, :, None, :] - forecast, axis=-1)
        clearance = distance - bullets[None, None, :, RADIUS] - PLAYER_RADIUS
        clearance = np.where(horizon[:, None] <= bullets[:, TTL], clearance, 24 * SCALE)
        safety = np.clip(clearance.min(axis=(1, 2)) / SCALE, -10, 14)
    goal = e.goal[min(arena.frame + 4, e.duration)]
    remaining = np.linalg.norm(player[:, -1, :] - goal, axis=1) / SCALE
    return int(np.argmax(safety * 4 - remaining))
