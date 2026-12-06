"""Headless logic environments and a process-isolated vector interface.

The simulator uses installed game archives. All returned state is privileged
simulation output. Rendering and pixel observations are absent from this API.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import ctypes
import json
from itertools import groupby
import os
import mmap
from pathlib import Path
import shutil
import time
import uuid

import numpy as np

from tools.rl.v400_make_cfg import build
from tools.rl.v431_audio_cfg_audit import decode
from touhou_rl.v400.gym.protocol import HarnessClient, _parse
from touhou_rl.v400.labels.state import state_from_reply, decode_state


class SharedChannel:
    """Linux x86-64 futex mailbox, one outstanding decision per engine."""

    def __init__(self, client, identity):
        import platform
        if platform.machine() != "x86_64":
            raise RuntimeError("the shared-memory transport currently supports Linux x86-64")
        self.path = Path("/dev/shm") / (identity + ".mailbox")
        self.file = self.path.open("x+b")
        self.file.truncate(4096)
        self.mapping = mmap.mmap(self.file.fileno(), 4096)
        self.words = np.ndarray(1024, dtype="<u4", buffer=self.mapping)
        self.words[:] = 0
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.address = ctypes.c_void_p(self.words.ctypes.data)
        self.response_address = ctypes.c_void_p(self.words.ctypes.data + 4)
        self.client = client
        try:
            reply = _parse(client.request(f"SIMSHM {self.path}"))
            if reply.get("simshm") != "1" or self.words[48] != 1:
                raise RuntimeError(f"shared-memory setup failed: {reply}")
        except BaseException:
            self.release()
            raise

    def transact(self, mask=0, frames=0, operation=1):
        return self.receive(self.submit(mask, frames, operation))

    def submit(self, mask, frames, operation=1):
        previous = int(self.words[1])
        sequence = (previous + 1) & 0xffffffff
        self.words[2:5] = (operation, mask, frames)
        self.words[0] = sequence
        self.libc.syscall(202, self.address, 1, 1, 0, 0, 0)
        return previous, sequence

    def receive(self, ticket):
        previous, sequence = ticket
        class Timespec(ctypes.Structure):
            _fields_ = [("seconds", ctypes.c_long), ("nanos", ctypes.c_long)]

        deadline = time.monotonic() + 240
        while self.words[1] != sequence:
            if self.client._proc is None or self.client._proc.poll() is not None:
                raise RuntimeError("simulator exited while a shared-memory decision was pending")
            timeout = Timespec(1, 0)
            self.libc.syscall(202, self.response_address, 0, previous, ctypes.byref(timeout), 0, 0)
            if time.monotonic() >= deadline:
                raise TimeoutError("simulator did not acknowledge the shared-memory action")
        if self.words[8] != 1:
            raise RuntimeError("simulator did not publish tracked state")
        state = decode_state(self.words[16:41].copy())
        digest = int(self.words[10]) | (int(self.words[11]) << 32)
        reply = {"advanced": str(self.words[5]), "frame": str(self.words[12]),
                 "hash": f"{digest:016x}", "exit": str(self.words[6]), "game_over": str(self.words[7])}
        return state, reply

    def release(self):
        del self.words
        self.mapping.close()
        self.file.close()
        self.path.unlink(missing_ok=True)

    def close(self):
        try:
            self.transact(operation=2)
        finally:
            self.release()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def muted_data(target, source):
    target.mkdir(parents=True, exist_ok=False)
    for name in ("th08.dat", "thbgm.dat"):
        (target / name).symlink_to((source / name).resolve(strict=True))
    for name in ("score.dat", "modern-files.txt"):
        if (source / name).is_file():
            shutil.copy2(source / name, target / name)
    (target / "th08.cfg").write_bytes(build())
    return require_muted(target)


def require_muted(data):
    status = decode(data / "th08.cfg")
    if status is None or any(status.get(key) != 0 for key in
                             ("musicMode", "playSounds", "musicVolume", "sfxVolume")):
        raise RuntimeError(f"audio configuration must be muted: {status}")
    return status


class LogicEnv:
    """One isolated engine address space, with two-frame or bulk input steps."""

    def __init__(self, binary, game, run_dir, *, entry_gameplay_frame=2):
        if os.name != "posix":
            raise RuntimeError("the headless runtime currently targets Linux or WSL")
        self.binary = Path(binary).resolve(strict=True)
        self.game = Path(game).resolve(strict=True)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.data = self.run_dir / "game"
        self.audio = [muted_data(self.data, self.game)]
        self.client = None
        self.channel = None
        self.frames = 0
        self.done = True
        self.initial_stage = 0
        self.token = "touhou_sim_" + uuid.uuid4().hex
        self.entry_gameplay_frame = entry_gameplay_frame
        self.reset_attempts = []

    def reset(self, seed, *, stage=0, difficulty=1, team=0):
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed <= 65535:
            raise ValueError("seed must be an integer in 0..65535")
        if not 0 <= stage <= 8 or not 0 <= difficulty <= 3 or not 0 <= team <= 11:
            raise ValueError("invalid stage, difficulty or team")
        self.close()
        for attempt in range(8):
            (self.data / "th08.cfg").write_bytes(build())
            self.audio.append(require_muted(self.data))
            client = HarnessClient(self.binary, self.data.resolve(), role="shadow", timeout=240)
            try:
                client.start()
                hello, debug = client.hello(), client.debug()
                # Startup may briefly report a helper thread before any game
                # globals or frames exist. Wait only at this idle boundary;
                # RESET still requires the original single-thread invariant.
                idle = {"curState": "-1", "subthread": "0", "globals": "0", "frames": "0"}
                if (hello.get("role") == "shadow" and debug.get("threads") != "1" and
                        all(debug.get(key) == value for key, value in idle.items())):
                    observations = [debug]
                    deadline = time.monotonic() + .5
                    while debug.get("threads") != "1" and time.monotonic() < deadline:
                        time.sleep(.005)
                        debug = client.debug()
                        observations.append(debug)
                        if not all(debug.get(key) == value for key, value in idle.items()):
                            break
                    with (self.run_dir / "startup_threads.jsonl").open("a") as stream:
                        stream.write(json.dumps({"attempt": attempt, "pid": client._proc.pid,
                                                 "hello": hello, "observations": observations}) + "\n")
                    if not all(debug.get(key) == value for key, value in idle.items()):
                        raise RuntimeError(f"startup changed outside the idle boundary: {observations}")
                if hello.get("role") != "shadow" or debug.get("threads") != "1":
                    raise RuntimeError(f"expected a single-threaded shadow: {hello}, {debug}")
                reply = client.reset(stage=int(stage), difficulty=int(difficulty), team=int(team), seed=int(seed))
                if reply.get("ready") != "1":
                    raise RuntimeError(f"RESET failed: {reply}")
                state = state_from_reply(client.request("STATE"))
                accepted = (self.entry_gameplay_frame is None or
                            state["gameplay_frame"] == self.entry_gameplay_frame)
                entry = {"seed": int(seed), "reset": reply, "state": state, "accepted": accepted}
                self.reset_attempts.append(entry)
                with (self.run_dir / "reset_attempts.jsonl").open("a") as stream:
                    stream.write(json.dumps(entry) + "\n")
                self.audio.append(require_muted(self.data))
                if not accepted:
                    client.close()
                    continue
                self.client = client
                self.frames = 0
                self.done = False
                self.initial_stage = int(stage)
                self.reset_reply = reply
                return state
            except BaseException:
                proc = client._proc
                if proc is not None and proc.poll() is not None:
                    (self.run_dir / f"engine_failure-{attempt}.json").write_text(json.dumps({
                        "exit_code": proc.returncode,
                        "stderr": proc.stderr.read().decode("utf-8", "replace"),
                    }, indent=2) + "\n")
                client.close()
                raise
        raise RuntimeError("engine did not reach the requested initial gameplay frame in eight fresh resets")

    def state(self):
        if self.client is None:
            raise RuntimeError("reset is required")
        if self.channel is not None:
            return decode_state(self.channel.words[16:41].copy())
        return state_from_reply(self.client.request("STATE"))

    def hazards(self):
        if self.client is None:
            raise RuntimeError("reset is required")
        self.disconnect()
        return self.client.hazards()

    def disconnect(self):
        channel, self.channel = self.channel, None
        if channel is not None:
            channel.close()

    def step(self, mask, frames=2):
        self.prepare_step(mask, frames)
        state, reply = self.channel.transact(int(mask), int(frames))
        return self.finish_step(state, reply)

    def prepare_step(self, mask, frames):
        if self.client is None or self.done:
            raise RuntimeError("reset is required before stepping")
        if isinstance(mask, bool) or int(mask) != mask or not 0 <= mask <= 65535:
            raise ValueError("mask must be an unsigned 16-bit integer")
        if isinstance(frames, bool) or int(frames) != frames or not 1 <= frames <= 100000:
            raise ValueError("frames must be an integer in 1..100000")
        if self.channel is None:
            self.channel = SharedChannel(self.client, self.token + uuid.uuid4().hex[:8])

    def finish_step(self, state, reply):
        self.frames += int(reply["advanced"])
        self.done = reply.get("exit") == "1" or reply.get("game_over") == "1"
        return state, {"frames": self.frames, "advanced": int(reply["advanced"]), "reply": reply,
                       "stage_clear": int(state["stage"]) != self.initial_stage, "terminated": self.done}

    def sequence(self, masks):
        if self.client is None or self.done:
            raise RuntimeError("reset is required before sequence")
        actions = np.asarray(masks)
        if actions.ndim != 1 or not 0 < len(actions) <= 10000000 or actions.dtype.kind not in "iu":
            raise ValueError("masks must be a nonempty integer vector, up to ten million frames")
        if np.any(actions < 0) or np.any(actions > 65535):
            raise ValueError("mask outside 0..65535")
        self.disconnect()
        identity = self.token + "_" + uuid.uuid4().hex[:10]
        source, target = (Path("/dev/shm") / (identity + suffix) for suffix in (".rle", ".hashes"))
        try:
            with source.open("x") as stream:
                for mask, group in groupby(actions.tolist()):
                    count = sum(1 for _ in group)
                    while count:
                        n = min(count, 100000)
                        stream.write(f"{mask} {n}\n")
                        count -= n
            started = time.perf_counter()
            try:
                reply = _parse(self.client.request(f"SIMSEQ {source} {target}"))
            except BaseException:
                proc = self.client._proc
                if proc is not None and proc.poll() is not None:
                    (self.run_dir / "engine_failure.json").write_text(json.dumps({
                        "exit_code": proc.returncode,
                        "stderr": proc.stderr.read().decode("utf-8", "replace"),
                    }, indent=2) + "\n")
                raise
            elapsed = time.perf_counter() - started
            if reply.get("simseq") != "1":
                raise RuntimeError(f"simulator batch command unavailable: {reply}")
            trace = np.fromfile(target, dtype="<u8")
            if len(trace) != int(reply["advanced"]) or len(trace) > len(actions):
                raise RuntimeError("native trace length differs from acknowledged advance")
            self.frames += len(trace)
            self.done = reply.get("exit") == "1" or reply.get("game_over") == "1"
            return self.state(), {"hashes": trace, "reply": reply, "seconds": elapsed,
                                  "frames": self.frames, "terminated": self.done}
        finally:
            source.unlink(missing_ok=True)
            target.unlink(missing_ok=True)

    def close(self):
        client, self.client = self.client, None
        try:
            self.disconnect()
        finally:
            if client is not None:
                client.close()
                self.audio.append(require_muted(self.data))
            self.done = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class LogicVector:
    """Parallel instances with one engine process and private data per slot."""

    def __init__(self, binary, game, run_dir, count):
        if not 1 <= count <= 32:
            raise ValueError("vector size must be in 1..32")
        self.pool = ThreadPoolExecutor(max_workers=count)
        self.envs = []
        try:
            for i in range(count):
                self.envs.append(LogicEnv(binary, game, Path(run_dir) / f"slot-{i}"))
        except BaseException:
            self.close()
            raise

    def reset(self, seeds):
        if len(seeds) != len(self.envs):
            raise ValueError("one seed is required per slot")
        return list(self.pool.map(lambda pair: pair[0].reset(pair[1]), zip(self.envs, seeds)))

    def step(self, masks, frames=2):
        if len(masks) != len(self.envs):
            raise ValueError("one action mask is required per slot")
        for env, mask in zip(self.envs, masks):
            env.prepare_step(mask, frames)
        tickets = [env.channel.submit(int(mask), frames) for env, mask in zip(self.envs, masks)]
        return [env.finish_step(*env.channel.receive(ticket)) for env, ticket in zip(self.envs, tickets)]

    def sequences(self, actions):
        if len(actions) != len(self.envs):
            raise ValueError("one action vector is required per slot")
        return list(self.pool.map(lambda pair: pair[0].sequence(pair[1]), zip(self.envs, actions)))

    def close(self):
        try:
            list(self.pool.map(lambda env: env.close(), self.envs))
        finally:
            self.pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
