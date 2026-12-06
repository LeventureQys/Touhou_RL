"""Normal-game evaluation with consecutive renders, logged frame inputs and stage carry."""

from collections import deque
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from tools.rl.v400_student_eval import (
    DECISION_FRAMES, DIFFICULTIES, EPISODE_SCHEMA, FLAG_PIXELS_VALID,
    DecisionLogError, EnvHarnessClient, EvalError, SharedBlock, _readings,
    _sha256, arm_identity, decision_header, decision_record, decision_steps,
    gym_actions, obs_spec, obs_spec_v2, obs_spec_v3, player_payload,
    probe_enemies, state_from_reply, validate_episode_record,
)
from touhou_rl.v400.teacher.shoot import commit_frames, release_due

NATIVE_SPEC = "v901-boxed-rgb-local-1"
NATIVE_INPUT = ("four consecutive 96x112 grayscale playfield frames and RGB playfield frames "
                "t-3 and t-1 cropped at (32,16) to 384x448; the visual policy locates its own local window")
NATIVE_DIGEST = hashlib.sha256(NATIVE_INPUT.encode()).hexdigest()


def run_episode(*, engine, data_dir, checkpoint_path, model, seed, stage, difficulty,
                max_frames, shm_name, decision_log, obs_v3=True, arm="policy",
                constant_cand=0, stop_on_death=False, decision_observer=None,
                shoot_pulse_decisions=0, stages_to_clear=1, timeout=240.):
    if not obs_v3 or difficulty != "normal" or stages_to_clear < 1 or shoot_pulse_decisions < 0:
        raise EvalError("expected Normal, obs-v3, a positive stage target and a nonnegative pulse period")
    if arm not in ("policy", "constant"):
        raise EvalError(arm)
    obs_window = "consecutive"
    repeat = 0
    use_policy = arm == "policy"
    started = time.monotonic()
    spec_version = obs_spec_v3.OBS_SPEC_VERSION
    spec_digest = obs_spec_v3.obs_spec_v3_digest()
    policy_input = "four consecutive game-area frames; HUD and own action history available"
    native = getattr(model,"needs_boxed_rgb",False)
    if native:
        spec_version,spec_digest,policy_input=NATIVE_SPEC,NATIVE_DIGEST,NATIVE_INPUT
    rgb_history=deque(maxlen=3)
    def image_planes(pixels):
        if native:
            x,y=obs_spec_v3.PLAYFIELD_ORIGIN
            image=pixels[y:y+448,x:x+384,:3].copy()
            if not rgb_history:
                rgb_history.extend((image,image))
            rgb_history.append(image)
        return obs_spec_v3.encode_planes_v3(pixels)
    identity = {
        "schema": EPISODE_SCHEMA,
        # V832-RUN-01: the arm block.  ``policy`` keeps the historical checkpoint
        # path + sha256 and only adds ``arm``; ``constant`` records its fixed
        # candidate and leaves both checkpoint fields empty (nothing was loaded).
        **arm_identity(arm=arm, constant_cand=constant_cand,
                       checkpoint_path=checkpoint_path),
        "obs_spec_version": spec_version,
        "obs_spec_digest": spec_digest,
        "seed": int(seed),
        "repeat": int(repeat),
        "suite": f"S{int(stage) + 1}N",
        "stage": int(stage),
        "difficulty": difficulty,
        "max_frames": int(max_frames),
        "decision_frames": DECISION_FRAMES,
        "obs_window": obs_window,
        "window_alignment": {
            "mode": obs_window,
            "frames_per_decision": DECISION_FRAMES,
            "renders_per_decision": DECISION_FRAMES if obs_window == "consecutive" else 1,
            "stack_span_frames": (obs_spec.FRAME_STACK if obs_window == "consecutive"
                                  else obs_spec.FRAME_STACK * DECISION_FRAMES),
            "matches_training_obs": obs_window == "consecutive",
            "training_window": (
                "DecisionObservationBuffer.stack_for(4k) = frames[4k-4..4k-1]: four "
                "consecutive game frames, one decision = four frames"),
        },
        "stage_argument_semantics": "RESET uses zero-based stage indices",
        "stop_on_death": bool(stop_on_death),
        "privilege": "deploy_pixel",
        "policy_input": policy_input,
        "referee_state_source": "engine STATE reply after each decision",
        "engine": str(engine),
        "engine_sha256": _sha256(engine),
        "not_a_gate": True,
        "not_the_confirm_split": True,
        "controller": "tools/rl/v901_stage_eval.py",
    }
    client = None
    shm = None
    frames = 0
    steps = 0
    renders = 0
    action_counts = np.zeros(obs_spec.N_MOVE_CLASSES, dtype=np.int64)
    zero_advances = 0
    end = "error"
    error = None
    start = None
    previous = None
    end_state = None
    pixels_warmup_frames = 0
    hello_role = None
    stage_start = None
    last_stage = None
    stage_changes = 0
    switch_frame = None
    exit_reason = "none"
    try:
        client = EnvHarnessClient(engine, data_dir, shm_name=shm_name, timeout=timeout)
        client.start()
        hello = client.hello()
        hello_role = hello.get("role")
        client.attach_shm()
        client.readback(True)
        shm = SharedBlock(client.shm_name or shm_name)
        reply = client.reset(stage=stage, difficulty=DIFFICULTIES.index(difficulty),
                             team=0, seed=seed)
        if reply.get("ready") != "1":
            raise EvalError(f"RESET did not reach a playable state: {reply}")
        if decision_log is not None:
            # V832-RUN-01: the block starts with this episode's entry identity, so
            # an entry hash can be recomputed from the log alone.
            decision_log.write(decision_header(
                arm=arm, seed=seed, repeat=repeat,
                frames_per_decision=DECISION_FRAMES,
                checkpoint=identity["checkpoint"],
                checkpoint_sha256=identity["checkpoint_sha256"],
                obs_spec_version=spec_version, obs_spec_digest=spec_digest,
                reset=reply))
        state = state_from_reply(client.request("STATE"))
        start = _readings(state)
        previous = start
        stage_start = int(state["stage"])
        last_stage = stage_start
        if not (shm.header()["flags"] & FLAG_PIXELS_VALID):
            # The collector needed one step before the first valid readback; do the
            # same and record how many frames it cost, never hide them.
            warm = client.step(gym_actions.cand_to_mask(0, 0), 1)
            pixels_warmup_frames += int(warm.get("advanced", 0))
            frames += pixels_warmup_frames
            state = state_from_reply(client.request("STATE"))
            previous = _readings(state)
            stage_start = int(state["stage"])
        buffer = obs_spec_v3.ObservationBufferV3()
        history = obs_spec_v2.ActionHistoryBuffer()
        encode = image_planes
        play, hud = encode(shm.pixels())
        buffer.push(play, hud)
        renders = 1

        decision_index = 0
        player_readable = decision_log is not None
        while frames < max_frames:
            decision_frame = int(frames)
            if use_policy:
                arrays = buffer.arrays()
                if decision_observer is not None:
                    decision_observer.capture(client, decision_frame, buffer)
                play_t = torch.from_numpy(arrays["play"][None]).float()
                hud_t = torch.from_numpy(arrays["hud"][None]).float()
                hist_t = torch.from_numpy(history.rows()[None]).float()
                if native:
                    cand,bomb=model.act_native(play_t,rgb_history[0],rgb_history[-1])
                else:
                    cand, bomb = model.act(play_t, hud_t, hist_t)
                if switch_frame is None and getattr(model,"switched",False):
                    switch_frame = decision_frame
            else:
                # V832-RUN-01 constant arm: the same candidate every decision, no
                # model call and no tensor, on the identical frame ruler.
                cand, bomb = int(constant_cand), 0
            mask = gym_actions.cand_to_mask(cand, bomb)
            action_counts[int(cand)] += 1
            budget = min(DECISION_FRAMES, max_frames - frames)
            units, want = decision_steps(obs_window, budget)
            pulse_masks = []
            actual_masks = []
            if shoot_pulse_decisions:
                pulse_masks = [m for m, n in commit_frames(
                    cand, bomb=bomb, decision_frames=budget,
                    release_shoot=release_due(steps, shoot_pulse_decisions)) for _ in range(n)]
            steps += 1
            ended = None
            current = None
            for _unit in range(units):
                sent_mask = pulse_masks[_unit] if pulse_masks else mask
                step_reply = client.step(sent_mask, want)
                advanced = int(step_reply.get("advanced", 0))
                if pulse_masks:
                    actual_masks.extend([int(sent_mask)] * advanced)
                frames += advanced
                if advanced <= 0:
                    zero_advances += 1
                    if zero_advances >= 3 and step_reply.get("exit") != "1":
                        raise EvalError(f"STEP advanced no frames: {step_reply}")
                else:
                    zero_advances = 0
                if step_reply.get("exit") == "1":
                    if step_reply.get("game_over") == "1":
                        ended = ("game_over", "game_over")
                    else:
                        ended = ("engine_exit", "engine_exit")
                    break
                state = state_from_reply(client.request("STATE"))
                current = _readings(state)
                observed_stage = int(state["stage"])
                if observed_stage != last_stage:
                    last_stage = observed_stage
                    stage_changes += 1
                if stage_changes >= stages_to_clear:
                    # The game crossed the requested number of stages.
                    ended = ("stage_clear", "controller")
                    break
                if current["deaths"] > previous["deaths"]:
                    if current["lives"] <= 0:
                        ended = ("game_over", "game_over")
                        break
                    if stop_on_death:
                        ended = ("death_stop", "controller")
                        break
                previous = current
                play, hud = encode(shm.pixels())
                buffer.push(play, hud)
                renders += 1
            if history is not None:
                # The history at decision t must hold a[0..t-1]; push only after the
                # action has been applied, so the current decision can never leak in.
                history.push(cand)
            if decision_log is not None:
                # V832-RUN-01: one telemetry row per decision.  ``events`` and
                # ``player``/``enemies`` are referee-side readings -- they never
                # enter ``buffer``/``history``, so the policy still sees pixels plus
                # its own action history.  A missing EVENTS word is recorded as an
                # empty list; a missing PLAYER reading omits the key (never forged).
                row_events: tuple[str, ...] = ()
                try:
                    row_events = tuple(client.events().names)
                except Exception:  # noqa: BLE001 - telemetry never aborts the episode
                    row_events = ()
                row_player = None
                if player_readable:
                    try:
                        row_player = player_payload(client.player())
                    except Exception:  # noqa: BLE001 - PLAYER is optional telemetry
                        player_readable = False
                logged = decision_record(
                    seed=seed,
                    repeat=repeat,
                    decision=decision_index,
                    frame=decision_frame,
                    frames_per_decision=int(frames) - decision_frame,
                    cand=int(cand),
                    mask=int(mask),
                    readings=current if current is not None else previous,
                    stage=int(state["stage"]),
                    events=row_events,
                    end=(ended[0] if ended is not None else ""),
                    player=row_player,
                    enemies=probe_enemies(client),
                )
                if shoot_pulse_decisions:
                    logged["step_frames"] = actual_masks
                decision_log.write(logged)
                decision_index += 1
            if ended is not None:
                end, exit_reason = ended
                break
        else:
            end = "frame_cap"
            exit_reason = "controller"
        try:
            end_state = state_from_reply(client.request("STATE"))
        except Exception:  # noqa: BLE001 - keep the last real reading, say so
            end_state = state
        identity["final_state_source"] = (
            "engine STATE reply after the final STEP" if end_state is not state
            else "last successful per-step STATE reply")
    except DecisionLogError:
        # V832-RUN-01: dropped telemetry fails the run instead of becoming a quietly
        # recorded "error" episode with a partial log.
        raise
    except BaseException as exc:  # noqa: BLE001 - a failed episode is a recorded episode
        error = f"{type(exc).__name__}: {exc}"
        end = "reset_failed" if start is None else "error"
    finally:
        if shm is not None:
            try:
                shm.close()
            except Exception:  # noqa: BLE001
                pass
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        for path in Path("/dev/shm").glob(f"{shm_name}*"):
            try:
                path.unlink()
            except OSError:
                pass

    finish = _readings(end_state) if end_state is not None else (start or {"deaths": 0.0, "lives": 0.0, "bombs": 0.0, "score": 0})
    stage_end = int(end_state["stage"]) if end_state else 0
    if stage_start is None:
        stage_start = stage_end
    if exit_reason == "none" and end not in ("error", "reset_failed"):
        exit_reason = "controller"
    record = dict(identity)
    if hasattr(model,"switched"):
        record["visual_policy_switch_frame"] = switch_frame
    record.update(
        max_frames=int(max_frames),
        frames=int(frames),
        steps=int(steps),
        renders=int(renders),
        pixels_warmup_frames=int(pixels_warmup_frames),
        deaths=float(finish["deaths"]),
        lives_end=float(finish["lives"]),
        bombs_start=float(start["bombs"]) if start else None,
        bombs_end=float(finish["bombs"]),
        bombs_used=(round(start["bombs"] - finish["bombs"], 6) if start else None),
        score=int(finish["score"]),
        score_start=int(start["score"]) if start else None,
        state_frame=int(end_state["frame"]) if end_state else 0,
        gameplay_frame=int(end_state["gameplay_frame"]) if end_state else 0,
        stage_start=int(stage_start),
        stage_end=int(stage_end),
        cleared=bool(stage_end > stage_start),
        action_histogram=[int(value) for value in action_counts],
        action0_share=float(action_counts[0] / action_counts.sum())
        if action_counts.sum() else 0.0,
        focus_classes_covered=int(sum(1 for value in range(gym_actions.MOVES_PER_CAND + 1,
                                                           obs_spec.N_MOVE_CLASSES)
                                      if action_counts[value] > 0)),
        exit=exit_reason,
        end=end,
        wall_s=round(time.monotonic() - started, 3),
        harness_role=hello_role,
        error=error,
    )
    validate_episode_record(record, expected_spec=(spec_version, spec_digest))
    return record
