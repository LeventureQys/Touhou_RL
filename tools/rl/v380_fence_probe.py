"""v3.8.0 fence probe: prove same-frame pixels on the real game, then crop them.

Unlike ``frame_fence_capture.py`` (which writes a dataset for the old pipeline),
this probe answers the two questions v3.8.0 needs before any pixel training:

1. does :class:`touhou_rl.v380.fence.FencePixelSource` accept the real sampler's
   samples, i.e. does ``pixels_same_frame=True`` actually appear?
2. does a real proven frame survive :func:`touhou_rl.v380.pixels.crop_playfield`
   and :meth:`as_actor_input` (448x384, float, not a dead frame)?

It also writes strict :class:`ExactFrame` records and validates them with
``provenance.problems()``, so the identity fields required by the round26 thaw
rule are exercised against a real capture.

    python tools/rl/v380_fence_probe.py --out <new-dir> --frames 60
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FENCE_EXE = ROOT / "third_party/th08/build_fence/th08.exe"
FENCE_ADDRESSES = ROOT / "third_party/th08/build_fence/frame-fence-addresses.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("v380-fence-probe", description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "Document/Update/Alpha/v3.8.0/evidence/fence-probe-v1"))
    parser.add_argument("--run-dir", default=str(ROOT / "third_party/th08/build/rl/v380-fence"))
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--mode", choices=["demo", "practice", "replay"], default="practice")
    parser.add_argument(
        "--replay-file",
        default=str(ROOT / "th08_replay/Th8_ud2970.rpy"),
        help="replay to play back in --mode replay (default: the only Normal recording)",
    )
    parser.add_argument("--difficulty", default="normal")
    parser.add_argument("--practice-stage", type=int, default=0)
    parser.add_argument("--hold-every", type=int, default=1)
    parser.add_argument("--hold-max-us", type=int, default=90_000)
    parser.add_argument("--warmup-seconds", type=float, default=6.0)
    parser.add_argument("--save-png", type=int, default=8, help="how many proven frames to keep")
    parser.add_argument(
        "--hold-action",
        type=int,
        default=-1,
        help=(
            "18-way candidate to hold while sampling (-1 = read only). 3 = east, "
            "7 = west, 0 = idle; see touhou_rl.v380.live.env_action"
        ),
    )
    parser.add_argument(
        "--wait-alive",
        type=float,
        default=12.0,
        help="seconds to wait for player_state==0 before sampling (stage-entry banner)",
    )
    parser.add_argument(
        "--min-stage-frames",
        type=int,
        default=0,
        help="skip frames until stage_frames reaches this (avoids the title-card overlay)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="if > 0, record this many paced transitions instead of a read-only sample run",
    )
    parser.add_argument(
        "--action-cycle",
        default="3,3,7,7,0",
        help="comma-separated 18-way candidates cycled across the recorded steps",
    )
    parser.add_argument(
        "--save-dataset",
        action="store_true",
        help="also persist each proven frame as npz plus the reported input mask (replay capture)",
    )
    parser.add_argument(
        "--frame-start",
        type=int,
        default=-1,
        help="skip (ack) until this stage frame before recording; -1 records immediately",
    )
    parser.add_argument(
        "--label-stage",
        type=int,
        default=0,
        help="replay stage whose input stream supplies the labels",
    )
    parser.add_argument(
        "--replay-stage",
        type=int,
        default=0,
        help=(
            "replay stage to play back (0-based index in the replay's stage "
            "list).  Until this existed, every capture started at stage 0, which "
            "is why no other stage's human demonstrations could be collected."
        ),
    )
    args = parser.parse_args(argv)

    out = Path(args.out)
    if out.exists():
        print(f"refusing to reuse {out}; choose a new --out", file=sys.stderr)
        return 2
    if not FENCE_EXE.is_file() or not FENCE_ADDRESSES.is_file():
        print("missing fence build or address table", file=sys.stderr)
        return 2

    os.environ["TH08_ADDRESS_FILE"] = str(FENCE_ADDRESSES)
    for path in (ROOT, ROOT / "tools/rl", ROOT / "third_party/th08/scripts"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    from frame_fence_round1 import prepare_fence_template, text_section_sha256

    from touhou_rl import menu, spec
    from touhou_rl.framefence import FenceFrameSampler, FrameFence
    from touhou_rl.session import GameSession, SessionOptions, prepare_run_dir
    from touhou_rl.v380 import pixels
    from touhou_rl.v380.fence import FencePixelSource
    from touhou_rl.v380.provenance import problems

    difficulties = {
        "easy": spec.EASY, "normal": spec.NORMAL, "hard": spec.HARD,
        "lunatic": spec.LUNATIC, "extra": spec.EXTRA,
    }
    if args.difficulty not in difficulties:
        print(f"unknown difficulty {args.difficulty!r}", file=sys.stderr)
        return 2

    build_identity = {
        "exeSha256": sha256(FENCE_EXE),
        "textSha256": text_section_sha256(FENCE_EXE),
        "addressTableSha256": sha256(FENCE_ADDRESSES),
        "mapSha256": sha256(ROOT / "third_party/th08/build_fence/th08.map"),
    }
    environment = {
        "platform": sys.platform,
        "gpu": "RTX 4070 SUPER / driver 617.42",
        "driver": "617.42",
        "python": sys.version.split()[0],
        "gitHead": "see evidence/identity-v1",
        "windowMode": "windowed 640x480, D3D8 COPY, no vsync",
        "clientSize": [640, 480],
        "inputBackend": "SendInput/PostMessage via GameSession",
    }

    out.mkdir(parents=True, exist_ok=False)
    frames_dir = out / "frames"
    frames_dir.mkdir()
    jsonl_path = out / "proven-frames.jsonl"

    template = prepare_fence_template()
    run_dir = Path(args.run_dir)
    # SendInput, not PostMessage: the menu only reacts to the foreground window
    # (README, "需要真机时"). PostMessage works for in-game play but cannot move
    # the start-menu cursor -- the first run failed exactly there.
    prepare_run_dir(
        run_dir, template, windowed=True,
        default_difficulty=difficulties[args.difficulty],
        use_postmessage_input=False, force=True,
    )

    session = GameSession(SessionOptions(run_dir=run_dir, windowed=True, boot_timeout_s=45.0))
    fence = None
    accepted = 0
    rejected = 0
    crop_failures = 0
    records: list[dict] = []
    crop_samples: list[dict] = []
    motion: list[dict] = []
    label_summary = None
    evidence_storage = None
    skipped = 0
    started = time.perf_counter()
    error: str | None = None
    try:
        session.start()
        fence = FrameFence.open(timeout=20.0)
        if fence.header()["pid"] != session.pid:
            raise RuntimeError("stale fence section: pid mismatch")
        fence.configure(enable=True, hold_every=0, hold_max_us=args.hold_max_us)

        if args.mode == "practice":
            menu.enter_game(
                session,
                difficulty=difficulties[args.difficulty],
                practice_stage=args.practice_stage,
            )
        elif args.mode == "replay":
            replay_path = Path(args.replay_file)
            if not replay_path.is_file():
                raise RuntimeError(f"missing replay {replay_path}")
            menu.install_replay(run_dir, replay_path, index=1)
            menu.enter_replay(session, replay_index=0, stage=args.replay_stage)
            # The menu navigated with SendInput; during playback the game reads its
            # own recorded input, so our keyboard must be released before sampling.
            try:
                session.keyboard.release_all()
            except Exception:  # noqa: BLE001
                pass
        else:
            deadline = time.perf_counter() + 30.0
            while time.perf_counter() < deadline:
                if session.read_state(with_bullets=False).supervisor_state == spec.STATE_GAME_MANAGER:
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError("attract demo never started")

        deadline = time.perf_counter() + args.warmup_seconds
        while time.perf_counter() < deadline:
            time.sleep(0.05)

        # Stage entry shows a title card and grants invulnerability for ~240
        # logical frames; sampling there proves the mechanism but not gameplay.
        alive_at = None
        alive_deadline = time.perf_counter() + args.wait_alive
        while time.perf_counter() < alive_deadline:
            current = session.read_state(with_bullets=False)
            if int(current.player_state) == 0 and not current.is_demo:
                alive_at = int(current.gameplay_frame)
                break
            time.sleep(0.05)

        expected_mask = None
        if args.hold_action >= 0:
            from touhou_rl.v380.live import env_action

            move, shoot, focus, bomb = env_action(args.hold_action)
            buttons = spec.action_to_buttons((move, shoot, focus, bomb))
            expected_mask = int(buttons)
            keys = set()
            for bit, name in (
                (spec.BTN_UP, "up"), (spec.BTN_DOWN, "down"), (spec.BTN_LEFT, "left"),
                (spec.BTN_RIGHT, "right"), (spec.BTN_SHOOT, "z"),
                (spec.BTN_FOCUS, "shift"), (spec.BTN_BOMB, "x"),
            ):
                if buttons & bit:
                    keys.add(name)
            session.keyboard.set_keys(keys)

        start_ticket = fence.ticket
        wait_until = time.perf_counter() + 5.0
        while fence.ticket == start_ticket and time.perf_counter() < wait_until:
            time.sleep(0.0005)
        fence.ack(fence.ticket)
        fence.configure(
            enable=True, pixels=True, hold_every=args.hold_every,
            hold_min_us=0, hold_max_us=args.hold_max_us,
        )
        # accept_current consumes the hold that is already open instead of waiting
        # for the next one (round26: 3.8 -> 45.2 samples/s at the same checks).
        sampler = FenceFrameSampler(
            session, fence, with_pixels=True, with_enemies=True, accept_current=True
        )
        source = FencePixelSource(sampler, timeout=3.0)

        # Skip the stage-entry overlay: it is drawn over the playfield for a few
        # seconds and would otherwise be baked into every recorded frame.
        gate_reached = None
        if args.min_stage_frames > 0:
            gate_deadline = time.perf_counter() + 20.0
            while time.perf_counter() < gate_deadline:
                sample = sampler.next(timeout=2.0)
                if sample is None or sample.telemetry is None:
                    break
                if int(sample.telemetry.stage_frames) >= args.min_stage_frames:
                    gate_reached = int(sample.telemetry.stage_frames)
                    break

        if args.steps > 0:
            from touhou_rl.v380.collect import FrameWriter
            from touhou_rl.v380.driver import run_episode
            from touhou_rl.v380.fence_env import FenceStepEnv, mask_ok
            from touhou_rl.v380.rollout import RolloutRecorder

            cycle = [int(part) for part in args.action_cycle.split(",") if part.strip()]
            if not cycle:
                raise RuntimeError("--action-cycle is empty")

            class CycleActor:
                def __init__(self, actions):
                    self.actions = list(actions)
                    self.index = 0

                def initial_hidden(self):
                    return None

                def act(self, observation, hidden, context=None):
                    candidate = self.actions[self.index % len(self.actions)]
                    self.index += 1
                    return candidate, 0.0, 0.0, None

                def value(self, observation, hidden, context=None) -> float:
                    return 0.0

            # The probe directory already exists; the dataset gets its own subdir
            # so a rerun can never overwrite a previous capture.
            writer = FrameWriter(out / "dataset", save_pixels=True)
            fence_env = FenceStepEnv(session, fence, sampler, period_frames=2, on_sample=writer.write)
            recorder = RolloutRecorder()
            started_steps = time.perf_counter()
            summary = run_episode(
                CycleActor(cycle), fence_env, recorder, decisions=args.steps, frames_per_decision=2
            )
            elapsed = time.perf_counter() - started_steps
            fence_env.close()
            writer.close()

            rows = []
            for index, step in enumerate(recorder.steps()):
                assert step.result is not None
                requested = int(step.result.info.get("requestedMask", 0))
                reported = int(fence_env.masks_seen[index])
                rows.append(
                    {
                        "step": index,
                        "action": step.action,
                        "frame": step.frame,
                        "nextFrame": step.result.next_frame,
                        "frames": step.result.frames,
                        "requestedMask": requested,
                        "reportedMask": reported,
                        "maskOk": mask_ok(reported, requested),
                        "termination": step.result.termination.value,
                        "pixelsProven": bool(
                            getattr(step.result.next_observation, "pixels_same_frame", False)
                        ),
                    }
                )
            verdict = {
                "passed": bool(rows)
                and all(row["frames"] == 2 for row in rows)
                and all(row["maskOk"] for row in rows)
                and all(row["pixelsProven"] for row in rows),
                "transitions": len(rows),
                "exactFrames": sum(1 for row in rows if row["frames"] == 2),
                "maskOk": sum(1 for row in rows if row["maskOk"]),
                "provenPixels": sum(1 for row in rows if row["pixelsProven"]),
                "framesPerSecond": round(len(rows) / elapsed, 3) if elapsed else None,
            }
            payload = {
                "schema": "v380-fence-steps/2",
                "role": "paced transitions plus persisted playfields; no training",
                "build": build_identity,
                "environment": environment,
                "mode": args.mode,
                "difficulty": args.difficulty,
                "practiceStage": args.practice_stage,
                "actionCycle": cycle,
                "minStageFrames": args.min_stage_frames,
                "gateReachedStageFrames": gate_reached,
                "episode": {
                    "decisions": summary.decisions,
                    "frames": summary.frames,
                    "termination": summary.termination.value,
                    "startFrame": summary.start_frame,
                    "endFrame": summary.end_frame,
                },
                "storage": writer.summary(),
                "steps": rows,
                "fenceFinal": {
                    "ticket": fence.ticket,
                    "holdCount": fence.telemetry().hold_count,
                    "holdBudgetSkips": fence.telemetry().hold_budget_skips,
                },
                "verdict": verdict,
            }
            (out / "transitions.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            print(json.dumps({"out": str(out / "transitions.json"), **verdict}, indent=2))
            return 0 if verdict["passed"] else 1

        # Skip frames until the requested stage frame (capture must land on the
        # window the labels describe).
        skipped = 0
        if args.frame_start >= 0:
            skip_deadline = time.perf_counter() + 120.0
            while time.perf_counter() < skip_deadline:
                sample = sampler.next(timeout=2.0)
                if sample is None or sample.telemetry is None:
                    raise RuntimeError("fence stopped while seeking the target frame")
                skipped += 1
                if int(sample.telemetry.logic_frame) >= args.frame_start:
                    first_frame = int(sample.telemetry.logic_frame)
                    break
            else:
                raise RuntimeError(f"could not reach stage frame {args.frame_start}")
        else:
            first_frame = None

        with jsonl_path.open("x", encoding="utf-8") as jsonl:
            dataset_writer = None
            if args.save_dataset:
                from touhou_rl.v380.collect import FrameWriter

                dataset_writer = FrameWriter(out / "dataset", save_pixels=True)
            # The seek consumed one sample; if it was already sampled it must be
            # recorded first rather than silently dropped.
            pending = None
            if first_frame is not None and args.frame_start >= 0:
                pending = sample
            for index in range(args.frames):
                if pending is not None:
                    sample = pending
                    pending = None
                else:
                    sample = sampler.next(timeout=3.0)
                if sample is None:
                    rejected += 1
                    records.append({"index": index, "rejected": "no sample within timeout"})
                    continue
                try:
                    observation = source.accept(sample)
                except Exception as exc:  # noqa: BLE001 - a rejected sample is a result
                    rejected += 1
                    records.append({"index": index, "rejected": f"{type(exc).__name__}: {exc}"})
                    continue
                accepted += 1
                telemetry = sample.telemetry
                if dataset_writer is not None:
                    dataset_writer.write(observation)
                record = FencePixelSource.exact_frame(
                    observation,
                    image_sha256=hashlib.sha256(observation.pixels.tobytes()).hexdigest().upper(),
                    image_path=f"frames/{index:05d}.png",
                    build=build_identity,
                    environment=environment,
                    note=observation.note,
                )
                motion.append(
                    {
                        "index": index,
                        "logicFrame": observation.frame,
                        "playerX": None if telemetry is None else round(float(telemetry.player_x), 3),
                        "inputMask": None if telemetry is None else int(telemetry.input_mask),
                        "playerState": None if telemetry is None else int(telemetry.player_state),
                        "isReplay": None
                        if getattr(sample, "state", None) is None
                        else bool(getattr(sample.state, "is_replay", False)),
                        "stage": None
                        if getattr(sample, "state", None) is None
                        else int(getattr(sample.state, "stage", -1)),
                        "lives": None
                        if getattr(sample, "state", None) is None
                        else int(getattr(sample.state, "lives", -1)),
                    }
                )
                issues = problems(record)
                if issues:
                    records.append({"index": index, "problems": issues})
                else:
                    jsonl.write(json.dumps(record.as_dict(), sort_keys=True) + "\n")
                if accepted <= args.save_png:
                    from PIL import Image

                    Image.fromarray(observation.pixels).save(frames_dir / f"{index:05d}.png")
                if accepted <= 3 or accepted % 20 == 0:
                    try:
                        view = pixels.crop_playfield(observation.pixels)
                        tensor = view.as_actor_input()
                        crop_samples.append(
                            {
                                "index": index,
                                "logicFrame": observation.frame,
                                "shape": list(tensor.shape),
                                "dtype": str(tensor.dtype),
                                "min": round(float(tensor.min()), 4),
                                "max": round(float(tensor.max()), 4),
                                "mean": round(float(tensor.mean()), 4),
                                "uniform": view.uniform,
                            }
                        )
                    except Exception as exc:  # noqa: BLE001
                        crop_failures += 1
                        crop_samples.append({"index": index, "error": f"{type(exc).__name__}: {exc}"})

        if dataset_writer is not None:
            dataset_writer.close()
            evidence_storage = dataset_writer.summary()
        else:
            evidence_storage = None

        # Replay labels come from the recording, aligned by stage frame: the fence
        # telemetry reports the *physical* keyboard, which is zero during playback.
        labels: list[dict] = []
        label_summary = None
        if args.mode == "replay" and motion:
            from replay_file import decode as replay_decode
            from replay_file import inspect as replay_inspect

            from touhou_rl.v380.live import candidate_from_mask
            from touhou_rl.v380.replay import align_masks, decode_records

            replay_path = Path(args.replay_file)
            raw = replay_decode(replay_path.read_bytes())
            info = replay_inspect(replay_path)
            stage_info = next(
                (item for item in info["stages"] if int(item["index"]) == args.label_stage),
                None,
            )
            if stage_info is None:
                raise RuntimeError(f"replay has no stage {args.label_stage}")
            stride = 6 if info["extended"] else 2
            offset = stage_info["offset"] + 0x24
            replay_records = decode_records(
                raw[offset : offset + stage_info["inputRecords"] * stride],
                extended=bool(info["extended"]),
                allow_unknown_flags=True,
            )
            start = int(motion[0]["logicFrame"])
            masks = align_masks(replay_records, start_frame=start, count=len(motion))
            for row, mask in zip(motion, masks):
                candidate, reason = candidate_from_mask(mask)
                labels.append(
                    {
                        "logicFrame": row["logicFrame"],
                        "mask": int(mask),
                        "candidate": candidate,
                        "unmappable": reason,
                        "playerX": row["playerX"],
                    }
                )
            with (out / "labels.jsonl").open("x", encoding="utf-8") as handle:
                for row in labels:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
            direction_agreement = 0
            directional = 0
            for previous, current in zip(labels, labels[1:]):
                if previous["playerX"] is None or current["playerX"] is None:
                    continue
                delta = current["playerX"] - previous["playerX"]
                if abs(delta) < 0.5:
                    continue
                directional += 1
                if current["mask"] & 0x80 and delta > 0:
                    direction_agreement += 1
                elif current["mask"] & 0x40 and delta < 0:
                    direction_agreement += 1
            label_summary = {
                "replay": replay_path.name,
                "stage": args.label_stage,
                "frames": len(labels),
                "mappable": sum(1 for row in labels if row["candidate"] is not None),
                "distinctCandidates": len(
                    {row["candidate"] for row in labels if row["candidate"] is not None}
                ),
                "directionalFrames": directional,
                "directionAgreement": direction_agreement,
            }
        final = {
            "ticket": fence.ticket,
            "holdCount": fence.telemetry().hold_count,
            "holdMaxUs": fence.telemetry().hold_max_us,
            "holdBudgetSkips": fence.telemetry().hold_budget_skips,
        }
    except Exception as exc:  # noqa: BLE001
        import traceback

        error = f"{type(exc).__name__}: {exc}"
        final = {"error": error, "traceback": traceback.format_exc()}
    finally:
        if fence is not None:
            try:
                fence.disable()
            except Exception:  # noqa: BLE001
                pass
            fence.close()
        session.close()

    checks = {
        "enough_frames": accepted >= min(10, args.frames),
        "no_rejections": rejected == 0,
        "all_records_valid": all("problems" not in item for item in records),
        "crop_path_ok": bool(crop_samples) and crop_failures == 0,
        "crop_shape_448x384": all(
            item.get("shape") == [3, 448, 384] for item in crop_samples if "shape" in item
        ),
        "sampled_after_invulnerability": bool(alive_at) or args.mode == "demo",
    }
    if label_summary is not None:
        checks["labels_complete"] = label_summary["frames"] == accepted
        # Long windows legitimately contain bomb / no-shoot frames that are outside
        # the 18-way candidate set, so the ratio is reported rather than required to
        # be 100%.  Below half, the window is not usable as behaviour data.
        checks["labels_mostly_mappable"] = (
            label_summary["mappable"] >= 0.5 * label_summary["frames"]
        )
    if expected_mask is not None:
        masks = [item["inputMask"] for item in motion if item["inputMask"] is not None]
        xs = [item["playerX"] for item in motion if item["playerX"] is not None]
        checks["input_mask_reflects_action"] = bool(masks) and all(
            (mask & expected_mask) == expected_mask for mask in masks
        )
        checks["player_displaced"] = len(set(xs)) > 1
    verdict = {
        "passed": all(checks.values()) and error is None,
        "checks": checks,
        "accepted": accepted,
        "rejected": rejected,
        "cropFailures": crop_failures,
        "expectedMask": expected_mask,
        "aliveAtFrame": alive_at,
    }
    payload = {
        "schema": "v380-fence-probe/1",
        "role": "same-frame proof + pixel crop on the research fence build; no training",
        "build": build_identity,
        "environment": environment,
        "mode": args.mode,
        "difficulty": args.difficulty,
        "practiceStage": args.practice_stage,
        "holdAction": args.hold_action,
        "framesRequested": args.frames,
        "wallSeconds": round(time.perf_counter() - started, 3),
        "cropSamples": crop_samples,
        "motion": motion,
        "labels": label_summary,
        "storage": evidence_storage,
        "skippedFrames": skipped,
        "rejectedSamples": [item for item in records if "problems" in item or "rejected" in item][:20],
        "fenceFinal": final,
        "error": error,
        "verdict": verdict,
    }
    (out / "probe.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out / "probe.json"), **verdict}, indent=2))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
