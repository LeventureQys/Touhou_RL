"""Pipeline stage 1 - collect: turn a game into raw shards.

One entry point for the four source x modality combinations that exist today, so
downstream stages never have to know which script produced a directory:

===================  =================  =======================================
source               modality           implementation
===================  =================  =======================================
``replay``           ``privileged``     ``capture_dataset.capture_replay``
``replay``           ``vision``         ``vision_capture.capture_vision``
``teacher``          ``privileged``     ``collect_pilot.collect``
``teacher``          ``vision``         not implemented (see README)
===================  =================  =======================================

The stage writes ``collect-report.json`` next to the shards.  It deliberately does
**not** compute teacher values or splits - that is the process stage's job, so a
capture can be re-processed with a different teacher without re-running the game.

v3.7.5 WP1 adds the ``frame_proof`` switch.  ``exact`` is only supported for
``replay`` + ``privileged``: every other combination is refused *before* the game
starts instead of silently falling back to the legacy capture path (which can
only ever be ``alignment_unknown``).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from ... import frame_proof

ROOT = Path(__file__).resolve().parents[3]

MODALITIES = ("privileged", "vision")
SOURCES = ("replay", "teacher")
FRAME_PROOF_CHOICES = frame_proof.PROOF_LEVELS
# source x modality combinations that the exact path actually implements
EXACT_SUPPORTED = {("replay", "privileged")}


@dataclass
class CollectSpec:
    modality: str
    out_dir: Path
    source: str = "replay"
    # replay source
    replay: Path | None = None
    every: int = 2  # vision only: record every N-th logic frame
    stage: int = -1  # -1 = the replay's own first stage
    # teacher source
    episodes: int = 4
    # shared
    max_seconds: float = 600.0
    difficulty: str = "lunatic"
    team: int = 0
    tag: str = "collect"
    overwrite: bool = False
    verbose: bool = True
    extra: dict = field(default_factory=dict)
    # v3.7.5 WP1
    frame_proof: str = frame_proof.PROOF_UNKNOWN
    exact_config: Path | None = None
    # None = "whatever the exact config says"; --trial/--no-trial override it
    trial: bool | None = None

    def validate(self) -> None:
        if self.modality not in MODALITIES:
            raise ValueError(f"modality must be one of {MODALITIES}")
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        if self.source == "replay" and self.replay is None:
            raise ValueError("source=replay requires a replay file")
        if self.source == "teacher" and self.modality == "vision":
            checkpoint = self.extra.get("checkpoint")
            if not checkpoint:
                raise ValueError("source=teacher modality=vision requires extra.checkpoint")
        if self.every < 1:
            raise ValueError("every must be >= 1")
        if self.frame_proof not in FRAME_PROOF_CHOICES:
            raise ValueError(f"frame_proof must be one of {FRAME_PROOF_CHOICES}")
        if self.frame_proof == frame_proof.PROOF_EXACT:
            if (self.source, self.modality) not in EXACT_SUPPORTED:
                raise ValueError(
                    f"frame_proof=exact is not supported for source={self.source} "
                    f"modality={self.modality}; refusing instead of falling back to a capture "
                    "path that cannot prove same-frame alignment"
                )
            if self.exact_config is None:
                raise ValueError("frame_proof=exact requires exact_config (a v375-exact-capture/1 file)")
            if self.extra:
                raise ValueError(
                    f"frame_proof=exact does not accept extra options: {sorted(self.extra)}"
                )
            if self.overwrite:
                raise ValueError(
                    "frame_proof=exact always writes a new directory; --overwrite is refused"
                )
        elif self.exact_config is not None:
            raise ValueError(
                "exact_config only applies to frame_proof=exact; refusing an option that would be "
                "ignored"
            )


def _difficulty_code(name: str) -> int:
    from ... import spec

    table = {"easy": spec.EASY, "normal": spec.NORMAL, "hard": spec.HARD, "lunatic": spec.LUNATIC}
    if name not in table:
        raise ValueError(f"unknown difficulty {name!r}")
    return table[name]


def run_collect(spec: CollectSpec) -> dict:
    """Run one capture; returns the report that was written to disk."""
    spec.validate()
    out_dir = Path(spec.out_dir)
    if out_dir.exists() and any(out_dir.glob("*.npz")) and not spec.overwrite:
        raise FileExistsError(f"{out_dir} already holds shards; pass overwrite=True")
    started = time.time()
    report: dict

    if spec.modality == "privileged" and spec.source == "replay":
        if spec.frame_proof == frame_proof.PROOF_EXACT:
            report = _run_exact_replay(spec, out_dir)
            return _write_report(spec, out_dir, report, started)

        from ...capture_dataset import capture_replay

        report = capture_replay(
            Path(spec.replay),
            out_dir,
            tag=spec.tag,
            stage=None if spec.stage < 0 else spec.stage,
            max_seconds=spec.max_seconds,
            overwrite=spec.overwrite,
            verbose=spec.verbose,
        ).as_dict()
    elif spec.modality == "privileged" and spec.source == "teacher":
        from ...collect_pilot import CollectConfig, collect

        report = collect(
            CollectConfig(
                out_dir=out_dir,
                episodes=spec.episodes,
                max_steps=20000,
                difficulty=_difficulty_code(spec.difficulty),
                team=spec.team,
                tag=spec.tag,
                max_minutes=spec.max_seconds / 60.0,
                overwrite=spec.overwrite,
                epsilon=float(spec.extra.get("epsilon", 0.05)),
            )
        )
    elif spec.modality == "vision":
        if spec.source == "teacher":
            from ...collect_student_states import StudentRolloutConfig, collect_student_states

            supported = {"checkpoint", "frameskip", "max_steps", "seed", "device", "shard_size", "practice_stage", "run_dir"}
            unknown = set(spec.extra) - supported
            if unknown:
                raise ValueError(f"unsupported teacher+vision options: {sorted(unknown)}")
            from ...pilot import PilotConfig
            report = collect_student_states(
                StudentRolloutConfig(
                    checkpoint=Path(spec.extra["checkpoint"]),
                    out_dir=out_dir,
                    episodes=spec.episodes,
                    max_steps=int(spec.extra.get("max_steps", 12000)),
                    frameskip=int(spec.extra.get("frameskip", 2)),
                    difficulty=_difficulty_code(spec.difficulty),
                    team=spec.team,
                    practice_stage=(int(spec.extra["practice_stage"]) if spec.extra.get("practice_stage") is not None else None),
                    seed=int(spec.extra.get("seed", 11)),
                    device=str(spec.extra.get("device", "cuda")),
                    shard_size=int(spec.extra.get("shard_size", 128)),
                    max_seconds=float(spec.max_seconds),
                    run_dir=Path(spec.extra["run_dir"]) if spec.extra.get("run_dir") else ROOT / "third_party/th08/build/rl/v200-student-session",
                    pilot=PilotConfig(frameskip=int(spec.extra.get("frameskip", 2)), switch_penalty=0.0),
                )
            )
        else:
            from ...vision_capture import capture_vision

            report = capture_vision(
                Path(spec.replay),
                out_dir,
                tag=spec.tag,
                every=spec.every,
                max_seconds=spec.max_seconds,
                stage=None if spec.stage < 0 else spec.stage,
                allow_append=spec.overwrite,
                freeze_limit=int(spec.extra.get("freeze_limit", 5)),
                verbose=spec.verbose,
            )
    else:  # pragma: no cover - guarded by validate()
        raise NotImplementedError(spec.modality)

    return _write_report(spec, out_dir, report, started)


def _write_report(spec: CollectSpec, out_dir: Path, report: dict, started: float) -> dict:
    trial = spec.trial
    if trial is None:
        # An exact run reports the mode it actually ran in; a legacy capture is
        # never a trial capture of the frame fence.
        exact = report.get("exact_manifest") if isinstance(report, dict) else None
        trial = bool(exact.get("trialMode")) if isinstance(exact, dict) else False
    payload = {
        "stage": "collect",
        "modality": spec.modality,
        "source": spec.source,
        "frame_proof": spec.frame_proof,
        "out_dir": str(out_dir),
        "difficulty": spec.difficulty,
        "team": spec.team,
        "trial": bool(trial),
        "extra": spec.extra,
        "elapsed_seconds": round(time.time() - started, 1),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "report": report,
    }
    if spec.frame_proof == frame_proof.PROOF_EXACT:
        import hashlib
        from ...f2_labels import evidence_sha

        def digest(path):
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()

        config_path = Path(spec.exact_config)
        collection_config = json.loads(config_path.read_text(encoding="utf-8"))
        payload["capture_identity"] = {
            "schema": "v376-replay-capture-identity/1",
            "source": "replay",
            "frame_proof": "exact",
            "replay": str(Path(spec.replay).resolve()),
            "replay_sha256": digest(spec.replay),
            "collection_config": collection_config,
            "config_sha256": evidence_sha(collection_config),
            "collection_config_file_sha256": digest(config_path),
            "exact_manifest_sha256": digest(out_dir / frame_proof.PROOF_MANIFEST_NAME),
            "requested_stage": spec.stage,
            "note": "Content identity of the supplied replay/config; exact proof certifies frames, not independent visual F2 review.",
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "collect-report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def _run_exact_replay(spec: CollectSpec, out_dir: Path) -> dict:
    """Exact replay capture: activate the address table, then capture.

    The address table must be configured before ``touhou_rl.spec`` is imported
    anywhere (``capture_dataset`` imports it at module import), which is why this
    function runs the deferred-import activation *first* and only then imports
    the capture module.
    """
    from ... import exact_capture

    if spec.overwrite:
        raise ValueError(
            "frame_proof=exact always writes a new directory; --overwrite would mix a failed run "
            "with a successful one"
        )
    config = exact_capture.load_exact_config(
        Path(spec.exact_config),
        out_dir=out_dir,
        replay=Path(spec.replay),
        stage=None if spec.stage < 0 else spec.stage,
        verbose=spec.verbose,
    )
    config.trial = bool(spec.trial) if spec.trial is not None else bool(config.trial)
    identity = exact_capture.inspect_build(
        config.build_exe, config.build_map, config.address_table
    )
    exact_capture.activate_address_table(config.address_table, identity=identity)
    from ...capture_dataset import capture_replay

    return capture_replay(
        Path(spec.replay),
        out_dir,
        tag=spec.tag,
        stage=None if spec.stage < 0 else spec.stage,
        max_seconds=spec.max_seconds,
        overwrite=False,
        verbose=spec.verbose,
        frame_proof=frame_proof.PROOF_EXACT,
        exact=config,
    ).as_dict()
