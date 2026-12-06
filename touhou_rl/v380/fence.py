"""Frame-fence pixel source for v3.8.0.

The only producer of ``pixels_same_frame=True``.  It wraps a sampler that speaks
the round26 protocol (``FenceFrameSampler`` in the real game, a fake in tests) and
refuses to downgrade:

* a sample must carry a positive ticket and **all 13 checks**, every one true --
  "mostly exact" is not a category this project accepts;
* the pixels must have been captured inside the hold, otherwise the observation
  is not produced at all;
* the resulting record can be turned into a strict
  :class:`touhou_rl.v380.provenance.ExactFrame`, which is what a dataset may
  persist.

A failed sample raises instead of returning an unproven observation: silently
falling back would put identical-looking rows into a dataset with unknown
provenance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .live import LiveObservation
from .pixels import PixelError
from .provenance import REQUIRED_CHECKS, ExactFrame, PROOF_EXACT


@dataclass
class FenceSampleView:
    """What this module needs from a sampler sample (duck-typed on purpose)."""

    ticket: int
    logic_frame: int
    pixels: Any
    checks: dict[str, bool]
    note: str = ""


def _as_view(sample: Any) -> FenceSampleView:
    telemetry = getattr(sample, "telemetry", None)
    logic_frame = getattr(telemetry, "logic_frame", None)
    if logic_frame is None:
        raise PixelError("fence sample carries no telemetry.logic_frame")
    checks = dict(getattr(sample, "checks", {}) or {})
    return FenceSampleView(
        ticket=int(getattr(sample, "ticket", 0) or 0),
        logic_frame=int(logic_frame),
        pixels=getattr(sample, "pixels", None),
        checks=checks,
        note=str(getattr(sample, "note", "") or ""),
    )


class FencePixelSource:
    """Pull proven same-frame observations out of a fence sampler."""

    def __init__(self, sampler: Any, *, timeout: float = 2.0) -> None:
        self.sampler = sampler
        self.timeout = float(timeout)

    def next_observation(self) -> LiveObservation:
        sample = self.sampler.next(self.timeout)
        if sample is None:
            raise PixelError(
                f"no fence sample within {self.timeout}s: the game may not be holding, "
                "or the fence build is not the one running"
            )
        return self.accept(sample)

    def accept(self, sample: Any) -> LiveObservation:
        view = _as_view(sample)
        if view.ticket <= 0:
            raise PixelError(f"fence sample has no ticket: {view.note or 'no note'}")
        missing = [name for name in REQUIRED_CHECKS if name not in view.checks]
        if missing:
            raise PixelError("fence sample is incomplete, missing checks: " + ",".join(missing))
        failed = [name for name in REQUIRED_CHECKS if view.checks.get(name) is not True]
        if failed:
            raise PixelError(
                f"fence sample {view.ticket} failed checks: " + ",".join(failed)
            )
        if view.pixels is None:
            raise PixelError(
                "fence sample has no pixels; the sampler must run with with_pixels=True"
            )
        return LiveObservation(
            frame=view.logic_frame,
            legacy={},
            pixels=view.pixels,
            pixels_same_frame=True,
            note=f"fence ticket {view.ticket}, 13/13 checks",
        )

    # -- persistence -----------------------------------------------------
    @staticmethod
    def exact_frame(
        observation: LiveObservation,
        *,
        image_sha256: str,
        image_path: str,
        build: dict[str, str],
        environment: dict[str, object],
        hold_us: int | None = None,
        note: str = "",
    ) -> ExactFrame:
        """Build the strict record a dataset persists.

        The ticket is parsed back out of the observation note on purpose: if the
        note was rewritten, provenance should break loudly rather than be
        reconstructed from something that is not evidence.
        """
        if not observation.pixels_same_frame:
            raise PixelError("cannot record a non-proven observation as exact")
        ticket = None
        marker = "fence ticket "
        if marker in observation.note:
            tail = observation.note.split(marker, 1)[1].split(",", 1)[0].strip()
            if tail.isdigit():
                ticket = int(tail)
        if ticket is None:
            raise PixelError(
                f"observation note does not name its ticket: {observation.note!r}"
            )
        return ExactFrame(
            proof=PROOF_EXACT,
            logic_frame=observation.frame,
            ticket=ticket,
            checks={name: True for name in REQUIRED_CHECKS},
            image_sha256=image_sha256,
            image_path=image_path,
            build=build,
            environment=environment,
            canonical_image=False,
            hold_us=hold_us,
            note=note or observation.note,
        )
