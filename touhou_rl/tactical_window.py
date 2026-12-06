"""Shared train/eval window semantics for the frozen-checkpoint diagnosis.

Two forward conventions exist in the v3.7.6 F2 behaviour-cloning pipeline and they
are *not* the same computation:

* the trainer (:func:`touhou_rl.tactical_sequence_train.window_loss`) starts every
  non-overlapping 32-row scored chunk from a **fresh** GRU state, replays the
  preceding 16 rows with gradients disabled, and scores exactly
  ``[start, start+32)`` -- rows ``[0, 16)`` and the incomplete tail are never
  scored;
* the frozen evaluator (:mod:`tools.rl.v376_eval`) runs one forward pass over the
  whole event from a zero state and *then* slices the same row indices out of it.

Both are legitimate, but a number produced by one cannot be reported as a
reproduction of the other.  This module owns the single definition of the scored
population and rebuilds both forward passes from the same helper so a diagnostic
can compare them instead of assuming they agree.

Nothing here trains, loads test assets, or relaxes a gate: it only crops tensors
and calls an existing model's ``forward_features``.
"""
from __future__ import annotations

import torch

# Mirrors tact/tactical_sequence_train.SequenceConfig, which refuses any other
# pair.  Kept as integers rather than imported so a change there cannot silently
# reinterpret an old checkpoint's scored population.
BURNIN = 16
SEQUENCE = 32
EXACT_WINDOW_ATOL = 1e-6
EXACT_WINDOW_RTOL = 1e-5


def window_starts(rows):
    """Starts of the scored chunks, byte-for-byte the trainer's ``windows()``.

    ``range(16, rows - SEQUENCE + 1, SEQUENCE)`` == ``range(16, rows - 31, 32)``.
    """
    if type(rows) is not int or rows < 0:
        raise ValueError("row count must be a nonnegative integer")
    if rows < BURNIN + SEQUENCE:
        return ()
    return tuple(range(BURNIN, rows - SEQUENCE + 1, SEQUENCE))


def scored_rows(rows):
    """Sorted row indices the trainer puts into the loss for one event."""
    return tuple(row for start in window_starts(rows) for row in range(start, start + SEQUENCE))


def leading_rows(rows):
    """The leading BURNIN rows; never scored."""
    return tuple(range(min(rows, BURNIN)))


def unscored_rows(rows):
    """Every row outside the scored chunks: the leading 16 plus any incomplete tail."""
    scored = set(scored_rows(rows))
    return tuple(row for row in range(rows) if row not in scored)


def tail_rows(rows):
    """The unscored remainder after the last complete chunk (whole tail if none fits)."""
    starts = window_starts(rows)
    begin = starts[-1] + SEQUENCE if starts else min(rows, BURNIN)
    return tuple(range(begin, rows))


def _parts(event, index):
    return {name: value[index] for name, value in event.items()}


def _slice_history(history, start, stop):
    """Row-major history tensors, exactly like ``SequenceConfig``'s event dicts."""
    return {name: value[start:stop] for name, value in history.items()}


def _batched(event, start, stop, device):
    features = event["features"][start:stop][None].to(device)
    base_logits = event["base_logits"][start:stop][None].to(device)
    history = _slice_history(event["history"], start, stop)
    return features, base_logits, {k: v[None].to(device) for k, v in history.items()}


def exact_window_logits(model, event, *, device=None):
    """Scored-row logits under the trainer's window convention.

    Returns ``(logits[rows,18], rows)`` with ``rows == scored_rows(T)``.
    """
    device = torch.device(device) if device is not None else torch.device("cpu")
    rows = len(event["features"])
    starts = window_starts(rows)
    if not starts:
        raise ValueError("event shorter than burnin+sequence cannot be scored the trainer's way")
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in starts:
            features, base_logits, history = _batched(event, start - BURNIN, start, device)
            hidden = model.forward_features(features, base_logits, history)["hidden"].detach()
            features, base_logits, history = _batched(event, start, start + SEQUENCE, device)
            chunks.append(model.forward_features(features, base_logits, history, hidden=hidden)["policy_logits"][0])
    return torch.cat(chunks, 0).cpu(), scored_rows(rows)


def full_event_logits(model, event, *, device=None):
    """Scored-row logits under the old evaluator's whole-event convention."""
    device = torch.device(device) if device is not None else torch.device("cpu")
    rows = len(event["features"])
    if not scored_rows(rows):
        raise ValueError("event shorter than burnin+sequence has no scored rows")
    model.eval()
    with torch.no_grad():
        features, base_logits, history = _batched(event, 0, rows, device)
        logits = model.forward_features(features, base_logits, history)["policy_logits"][0]
    return logits[list(scored_rows(rows))].cpu()


def compare(logits, reference, atol=EXACT_WINDOW_ATOL, rtol=EXACT_WINDOW_RTOL):
    """Quantities a report needs before it may call two forward passes equal."""
    if logits.shape != reference.shape:
        raise ValueError("compared tensors must have the same shape")
    difference = (logits - reference).abs()
    return dict(
        rows=int(logits.shape[0]),
        allclose=bool(torch.allclose(logits, reference, atol=atol, rtol=rtol)),
        atol=atol,
        rtol=rtol,
        max_abs_diff=float(difference.max()) if difference.numel() else 0.0,
        mean_abs_diff=float(difference.mean()) if difference.numel() else 0.0,
        argmax_agreement=float((logits.argmax(-1) == reference.argmax(-1)).float().mean())
        if difference.numel()
        else 1.0,
    )
