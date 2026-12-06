"""Memory-side pre-screen of F2 candidate windows (a ranking aid, not a review).

The frozen candidates are source-order windows, not detected F2 events.  Looking
at 133 of them by eye before any ranking wastes the reviewer's attention on
windows that never had a bullet aimed anywhere near the player.

This probe ranks each candidate window by *privileged* bullet-pool geometry:
for every active bullet it measures how close the bullet's straight-line path
passes to the player hitbox and whether it is still approaching.  A high score
means "the human was actually being shot at", which is a necessary (never
sufficient) condition for F2.

It is deliberately NOT evidence: memory geometry cannot show that a bullet
stream is *visible* (occlusion, overlapping bullets, off-screen muzzle), and the
F2 contract forbids using privileged state as a visual annotation.  Use it only
to decide which windows a human/agent reviewer looks at first, and record that
the reviewer looked at the actual PNGs.

Output: JSON (machine) plus a ranked table (``--table``).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCES = {
    'train': 'third_party/th08/build/rl/exact/v376-f2-train-20261104-r1',
    'validation': 'third_party/th08/build/rl/exact/v376-f2-validation-20261104-r1',
    'test': 'third_party/th08/build/rl/exact/v376-f2-test-20261104-r1',
}
REVIEW = ROOT / 'Document/Update/Alpha/v3.7.6/evidence/f2-review-20261104-r3'

#: A bullet counts as aimed when its velocity points at the player (dot > 0) and
#: the player is within this perpendicular distance of its straight path.
AIM_LATERAL_PX = 14.0
#: Ignore bullets already past the player, nearly stationary or too far away.
AIM_RANGE_PX = 280.0
MIN_SPEED = 0.5
#: A *narrow, close* aimed bullet is the actual F2 shape: it is already near the
#: player and its path passes within a couple of bullet radii of the hitbox.
#: Wide random sprays satisfy the loose test by chance once 200+ bullets exist.
NEAR_RANGE_PX = 150.0
NEAR_LATERAL_PX = 8.0
NEAR_MIN_SPEED = 1.0
#: Two fresh bullets within this cone count as one aimed volley (see below).
VOLLEY_CONE_DEGREES = 6.0


def aimed_bullets(state, bullets):
    """Return ``(aimed, near_aimed, approaching)`` counts for one same-hold frame."""
    player = (state.get('player_x'), state.get('player_y'))
    if player[0] is None or player[1] is None:
        return 0, 0, 0
    aimed = near = approaching = 0
    for bullet in bullets:
        x, y = bullet['position']
        vx, vy = bullet['velocity']
        speed = math.hypot(vx, vy)
        if speed < MIN_SPEED or bullet.get('disabled'):
            continue
        dx, dy = player[0] - x, player[1] - y
        distance = math.hypot(dx, dy)
        if not 0.0 < distance <= AIM_RANGE_PX:
            continue
        along = (vx * dx + vy * dy) / speed
        if along <= 0:
            continue
        approaching += 1
        lateral = abs(vx * dy - vy * dx) / speed
        if lateral <= AIM_LATERAL_PX:
            aimed += 1
            if (lateral <= NEAR_LATERAL_PX and distance <= NEAR_RANGE_PX
                    and speed >= NEAR_MIN_SPEED):
                near += 1
    return aimed, near, approaching


def fresh_aimed(state, bullets, previous_slots):
    """Aimed bullets that appeared since the previous sampled frame.

    A bullet caught mid-flight only looks "aimed" if the player happened to move
    into its path; a bullet measured at its *spawn* frame is the actual emission
    geometry, which is what ``F2`` needs.  Slots are pool slots, not lifetimes,
    so "absent before, present now" is an emission observation, not an identity
    claim.
    """
    player = (state.get('player_x'), state.get('player_y'))
    fresh = aimed = 0
    directions = []
    for bullet in bullets:
        if bullet['slot'] in previous_slots or bullet.get('disabled'):
            continue
        fresh += 1
        vx, vy = bullet['velocity']
        speed = math.hypot(vx, vy)
        if speed < MIN_SPEED or player[0] is None:
            continue
        dx, dy = player[0] - bullet['position'][0], player[1] - bullet['position'][1]
        distance = math.hypot(dx, dy)
        if not 0.0 < distance <= AIM_RANGE_PX:
            continue
        if (vx * dx + vy * dy) / speed <= 0:
            continue
        lateral = abs(vx * dy - vy * dx) / speed
        if lateral <= AIM_LATERAL_PX:
            aimed += 1
            directions.append((vx / speed, vy / speed))
    return fresh, aimed, directions


def coherent_volley(directions):
    """Largest group of simultaneously emitted bullets sharing one direction.

    A ring/spiral emits 20-40 bullets whose directions are spread over the whole
    circle; one or two of them can pass the "aimed" geometry test by luck.  An
    aimed volley is the opposite: a handful of bullets from one emitter with the
    *same* direction.  This separates the two without trusting memory as a
    visibility claim.
    """
    best = 0
    for i, (ax, ay) in enumerate(directions):
        count = 1
        for j, (bx, by) in enumerate(directions):
            if i == j:
                continue
            cosine = max(-1.0, min(1.0, ax * bx + ay * by))
            if math.degrees(math.acos(cosine)) <= VOLLEY_CONE_DEGREES:
                count += 1
        best = max(best, count)
    return best


def scan(capture):
    capture = ROOT / capture
    proofs = [json.loads(line) for line in
              (capture / 'proofs.jsonl').read_text(encoding='utf-8').splitlines()]
    per_sample = {}
    previous_slots = set()
    with (capture / 'audit-state.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('bulletsStatus') != 'available' or row.get('readComplete') is not True:
                raise SystemExit('full same-hold bullet pool required')
            bullets = row.get('bullets') or []
            aimed, near, approaching = aimed_bullets(row['state'], bullets)
            fresh, fresh_aimed_count, directions = fresh_aimed(row['state'], bullets, previous_slots)
            previous_slots = {bullet['slot'] for bullet in bullets if not bullet.get('disabled')}
            per_sample[int(row['sampleIndex'])] = dict(
                aimed=aimed, near=near, approaching=approaching, fresh=fresh,
                fresh_aimed=fresh_aimed_count, volley=coherent_volley(directions),
                active=int(row.get('activeCount') or 0), logic_frame=int(row['logicFrame']),
                stage_frame=int(proofs[int(row['sampleIndex'])]['stateSummary']['stageFrames']))
    return proofs, per_sample


def _longest_run(values, threshold):
    best = current = 0
    for value in values:
        current = current + 1 if value >= threshold else 0
        best = max(best, current)
    return best


def window_stats(indices, per_sample):
    aimed = [per_sample[i]['aimed'] for i in indices]
    near = [per_sample[i]['near'] for i in indices]
    fresh = [per_sample[i]['fresh'] for i in indices]
    fresh_aimed = [per_sample[i]['fresh_aimed'] for i in indices]
    volley = [per_sample[i]['volley'] for i in indices]
    approaching = [per_sample[i]['approaching'] for i in indices]
    active = [per_sample[i]['active'] for i in indices]
    return dict(
        frames_with_aimed=sum(1 for value in aimed if value),
        frames_with_three_or_more=sum(1 for value in aimed if value >= 3),
        aimed_max=max(aimed) if aimed else 0,
        aimed_total=sum(aimed),
        near_total=sum(near),
        near_max=max(near) if near else 0,
        near_frames=sum(1 for value in near if value),
        near_run=_longest_run(near, 2),
        fresh_total=sum(fresh),
        fresh_aimed_total=sum(fresh_aimed),
        fresh_aimed_frames=sum(1 for value in fresh_aimed if value),
        fresh_aimed_max=max(fresh_aimed) if fresh_aimed else 0,
        fresh_aimed_run=_longest_run(fresh_aimed, 1),
        volley_frames=sum(1 for value in volley if value >= 2),
        volley_max=max(volley) if volley else 0,
        volley_run=_longest_run(volley, 2),
        approaching_total=sum(approaching),
        active_max=max(active) if active else 0,
        active_total=sum(active),
        # Ranking weight: an aimed volley (>=2 co-directional fresh bullets aimed
        # at the player) is exactly the F2 shape; a sustained run of them is an
        # aimed *stream*.  Loose "some bullet points near the player" evidence
        # carries almost no weight because dense rings produce it by chance.
        score=12 * sum(1 for value in volley if value >= 2) + 20 * _longest_run(volley, 2)
        + 3 * sum(fresh_aimed),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', type=Path, default=None)
    parser.add_argument('--table', action='store_true')
    parser.add_argument('--capture', action='append', default=[], metavar='NAME=PATH',
                        help='override/extra capture dir (repeatable); default is the frozen r1 set')
    parser.add_argument('--review', type=Path, default=None,
                        help='review-pack root holding <name>/candidates.json')
    args = parser.parse_args(argv)
    # Explicit --capture replaces the frozen r1 set; without it, screen r1.
    sources = {} if args.capture else dict(SOURCES)
    for item in args.capture:
        name, _, path = item.partition('=')
        if not name or not path:
            parser.error('--capture requires NAME=PATH')
        sources[name] = path
    review_root = args.review or REVIEW
    result = {}
    for name, capture in sources.items():
        proofs, per_sample = scan(capture)
        candidates = json.loads((review_root / name / 'candidates.json').read_text(encoding='utf-8'))
        rows = []
        for candidate in candidates['candidates']:
            stats = window_stats(candidate['sample_indices'], per_sample)
            rows.append(dict(event_id=candidate['event_id'],
                             stage_sample_start=candidate['stage_sample_start'],
                             stage_frames=[candidate['frames'][0], candidate['frames'][-1]], **stats))
        rows.sort(key=lambda row: (-row['score'], row['stage_sample_start']))
        result[name] = dict(source=name, capture=Path(capture).as_posix(),
                            windows=len(rows), ranked=rows)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + '\n', encoding='utf-8')
    if args.table:
        for name, block in result.items():
            print(f'\n== {name} ({block["windows"]} windows, ranked by privileged aim evidence)')
            print(f'{"rank":>4} {"event_id":<22} {"frames":>13} {"vol_frm":>7} {"vol_max":>7} {"vol_run":>7} {"fresh":>6} {"frsh_aim":>8} '
                  f'{"near_run":>8} {"near_tot":>8} {"loose_max":>9} {"active_max":>10} {"score":>6}')
            for rank, row in enumerate(block['ranked'], 1):
                print(f'{rank:>4} {row["event_id"]:<22} '
                      f'{row["stage_frames"][0]:>6}-{row["stage_frames"][1]:<6} '
                      f'{row["volley_frames"]:>7} {row["volley_max"]:>7} {row["volley_run"]:>7} {row["fresh_total"]:>6} {row["fresh_aimed_total"]:>8} '
                      f'{row["near_total"]:>8} {row["aimed_max"]:>9} {row["active_max"]:>10} '
                      f'{row["score"]:>6}')
    else:
        print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())


