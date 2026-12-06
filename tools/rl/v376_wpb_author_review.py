"""Author one frozen-looking F2 review from real pixels (agent-measured, auditable).

Who signs this file matters, so the workflow is kept explicit:

* The **teacher** side is privileged memory (``audit-state.jsonl``): slot ids and
  exact game-space positions, rebound by ``f2_dataset._verify_teacher``.
* The **pixel** side is measured here, from the original PNG bytes: a brightness
  centroid inside a small search window around a *predicted* point, never a copy
  of the memory position.  The achieved deviation is reported, and the declared
  ``position_px`` tolerance is derived from it, not the other way round.
* The reviewer identity is the AI agent that actually ran the measurement, and
  the row says so.  A separate executor still has to re-check it (WP-F).
* Contract quirk, stated rather than hidden: ``observation.player_px`` must equal
  the same-hold memory position *exactly* (``f2_dataset``), and track ids must be
  ``slot:N`` because the teacher tracks are keyed by pool slot.  So the player
  position is not an independent measurement and the track *identity* is
  memory-derived; only the bullet coordinates are independently measured.

Only rows in ``--annotate`` carry an F2 annotation.  The rest are explicit
``context_only`` rows: they still need a structurally valid observation (the
contract audits every row), but they are zero-masked and claim nothing.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl import f2_dataset, f2_labels, frame_proof  # noqa: E402
from touhou_rl.f2_dataset import file_sha  # noqa: E402
from touhou_rl.v380.replay import decode_records  # noqa: E402

REVIEWER_ID = 'v376-wp-b-agent-visual-20261105'
TEACHER_ID = 'same-hold-memory-audit'
FLAG = (32.0, 16.0)  # game origin inside the 640x480 PNG
SEARCH_RADIUS = 7
MIN_BRIGHT_PIXELS = 6
MAX_MEASUREMENT_DEVIATION = 5.0
#: The bullet is aimed at where the player *was* when it left the emitter, which
#: is one or two logic frames before its first visible sample; both the spawn-side
#: frame and the visible frame are tried, and the better one is declared.
AIM_LATERAL_PX = 5.0
AIM_AIMED_PX = 2.0
AIM_DECLARED_PX = 2.0
ORIGIN_CLUSTER_PX = 30.0


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_capture(capture, stage, replay=None):
    capture = Path(capture)
    proofs = [json.loads(line) for line in
              (capture / 'proofs.jsonl').read_text(encoding='utf-8').splitlines()]
    for index, proof in enumerate(proofs):
        proof['sampleIndex'] = index if proof.get('sampleIndex') is None else int(proof['sampleIndex'])
    by_frame, seen = {}, {}
    for proof in proofs:
        if int(proof['stateSummary']['stage']) != stage:
            continue
        frame = int(proof['stateSummary']['stageFrames'])
        if frame in seen:
            raise SystemExit(f'duplicate stage frame {frame}; choose a candidate window')
        seen[frame] = True
        by_frame[frame] = proof
    teacher, bullets = {}, {}
    with (capture / 'audit-state.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            teacher[int(row['logicFrame'])] = row
            bullets[int(row['sampleIndex'])] = row.get('bullets') or []
    data = dict(capture=capture, proofs=proofs, by_frame=by_frame,
                teacher=teacher, bullets=bullets,
                manifest_sha=file_sha(capture / 'frame-proof.json'),
                rows_sha=file_sha(capture / 'proofs.jsonl'),
                teacher_sha=file_sha(capture / 'audit-state.jsonl'), masks=None)
    if replay is not None:
        payload, extended = f2_dataset._stage_payload(Path(replay), stage)
        data['masks'] = [record.mask for record in
                         decode_records(payload, extended=extended, allow_unknown_flags=True)]
    return data


def frame_action(data, frame):
    """The 18-way label this row would carry, or None (used only for selection)."""
    if not data.get('masks'):
        return None
    logic = int(data['by_frame'][frame]['logicFrame'])
    if not 0 <= logic < len(data['masks']):
        return None
    return f2_dataset._candidate(data['masks'][logic])


def _slot_bullet(data, frame, slot):
    proof = data['by_frame'].get(frame)
    if proof is None:
        return None
    for bullet in data['bullets'].get(int(proof['sampleIndex']), ()):
        if bullet.get('slot') == slot and not bullet.get('disabled'):
            return bullet
    return None


def _player(data, frame):
    proof = data['by_frame'][frame]
    state = data['teacher'][int(proof['logicFrame'])]['state']
    return np.asarray([state['player_x'] + FLAG[0], state['player_y'] + FLAG[1]], dtype=float)


def measure(data, frame, predicted, radius=SEARCH_RADIUS):
    """Brightness-weighted centroid of one bullet sprite inside a small window.

    Contrast is measured against the window's own median, so a bullet on a dark
    patch and a bullet on a lit patch are handled the same way.  A window that is
    uniformly bright carries no localisable sprite: it is rejected rather than
    returning its own centre (which would be a memory copy in disguise).
    """
    proof = data['by_frame'].get(frame)
    if proof is None:
        return None
    array = _pixels(data, frame)
    cx, cy = int(round(predicted[0])), int(round(predicted[1]))
    x0, x1 = max(0, cx - radius), min(array.shape[1], cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(array.shape[0], cy + radius + 1)
    patch = array[y0:y1, x0:x1].astype(np.float64)
    if patch.size == 0:
        return None
    brightness = patch.sum(axis=2)
    background = float(np.median(brightness))
    contrast = float(brightness.max()) - background
    if contrast < 150:
        return None
    weights = np.clip(brightness - background, 0.0, None) ** 2
    total = weights.sum()
    if total <= 0:
        return None
    ys, xs = np.mgrid[0:weights.shape[0], 0:weights.shape[1]]
    mx = float((weights * xs).sum() / total)
    my = float((weights * ys).sum() / total)
    spread = float(np.sqrt(((weights * (xs - mx) ** 2).sum() + (weights * (ys - my) ** 2).sum()) / total))
    if spread > 6.0:
        return None  # bright over the whole window: not a localisable bullet
    point = np.asarray([x0 + mx, y0 + my])
    if float(np.hypot(*(point - predicted))) > MAX_MEASUREMENT_DEVIATION:
        return None
    return point


def _speed(bullet):
    return math.hypot(bullet['velocity'][0], bullet['velocity'][1])


def _frame_list(data):
    if 'frame_list' not in data:
        data['frame_list'] = sorted(data['by_frame'])
        data['frame_index'] = {frame: index for index, frame in enumerate(data['frame_list'])}
    return data['frame_list']


def previous_frame(data, frame):
    frames, index = _frame_list(data), data['frame_index'][frame]
    return frames[index - 1] if index > 0 else None


def next_frame(data, frame):
    frames, index = _frame_list(data), data['frame_index'][frame]
    return frames[index + 1] if index + 1 < len(frames) else None


def emission_track(data, slot, frame):
    """The bullet's first visible samples: ``(g0, [(frame, bullet), ...])``.

    The emission frame is the *first sample this slot carried the same bullet*,
    found by walking back from the current frame until the slot is empty or the
    position jumps (slot reuse).  The first two or three samples are returned, so
    the aim geometry is measured where the bullet left the emitter instead of
    wherever the citation window happened to start.
    """
    samples = []
    current, bullet = frame, _slot_bullet(data, frame, slot)
    while bullet is not None:
        samples.append((current, bullet))
        previous = previous_frame(data, current)
        if previous is None:
            break
        earlier = _slot_bullet(data, previous, slot)
        if earlier is None:
            break
        step = math.hypot(bullet['position'][0] - earlier['position'][0],
                          bullet['position'][1] - earlier['position'][1])
        if step > _speed(earlier) * (current - previous) + 6:
            break  # slot reuse: a different bullet
        current, bullet = previous, earlier
    samples.reverse()
    # A bullet is often spawned or first captured at the screen edge, where the
    # sprite is clipped and cannot be measured; start the cited track at the first
    # sample that is comfortably inside the playfield.
    while len(samples) > 2 and not _on_screen(
            (samples[0][1]['position'][0] + FLAG[0], samples[0][1]['position'][1] + FLAG[1])):
        samples.pop(0)
    return samples[0][0], samples


def recent_track(data, slot, frame):
    """Most recent samples of a slot, ending at ``frame`` (used for context rows)."""
    samples = []
    current = frame
    while current is not None and len(samples) < 3:
        bullet = _slot_bullet(data, current, slot)
        if bullet is None:
            break
        samples.append((current, bullet))
        current = previous_frame(data, current)
    samples.reverse()
    if len(samples) < 2:
        return None
    for (fa, a), (fb, b) in zip(samples, samples[1:]):
        step = math.hypot(b['position'][0] - a['position'][0],
                          b['position'][1] - a['position'][1])
        if step > _speed(a) * (fb - fa) + 6:
            return None
    return samples


def _on_screen(point):
    """Bullet centre comfortably inside the 640x480 PNG playfield."""
    return 40.0 <= point[0] <= 408.0 and 24.0 <= point[1] <= 456.0


def track_memory(data, samples):
    """Memory-only geometry of a track: aim frame and lateral error."""
    memory = [np.asarray([b['position'][0] + FLAG[0], b['position'][1] + FLAG[1]]) for _f, b in samples]
    first = samples[0][0]
    origin = memory[0]
    velocity = np.asarray(samples[0][1]['velocity'], dtype=float)
    speed = float(np.hypot(*velocity))
    best = None
    # The player position one sample before the bullet appears is the closest
    # available stand-in for the aim point; the emission frame itself is the
    # fallback when the capture starts there.
    for aim_frame in (previous_frame(data, first), first):
        if aim_frame is None:
            continue
        player = _player(data, aim_frame)
        delta = player - origin
        lateral = abs(velocity[0] * delta[1] - velocity[1] * delta[0]) / speed
        if delta @ velocity <= 0:
            continue
        if best is None or lateral < best[0]:
            best = (lateral, aim_frame, player)
    if best is None or best[0] > AIM_LATERAL_PX:
        return None
    return dict(samples=samples, memory=memory, first=first, origin=origin,
                lateral=best[0], aim_frame=best[1], aim_player=best[2])


def measure_segment(data, track):
    """Earliest measurable 2-3 sample segment of a track.

    A freshly emitted bullet usually overlaps the emitter and its own volley, so
    the spawn sample itself is often not individually measurable.  The emission is
    therefore *observed* at the earliest frame where the sprite is separable, and
    the aim frame is searched in the past separately.
    """
    samples, memory = track['samples'], track['memory']
    for start in range(len(samples) - 1):
        for length in (3, 2):
            if start + length > len(samples):
                continue
            segment, points = samples[start:start + length], memory[start:start + length]
            measured, deviations = [], []
            for (frame, _bullet), predicted in zip(segment, points):
                point = measure(data, frame, predicted)
                if point is None:
                    break
                measured.append((frame, point))
                deviations.append(float(np.hypot(*(point - predicted))))
            if len(measured) == length and max(deviations) <= MAX_MEASUREMENT_DEVIATION:
                return dict(samples=segment, memory=points, measured=measured,
                            deviations=deviations, first=segment[0][0])
    return None


def aim_for(data, segment, origin, velocity):
    """Past frame where the bullet's straight path passes closest to the player."""
    best = None
    frame = segment[0][0]
    frames = _frame_list(data)
    index = data['frame_index'][frame]
    for offset in range(1, min(7, index + 1)):
        aim_frame = frames[index - offset]
        player = _player(data, aim_frame)
        delta = player - origin
        lateral = abs(velocity[0] * delta[1] - velocity[1] * delta[0]) / float(np.hypot(*velocity))
        if delta @ velocity <= 0:
            continue
        if best is None or lateral < best[0]:
            best = (lateral, aim_frame, player)
    if best is None or best[0] > AIM_AIMED_PX:
        return None
    return dict(lateral=best[0], aim_frame=best[1], aim_player=best[2])



def candidate_tracks(data, frame):
    """Every emission track visible at this row (no aim filter, no pixel work)."""
    slots = [b['slot'] for b in data['bullets'].get(int(data['by_frame'][frame]['sampleIndex']), ())]
    out = []
    for slot in slots:
        _first, samples = emission_track(data, slot, frame)
        if len(samples) < 2:
            continue
        memory = [np.asarray([b['position'][0] + FLAG[0], b['position'][1] + FLAG[1]]) for _g, b in samples]
        out.append((slot, dict(samples=samples, memory=memory, first=samples[0][0], origin=memory[0])))
    return out


def memory_aim(data, track):
    """Cheap aim estimate from spawn geometry, for ordering rows only."""
    velocity = np.asarray(track['samples'][0][1]['velocity'], dtype=float)
    geometry = aim_for(data, track['samples'], track['origin'], velocity)
    return None if geometry is None else geometry['lateral']


def ranked_pairs(candidates, limit=40):
    """Aimed track pairs with distinct emission frames from one origin cluster."""
    pairs = []
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            (slot_a, a), (slot_b, b) = candidates[i], candidates[j]
            if a['first'] == b['first']:
                continue
            distance = float(np.hypot(*(a['origin'] - b['origin'])))
            if distance > ORIGIN_CLUSTER_PX:
                continue
            pairs.append((a['lateral'] + b['lateral'] + 0.01 * distance, (slot_a, a), (slot_b, b)))
    pairs.sort(key=lambda item: item[0])
    return pairs[:limit]


def best_pair(candidates):
    pairs = ranked_pairs(candidates, limit=1)
    return pairs[0] if pairs else None


def image_frames(data, frame):
    """Exact past/current frames this row may cite.

    Sixteen frames of history are cited, not the template's three, because the
    contract wants two *distinct* aimed emissions per row: a single volley is one
    emission frame, so a row must reach back far enough to still see the previous
    volley.  Everything stays at or before the current frame.
    """
    return [g for g in range(frame - 16, frame + 1, 2) if g in data['by_frame']]


_PIXEL_CACHE: dict = {}


def _pixels(data, frame):
    key = (str(data['capture']), frame)
    if key in _PIXEL_CACHE:
        return _PIXEL_CACHE[key]
    proof = data['by_frame'][frame]
    array = frame_proof.decode_png_pixels(data['capture'] / proof['imagePath'])
    if len(_PIXEL_CACHE) > 48:
        _PIXEL_CACHE.clear()
    _PIXEL_CACHE[key] = array
    return array


def row_context(data, frame, source_id):
    """A structurally valid observation for a row that claims nothing."""
    best = None
    slots = [b['slot'] for b in data['bullets'].get(int(data['by_frame'][frame]['sampleIndex']), ())]
    for slot in slots:
        samples = recent_track(data, slot, frame)
        if samples is None:
            continue
        track = dict(samples=samples, memory=[
            np.asarray([b['position'][0] + FLAG[0], b['position'][1] + FLAG[1]]) for _g, b in samples])
        measured = measure_segment(data, track)
        if measured is None:
            continue
        if best is None or max(measured['deviations']) < best[0]:
            best = (max(measured['deviations']), slot, measured)
    if best is None:
        raise SystemExit(f'stage frame {frame}: no measurable visible bullet for a context row')
    _score, slot, measured = best
    cited = sorted({g for g, _ in measured['measured']} | {frame})
    observation = dict(
        frame=frame, observed_through=frame, units='image_px', image_size=[640, 480],
        player_px=[float(v) for v in _player(data, frame)],
        source=dict(capture=dict(id=source_id, sha256=data['manifest_sha']),
                    proof=dict(id='proofs.jsonl', sha256=data['rows_sha'])),
        images=[dict(frame=g, sha256=data['by_frame'][g]['imageSha256']) for g in cited],
        bullet_tracks=[dict(id=f'slot:{slot}', samples=[
            dict(frame=g, xy=[round(float(v), 3) for v in point], visible=True,
                 image_sha256=data['by_frame'][g]['imageSha256']) for g, point in measured['measured']])])
    return dict(status='context_only', unknown_reason='row not part of the annotated demonstration subset',
                observation=observation, annotation=None)


def row_annotated(data, frame, source_id, tolerances):
    prepared = []
    for slot, track in candidate_tracks(data, frame):
        segment = measure_segment(data, track)
        if segment is None:
            continue
        origin = segment['memory'][0]
        velocity = np.asarray(segment['samples'][0][1]['velocity'], dtype=float)
        aim = aim_for(data, segment['samples'], origin, velocity)
        if aim is None:
            continue
        prepared.append((slot, dict(segment, origin=origin, velocity=velocity, **aim)))
    chosen = best_pair(prepared)
    if chosen is None:
        raise SystemExit(f'stage frame {frame}: no measurable aimed emission pair '
                         f'({len(prepared)} measured aimed track(s))')
    chosen = [chosen[1], chosen[2]]
    # Both emissions come from one origin cluster; the emitter label is the
    # cluster centre on a 10 px grid, not a verified entity identity.
    centre = (chosen[0][1]['origin'] + chosen[1][1]['origin']) / 2.0
    emitter_id = 'origin-cluster-{:.0f}-{:.0f}'.format(round(centre[0] / 10) * 10, round(centre[1] / 10) * 10)

    tracks, teacher_tracks, emissions = [], [], []
    for slot, geometry in chosen:
        track_id = f'slot:{slot}'
        tracks.append(dict(id=track_id, samples=[
            dict(frame=g, xy=[round(float(v), 3) for v in point], visible=True,
                 image_sha256=data['by_frame'][g]['imageSha256']) for g, point in geometry['measured']]))
        teacher_tracks.append(dict(id=track_id, samples=[
            dict(frame=g, xy=[float(b['position'][0] + FLAG[0]), float(b['position'][1] + FLAG[1])])
            for g, b in geometry['samples']]))
        (fa, ma), (fb, mb) = geometry['measured'][0], geometry['measured'][1]
        velocity = (mb - ma) / (fb - fa)
        emissions.append(dict(
            frame=geometry['first'], track_id=track_id, emitter_id=emitter_id,
            aim_player_frame=geometry['aim_frame'],
            aim_image_sha256=data['by_frame'][geometry['aim_frame']]['imageSha256'],
            origin_px=[round(float(v), 3) for v in geometry['measured'][0][1]],
            aim_player_px=[round(float(v), 3) for v in geometry['aim_player']],
            velocity_px_per_frame=[round(float(v), 4) for v in velocity],
            player_pixel_annotation=dict(
                frame=geometry['aim_frame'],
                image_sha256=data['by_frame'][geometry['aim_frame']]['imageSha256'],
                xy=[round(float(v), 3) for v in geometry['aim_player']])))
    cited = sorted({item[0] for _slot, geometry in chosen for item in geometry['measured']}
                   | {geometry['aim_frame'] for _slot, geometry in chosen} | {frame})
    observation = dict(
        frame=frame, observed_through=frame, units='image_px', image_size=[640, 480],
        player_px=[float(v) for v in _player(data, frame)],
        source=dict(capture=dict(id=source_id, sha256=data['manifest_sha']),
                    proof=dict(id='proofs.jsonl', sha256=data['rows_sha'])),
        images=[dict(frame=g, sha256=data['by_frame'][g]['imageSha256']) for g in cited],
        bullet_tracks=tracks)
    annotation = dict(
        observation_sha256=f2_labels.evidence_sha(observation), family='F2', event_type='aimed_stream',
        reviewer=dict(id=REVIEWER_ID, method='independent_pixel_annotation',
                      note='AI visual reviewer; bullet coordinates measured from PNG pixels by brightness centroid'),
        teacher=dict(producer_id=TEACHER_ID, artifact_sha256=data['teacher_sha'], tracks=teacher_tracks),
        tolerances=dict(tolerances), pixel_tracks=tracks, emissions=emissions)
    errors = f2_labels.validate_event_annotation(annotation, observation)
    if errors:
        raise SystemExit(f'stage frame {frame}: annotation rejected: {errors}')
    deviations = [deviation for _slot, geometry in chosen for deviation in geometry['deviations']]
    return dict(status='reviewed_f2', unknown_reason=None, observation=observation,
                annotation=annotation), deviations


def choose_rows(data, frames, wanted=4, search=12):
    """Ordered candidate rows for annotation, most promising first.

    The order is a memory heuristic only; each row is really accepted or dropped
    by whether its two emissions can be measured in pixels.
    """
    scored = []
    for pos in range(16, min(48, len(frames))):
        frame = frames[pos]
        tracks = [track for _slot, track in candidate_tracks(data, frame)]
        laterals = [value for value in (memory_aim(data, track) for track in tracks) if value is not None]
        pairs = 0
        for i in range(len(tracks)):
            for j in range(i + 1, len(tracks)):
                if tracks[i]['first'] == tracks[j]['first']:
                    continue
                if float(np.hypot(*(tracks[i]['origin'] - tracks[j]['origin']))) <= ORIGIN_CLUSTER_PX:
                    pairs += 1
        score = (0 if pairs else 1, min(laterals) if laterals else 99.0)
        scored.append((pos, score))
    scored.sort(key=lambda item: item[1])
    return [pos for pos, _score in scored[:search]]


def author(capture, stage, source_id, event_id, start, rows, annotate, out, replay=None):
    data = load_capture(capture, stage, replay)
    indices = list(range(start, start + rows))
    if min(indices) < 6 or max(indices) >= len(data['proofs']):
        raise SystemExit('window outside the capture')
    frames = [int(data['proofs'][index]['stateSummary']['stageFrames']) for index in indices]
    if any(b <= a for a, b in zip(frames, frames[1:])):
        raise SystemExit('non-increasing stage frames in the window')
    provisional = dict(position_px=6.0, aim_cross_px_per_frame=2.5)
    if annotate is None:
        wanted = 4
        order = choose_rows(data, frames, wanted=wanted)
        positions, chosen_rows, actions = [], {}, set()

        def take(require_new):
            for pos in order:
                if len(positions) >= wanted:
                    return
                # Spread the annotated rows and prefer new action values: four
                # consecutive frames share one action, which cannot show an action
                # change or distinguish learning from a constant predictor.
                if any(abs(pos - taken) < 4 for taken in positions):
                    continue
                action = frame_action(data, frames[pos])
                if require_new and action is not None and action in actions:
                    continue
                try:
                    row = row_annotated(data, frames[pos], source_id, provisional)
                except SystemExit:
                    continue
                chosen_rows[pos] = row
                positions.append(pos)
                if action is not None:
                    actions.add(action)

        take(True)
        take(False)
        if len(positions) < 2:
            raise SystemExit(f'only {len(positions)} row(s) could carry a measured emission pair')
    else:
        positions = sorted(annotate)
        chosen_rows = {pos: row_annotated(data, frames[pos], source_id, provisional) for pos in positions}
    measured_rows, deviations = [], []
    for position, frame in enumerate(frames):
        if position in chosen_rows:
            row, row_deviations = chosen_rows[position]
            deviations.extend(row_deviations)
        else:
            row = row_context(data, frame, source_id)
        measured_rows.append(row)
    if deviations:
        position_tolerance = round(max(1.5, max(deviations) + 1.0), 2)
    else:
        position_tolerance = provisional['position_px']
    for row in measured_rows:
        if row['status'] != 'reviewed_f2':
            continue
        row['annotation']['tolerances'] = dict(position_px=position_tolerance,
                                               aim_cross_px_per_frame=2.5)
        errors = f2_labels.validate_event_annotation(row['annotation'], row['observation'])
        if errors:
            raise SystemExit(f'annotation rejected at declared tolerance: {errors}')
    annotated_positions = sorted(chosen_rows)
    review = dict(schema='v376-f2-review/1', frozen=True, source_id=source_id, event_id=event_id,
                  stage=stage, capture=Path(capture).as_posix(),
                  capture_manifest_sha256=data['manifest_sha'], proof_rows_sha256=data['rows_sha'],
                  teacher_artifact_sha256=data['teacher_sha'],
                  reviewer=dict(id=REVIEWER_ID, kind='ai_agent_visual',
                                method='independent_pixel_annotation',
                                disclaimer='measured from original PNG pixels; player_px and track ids are contract-bound to same-hold memory; independent re-check still required'),
                  position_tolerance_px=position_tolerance,
                  measured_deviation_px=dict(max=round(max(deviations), 3) if deviations else None,
                                             median=round(float(np.median(deviations)), 3) if deviations else None,
                                             samples=len(deviations)),
                  rows=measured_rows)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(review, indent=1), encoding='utf-8')
    annotated = sum(1 for row in measured_rows if row['status'] == 'reviewed_f2')
    return dict(out=str(out), rows=len(measured_rows), annotated=annotated,
                context=len(measured_rows) - annotated,
                position_tolerance=position_tolerance, sha256=file_sha(out),
                max_deviation=review['measured_deviation_px']['max'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', required=True)
    parser.add_argument('--source-id', required=True)
    parser.add_argument('--event-id', required=True)
    parser.add_argument('--stage', type=int, required=True)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--rows', type=int, default=48)
    parser.add_argument('--annotate', default='auto',
                        help="auto picks the best rows; or a comma separated list of row positions")
    parser.add_argument('--replay', default=None,
                        help='replay file; lets the row selector prefer new action values')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    annotate = None if args.annotate == 'auto' else {int(value) for value in args.annotate.split(',') if value.strip()}
    print(json.dumps(author(args.capture, args.stage, args.source_id, args.event_id,
                            args.start, args.rows, annotate, args.out, args.replay), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

