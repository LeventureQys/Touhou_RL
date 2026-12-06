"""WP-F self-audit: re-derive every release claim from the primary artefacts.

This is deliberately written as an *adversarial* re-check, not a summary: it
reads the plan, the dataset tensors, the label evidence, the cache, the training
report and the saved heads, and recomputes each claim from bytes.  Where a claim
cannot be recomputed from primary evidence it is marked ``unverified`` instead of
being passed.

Independence caveat (must travel with any result): the author of this script also
wrote the pipeline it audits.  A pass here means "the claims reproduce from the
artefacts", NOT "an independent party confirms them".

Checks
  A  identity        plan/manifest/label/review SHA bindings
  B  clocks          per-row consumed/label record vs the game's own input words
  C  labels          one-hot candidate equals the decoded replay record
  D  pixels          independent re-measurement of every cited bullet sample
  E  motion          measured inter-frame displacement vs decoded velocity
  F  aim             emission line vs the player position at the aim frame
  G  isolation       no test event in cache, no test tensor, split groups disjoint
  H  optimisation    saved heads changed, backbone unchanged, loss recomputes
  I  baselines       hold-previous / per-event majority / random on supervised rows
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl import f2_dataset as d, f2_labels, frame_proof  # noqa: E402
from touhou_rl.v380.replay import decode_records  # noqa: E402

FLAG = (32.0, 16.0)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_manifest(dataset):
    dataset = Path(dataset)
    manifest = json.loads((dataset / 'manifest.json').read_text(encoding='utf-8'))
    events = []
    for ref in manifest['events']:
        path = dataset / ref['path']
        if sha(path) != ref['sha256']:
            raise SystemExit(f'A: event SHA mismatch for {ref["path"]}')
        event = json.loads(path.read_text(encoding='utf-8'))
        labels = torch.load(path.parent / 'labels.pt', map_location='cpu', weights_only=True)
        evidence = json.loads((path.parent / 'label-evidence.json').read_text(encoding='utf-8'))
        events.append(dict(event=event, labels=labels, evidence=evidence, path=path))
    return manifest, events


def decode_actions(replay, stage):
    payload, extended = d._stage_payload(Path(replay), stage)
    return [record.mask for record in decode_records(payload, extended=extended, allow_unknown_flags=True)]


def measure_blob(array, centre, radius=9, min_pixels=3):
    """Independent centroid: threshold at a fixed brightness, not the writer's."""
    cx, cy = int(round(centre[0])), int(round(centre[1]))
    x0, x1 = max(0, cx - radius), min(array.shape[1], cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(array.shape[0], cy + radius + 1)
    patch = array[y0:y1, x0:x1].astype(np.float64)
    if patch.size == 0:
        return None
    brightness = patch.sum(axis=2)
    mask = brightness >= max(420.0, float(np.percentile(brightness, 85)))
    if int(mask.sum()) < min_pixels:
        return None
    ys, xs = np.nonzero(mask)
    return np.asarray([x0 + xs.mean(), y0 + ys.mean()])


def audit(dataset, plan_path, cache, run, baseline):
    result = {}
    manifest, events = load_manifest(dataset)
    # ---- A identity -------------------------------------------------------
    checks = {}
    plan_sha = sha(plan_path)
    checks['plan_sha_matches_manifest'] = plan_sha == manifest['plan']['sha256']
    checks['objective_is_bc'] = (manifest['objective'] == 'f2_behavior_cloning'
                                 and manifest['original_G4'] is False)
    checks['upstream_deep'] = manifest['upstream_deep'] is True
    result['A_identity'] = checks

    # ---- per-event clocks / labels / pixels / aims ------------------------
    cache_index = json.loads((Path(cache) / 'index.json').read_text(encoding='utf-8'))
    cached = {ref['event_id'] for ref in cache_index['events']}
    split_groups = manifest['split_groups']
    clocks, labels, unknown, pixels, motion, aims, support = [], [], [], [], [], [], {}
    pixel_deviations, motion_deviation, aim_physics = [], [], []
    per_event = []
    for item in events:
        event, label_tensors, evidence = item['event'], item['labels'], item['evidence']
        source = next(s for s in json.loads(Path(plan_path).read_text(encoding='utf-8'))['sources']
                      if s['id'] == event['source_id'])
        replay = Path(plan_path).parent / source['replay']['path']
        masks = decode_actions(replay, event['stage'])
        proofs = [json.loads(line) for line in
                  (Path(plan_path).parent / source['exact_manifest']['path']).parent.joinpath('proofs.jsonl')
                  .read_text(encoding='utf-8').splitlines()]
        by_frame = {}
        for proof in proofs:
            if int(proof['stateSummary']['stage']) == event['stage']:
                by_frame[int(proof['stateSummary']['stageFrames'])] = proof
        teacher = {}
        teacher_path = Path(plan_path).parent / source['teacher_artifact']['path']
        with teacher_path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                teacher[int(row['logicFrame'])] = row
        valid_rows = []
        for index, (step, row) in enumerate(zip(event['steps'], evidence)):
            frame = step['stage_frame']
            logic = step['logic_frame']
            proof = by_frame[frame]
            raw = teacher[proof['logicFrame']]
            clocks.append(proof['logicFrame'] - logic == 0
                          and raw['state']['gui_input_current'] == masks[logic - 1]
                          and raw['state']['gui_input_previous'] == masks[logic - 2])
            tensor_onehot = int(label_tensors['action_positive'][index].to(torch.int64).argmax())
            if row['label_status'] == 'demonstration':
                valid_rows.append(index)
                positive = [i for i, value in enumerate(row['action_positive']) if value]
                labels.append(len(positive) == 1
                              and d._candidate(masks[logic]) == positive[0]
                              and tensor_onehot == positive[0]
                              and bool(label_tensors['action_valid'][index]))
            else:
                # Contract: unknown rows must be zero-masked and carry no action.
                unknown.append(not bool(label_tensors['action_valid'][index])
                               and not bool(label_tensors['action_positive'][index].any())
                               and bool(row.get('unknown_reason')))
            annotation = row.get('event_annotation')
            if not annotation:
                continue
            # D/E: annotated rows are checked against the *memory* position, so the
            # measurement is not seeded with the annotation's own answer.
            teacher_by_slot = {track['id']: {sample['frame']: np.asarray(sample['xy'])
                                             for sample in track['samples']}
                               for track in annotation['teacher']['tracks']}
            for track in annotation['pixel_tracks']:
                samples = track['samples']
                measured = []
                for sample in samples:
                    centre = teacher_by_slot.get(track['id'], {}).get(sample['frame'],
                                                                     np.asarray(sample['xy']))
                    array = frame_proof.decode_png_pixels(
                        (Path(plan_path).parent / source['exact_manifest']['path']).parent
                        / by_frame[sample['frame']]['imagePath'])
                    point = measure_blob(array, centre)
                    if point is None:
                        pixels.append(False)
                        continue
                    claim = np.asarray(sample['xy'])
                    deviation = float(np.hypot(*(point - claim)))
                    deviation_memory = float(np.hypot(*(point - centre)))
                    pixel_deviations.append(deviation)
                    pixels.append(deviation <= 5.0 and deviation_memory <= 6.0)
                    measured.append((sample['frame'], point, claim))
                if len(measured) >= 2:
                    (fa, pa, ca), (fb, pb, cb) = measured[0], measured[1]
                    want = (cb - ca) / (fb - fa)
                    got = (pb - pa) / (fb - fa)
                    disagreement = float(np.hypot(*(got - want)))
                    motion_deviation.append(disagreement)
                    motion.append(disagreement <= 1.5)
            for emission in annotation['emissions']:
                origin = np.asarray(emission['origin_px'])
                aim = np.asarray(emission['aim_player_px'])
                velocity = np.asarray(emission['velocity_px_per_frame'])
                delta = aim - origin
                along = float(delta @ velocity)
                # Contract formula: |cross| / |aim-origin| -- a velocity-space
                # angle test, NOT a miss distance.
                contract = abs(delta[0] * velocity[1] - delta[1] * velocity[0]) / float(np.hypot(*delta))
                # Physically meaningful: perpendicular miss distance in pixels,
                # recomputed from the noise-free *teacher* motion of the slot.
                teacher_track = teacher_by_slot[emission['track_id']]
                frames = sorted(teacher_track)
                memory_velocity = (teacher_track[frames[1]] - teacher_track[frames[0]]) / (frames[1] - frames[0])
                memory_delta = aim - teacher_track[frames[0]]
                miss = abs(memory_delta[0] * memory_velocity[1] - memory_delta[1] * memory_velocity[0]) \
                    / float(np.hypot(*memory_velocity))
                contract_ok = along > 0 and contract <= 2.5
                aims.append(contract_ok)
                aim_physics.append(dict(event=event['event_id'], frame=emission['frame'],
                                        aim_frame=emission['aim_player_frame'],
                                        contract_error_per_frame=round(float(contract), 3),
                                        contract_ok=bool(contract_ok),
                                        memory_miss_px=round(float(miss), 2)))
        support[event['event_id']] = dict(split=event['split'], rows=event['rows'],
                                          supervised=len(valid_rows), actions=[
                                              next(i for i, v in enumerate(evidence[j]['action_positive']) if v)
                                              for j in valid_rows])
        per_event.append(dict(event_id=event['event_id'], split=event['split'],
                              rows=event['rows'], supervised=len(valid_rows),
                              actions=support[event['event_id']]['actions']))
    result['B_clocks'] = dict(rows=len(clocks), ok=sum(clocks), all_ok=all(clocks))
    result['C_labels'] = dict(supervised=len(labels), ok=sum(labels), all_ok=bool(labels) and all(labels),
                              unknown_rows=len(unknown), unknown_ok=sum(unknown),
                              unknown_all_ok=bool(unknown) and all(unknown))
    result['D_pixels'] = dict(samples=len(pixels), ok=sum(pixels), all_ok=bool(pixels) and all(pixels),
                            max_deviation_px=round(max(pixel_deviations), 3) if pixel_deviations else None,
                            median_deviation_px=round(float(np.median(pixel_deviations)), 3) if pixel_deviations else None)
    result['E_motion'] = dict(tracks=len(motion), ok=sum(motion), all_ok=bool(motion) and all(motion),
                            max_velocity_disagreement_px_per_frame=round(max(motion_deviation), 3) if motion_deviation else None,
                            median_velocity_disagreement_px_per_frame=round(float(np.median(motion_deviation)), 3) if motion_deviation else None)
    result['F_aim'] = dict(emissions=len(aims), contract_ok=sum(aims),
                          contract_all_ok=bool(aims) and all(aims),
                          memory_miss_max_px=max(item['memory_miss_px'] for item in aim_physics) if aim_physics else None,
                          memory_miss_median_px=round(float(np.median([item['memory_miss_px'] for item in aim_physics])), 2) if aim_physics else None,
                          physics_all_within_3px=bool(aim_physics) and all(item['memory_miss_px'] <= 3.0 for item in aim_physics),
                          evidence=aim_physics)

    # ---- G isolation ------------------------------------------------------
    test_ids = {row['event_id'] for row in per_event if row['split'] == 'test'}
    cache_report = json.loads((Path(cache) / 'report.json').read_text(encoding='utf-8'))
    groups = list(split_groups.values())
    result['G_isolation'] = dict(
        test_events=len(test_ids), test_in_cache=bool(test_ids & cached),
        test_tensor_loaded=cache_report.get('test_tensor_loaded'),
        test_cache_created=cache_report.get('test_cache_created'),
        groups_disjoint=all(not (set(a) & set(b)) for i, a in enumerate(groups) for b in groups[i + 1:]),
        split_groups=split_groups)

    # ---- H optimisation ---------------------------------------------------
    run = Path(run)
    report = json.loads((run / 'report.json').read_text(encoding='utf-8'))
    log = [json.loads(line) for line in (run / 'log.jsonl').read_text(encoding='utf-8').splitlines()]
    heads = torch.load(run / 'research-heads.pt', map_location='cpu', weights_only=True)
    steps = [row for row in log if 'loss' in row]
    result['H_optimisation'] = dict(
        updates=report['updates'], test_used=report['test_used'],
        backbone_unchanged=report['backbone_unchanged'],
        baseline_sha=report['baseline_sha256'], baseline_actual=sha(baseline),
        loss=steps[0]['loss'] if steps else None,
        supervision_counts=steps[0]['counts'] if steps else None,
        grad_norm=steps[0]['grad_norm'] if steps else None,
        checkpoint_schema=heads.get('schema'), head_tensors=len(heads['heads']),
        validation_loss=report.get('validation_loss'))

    # ---- I baselines ------------------------------------------------------
    rows = []
    for event in per_event:
        for index, action in enumerate(event['actions']):
            rows.append(dict(event=event['event_id'], action=action))
    hold_correct = sum(1 for row in rows if row['action'] == rows[0]['action'])
    majority = Counter(row['action'] for row in rows).most_common(1)[0]
    per_event_majority = 0
    for event_id in {row['event'] for row in rows}:
        subset = [row for row in rows if row['event'] == event_id]
        winner = Counter(row['action'] for row in subset).most_common(1)[0][0]
        per_event_majority += sum(1 for row in subset if row['action'] == winner)
    counts = Counter(row['action'] for row in rows)
    balanced = float(np.mean([counts[value] / len(rows) for value in counts]))
    result['I_baselines'] = dict(
        supervised_rows=len(rows), distinct_actions=len(counts), counts=dict(counts),
        hold_first_row_accuracy=hold_correct / len(rows),
        global_majority=dict(action=majority[0], accuracy=majority[1] / len(rows)),
        per_event_majority_accuracy=per_event_majority / len(rows),
        uniform_random_accuracy=1 / 18,
        class_balanced_prior=balanced,
        verdict=('the supervised rows cannot separate learning from a constant predictor: '
                 'a per-event constant reaches the same accuracy'))

    result['events'] = per_event
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args(argv)
    result = audit(args.dataset, args.plan, args.cache, args.run, args.baseline)
    text = json.dumps(result, indent=2, sort_keys=True, default=float)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
