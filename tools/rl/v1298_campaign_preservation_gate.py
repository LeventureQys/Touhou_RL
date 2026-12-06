"""Merge complete-win action preferences, then optionally train a frozen-body gate."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def observed_key(values):
    physical = np.r_[values[:6], values[8:18], values[20:576]].clip(-4, 4).astype(np.float32)
    physical[physical == 0] = 0
    clocks = np.round(values[394:490].reshape(4, 24)[:, 5:8] * 3600).astype(np.int32) % 256
    return hashlib.sha256(physical.tobytes() + clocks.tobytes()).digest()


def relative(values):
    return (values - values.max()).clamp(-16, 0) / 8


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    save_json(args.out / 'waiting_plan.json', {'raw_data': str(args.data), 'winning_coverage': str(args.winning),
        'body': str(args.body), 'body_sha256': sha256(args.body),
        'policy': 'prefer an actually completed Phi win when all observable gate inputs and both expert relative outputs are identical; preserve raw action records',
        'scope': 'complete known-winning training-path action preference, not short safety labels or heldout acceptance'})
    deadline = time.monotonic() + 21600
    while not (args.winning / 'manifest.json').exists():
        if time.monotonic() > deadline:
            raise TimeoutError('full actual winning-state coverage not ready')
        time.sleep(10)
    meta = json.loads((args.data / 'manifest.json').read_text())
    wins = json.loads((args.winning / 'manifest.json').read_text())
    assert sha256(args.data / 'gate.npz') == meta['gate_sha256']
    assert sha256(args.winning / 'anchors.npz') == wins['anchors_sha256']
    assert wins['body_sha256'] == sha256(args.body) and wins['all_body_disagreements_included']
    assert len(wins['sources']) == 123 and wins['all_peeks_zero_advance']
    with np.load(args.data / 'gate.npz', allow_pickle=False) as d:
        x, labels = d['features'].copy(), d['intervene'].copy()
    with np.load(args.winning / 'anchors.npz', allow_pickle=False) as d:
        anchors = d['features'].copy()
    positive = np.flatnonzero(labels > .5)
    lookup = {}
    for i in positive:
        lookup.setdefault(observed_key(x[i]), []).append(int(i))
    body = torch.jit.load(str(args.body)).eval()
    assert body.input_features == 576
    retired, pairs = set(), []
    with torch.no_grad():
        for j, values in enumerate(anchors):
            for i in lookup.get(observed_key(values), []):
                one, two = torch.from_numpy(x[i]), torch.from_numpy(values)
                p1, p2 = body.base(one[:522])[0], body.base(two[:522])[0]
                b1, b2 = body(one)[0], body(two)[0]
                same = torch.equal(relative(p1), relative(p2)) and torch.equal(relative(b1), relative(b2))
                pairs.append({'raw_positive_row': i, 'winning_anchor_row': j, 'all_gate_observable_inputs_equal': same,
                    'prior_relative_max_difference': float((relative(p1)-relative(p2)).abs().max()),
                    'proposal_relative_max_difference': float((relative(b1)-relative(b2)).abs().max())})
                if same:
                    retired.add(i)
    adjusted = labels.copy()
    if retired:
        adjusted[np.asarray(sorted(retired), np.int64)] = 0
    np.savez_compressed(args.out / 'gate.npz', features=np.r_[x, anchors],
                        intervene=np.r_[adjusted, np.zeros(len(anchors), np.float32)])
    # Keep actual teacher-action records byte-identical and distinct from gate preferences.
    assert sha256(args.data / 'teacher_actions.npz') == meta['teacher_actions_sha256']
    shutil.copy2(args.data / 'teacher_actions.npz', args.out / 'teacher_actions.npz')
    assert sha256(args.out / 'teacher_actions.npz') == meta['teacher_actions_sha256']
    save_json(args.out / 'label_resolution.json', {'raw_manifest_sha256': sha256(args.data / 'manifest.json'),
        'pairs': pairs, 'raw_positive_rows_retired_for_known_winning_observable_pairs': sorted(retired),
        'raw_teacher_action_file_unchanged': True, 'raw_teacher_positive_rows': int(labels.sum()),
        'scope': 'explicit deterministic gate preference under contradictory observable labels; no hidden-state equivalence or altered actual teacher actions'})
    save_json(args.out / 'manifest.json', {**meta, 'rows': len(x)+len(anchors),
        'gate_sha256': sha256(args.out / 'gate.npz'), 'positive': int(adjusted.sum()),
        'raw_teacher_positive': int(labels.sum()), 'teacher_actions_dataset_source': str(args.data),
        'winning_preservation_rows': len(anchors), 'winning_preservation_offset': len(x),
        'all_original_winning_active_states_examined': wins['all_winning_active_states_examined'],
        'body_sha256': sha256(args.body), 'source_manifest_sha256': sha256(args.data / 'manifest.json'),
        'winning_manifest_sha256': sha256(args.winning / 'manifest.json'),
        'label_resolution_sha256': sha256(args.out / 'label_resolution.json'),
        'scope': 'all current-body disagreements/near ties across all active4B/5/6B states on123 full-winning training routes; known-win preservation, not96safety or cold acceptance'})
    print('full campaign preservation labels ready', len(x)+len(anchors), 'rows;', int(adjusted.sum()),
          'gate positives;', len(retired), 'explicit label resolutions', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('.tmp_v1276_incremental_campaign_teacher_data_20261130'))
    p.add_argument('--winning', type=Path, default=Path('.tmp_v1297_winning_campaign_disagreements_20261201'))
    p.add_argument('--body', type=Path, default=Path('.tmp_v1290_incremental_body_training_20261201/raw_policy.ts'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--gate-out', type=Path)
    args = p.parse_args()
    main(args)
    if args.gate_out is not None:
        command = [sys.executable, '-u', 'tools/rl/v1260_expert_aware_gate_training.py', '--data', str(args.out),
                   '--body', str(args.body), '--out', str(args.gate_out), '--kind', 'campaign']
        result = subprocess.run(command, check=False)
        save_json(args.out / 'gate_run_exit.json', {'command': command, 'exit_code': result.returncode,
                                                  'goal_complete': False})
        sys.exit(result.returncode)
