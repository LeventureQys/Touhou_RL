"""Compare actual cold development episodes without producing training labels."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEEDS = list(range(35000, 35008)) + list(range(35100, 35124))
PANELS = {
    'retained_phi': '.tmp_v1008_phase_feature_training_20261130/masked/development',
    'preserved_terminal_point5': '.tmp_v1260_paired_preserved_terminal_gate_20261130/development',
    'preserved_terminal_point95': '.tmp_v1279_preserved_threshold_development_20261130/development',
    'paired_campaign': '.tmp_v1260_paired_campaign_gate_20261130/development',
    'relative_terminal': '.tmp_v1285_relative_terminal_gate_20261130/development',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_panel(folder):
    rows = []
    for seed in SEEDS:
        path = ROOT / folder / f'campaign-{seed}' / 'episode.json'
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        assert data['seed'] == seed
        if data['normal_cleared']:
            assert data['visited_stages'] == [0, 1, 2, 4, 5, 7]
        rows.append({'seed': seed, 'normal_cleared': data['normal_cleared'],
                     'end': data['end'], 'frames': data['frames'], 'deaths': data['deaths'],
                     'source': path.relative_to(ROOT).as_posix(), 'sha256': digest(path)})
    return rows


def main(args):
    args.out.mkdir(exist_ok=False)
    panels = {name: read_panel(folder) for name, folder in PANELS.items()}
    baseline = {r['seed']: r for r in panels['retained_phi']}
    assert set(baseline) == set(SEEDS)
    comparisons = {}
    for name, rows in panels.items():
        available = {r['seed']: r for r in rows}
        comparisons[name] = {
            'completed': len(rows), 'normal_clears': sum(r['normal_cleared'] for r in rows),
            'failed_roots': [r['seed'] for r in rows if not r['normal_cleared']],
            'rescued_phi_failures': [s for s, r in available.items() if r['normal_cleared'] and not baseline[s]['normal_cleared']],
            'lost_phi_wins': [s for s, r in available.items() if not r['normal_cleared'] and baseline[s]['normal_cleared']],
            'missing_roots': [s for s in SEEDS if s not in available],
            'same_outcome_and_frame_as_phi': sum(r['normal_cleared'] == baseline[r['seed']]['normal_cleared'] and r['frames'] == baseline[r['seed']]['frames'] for r in rows),
        }
    result = {'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'comparisons': comparisons, 'episodes': panels,
              'scope': 'read-only comparison of completed exposed cold development episodes; no training arrays or labels exported; incomplete panels explicitly partial; not a substitute for independent NN-action audits',
              'goal_complete': False}
    (args.out / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(comparisons, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
