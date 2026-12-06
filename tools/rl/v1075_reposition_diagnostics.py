"""Inspect genuine pre-hit movement opportunities outside the ALIVE gate."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main():
    out = Path('.tmp_v1075_reposition_diagnostics_20261130')
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out/'runner_source.py')
    source = Path('.tmp_v1057_diverse_prefix_collection_20261130')
    manifest = json.loads((source/'manifest.json').read_text())
    rows = []
    for row in manifest['reference_episodes']:
        if row['normal_cleared']:
            continue
        path = source/'reference'/f"campaign-{row['seed']}"/'trajectory.npz'
        assert sha256(path) == row['trajectory_sha256']
        with np.load(path, allow_pickle=False) as data:
            x = data['features']
            hit = (x[:, 8] > .5) & np.r_[x[1:, 10] > .5, row['final_state']['player_state'] == 2]
            events = np.flatnonzero((data['native_deaths_delta'] > 0) & (data['stage'] == 7))
            hits = np.flatnonzero(hit & (data['stage'] == 7) & (np.arange(len(x)) <= events[-1]))
            onset = int(hits[-1])
            start = max(0, onset-64)
            states = x[start:onset+1, 8:12].argmax(-1)
            alive_before = next((i for i, state in enumerate(states[::-1]) if state != 0), len(states))
            rows.append({'seed': row['seed'], 'last_hit_row': onset, 'trajectory_sha256': row['trajectory_sha256'],
                         'prior128f_player_state_counts': np.bincount(states, minlength=4).tolist(),
                         'alive_streak_before_hit_frames': 2*alive_before})
    native = Path('/root/v1004_native_phase_20261130/source/src')
    cpp = (native/'Player.cpp').read_text(errors='replace').splitlines()
    hpp = (native/'Player.hpp').read_text(errors='replace').splitlines()
    snippets = {'state_enum': '\n'.join(hpp[85:93]), 'movement_gate': '\n'.join(cpp[1075:1090]),
                'respawn_invulnerability': '\n'.join(cpp[1424:1458])}
    save_json(out/'verification.json', {'cases': rows, 'failures': len(rows),
              'with_invulnerability_in_prior128f': sum(row['prior128f_player_state_counts'][3] > 0 for row in rows),
              'alive_window_shorter64f': sum(row['alive_streak_before_hit_frames'] < 64 for row in rows),
              'native_source_sha256': {name: sha256(native/name) for name in ('Player.cpp', 'Player.hpp')},
              'native_source_snippets': snippets,
              'scope': 'actual source and recorded failure-state diagnosis; invulnerable3 can move, spawning1/dying2 cannot; no causal rescue or success-rate claim'})
    print('pre-hit states', len(rows), 'invulnerability cases', sum(row['prior128f_player_state_counts'][3] > 0 for row in rows),
          'short alive windows', sum(row['alive_streak_before_hit_frames'] < 64 for row in rows), flush=True)


if __name__ == '__main__':
    main()
