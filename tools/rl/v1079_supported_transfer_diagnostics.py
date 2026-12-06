"""Separate repaired training paths from behavior changes on other roots."""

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
    out = Path('.tmp_v1079_supported_transfer_diagnostics_20261130')
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out/'runner_source.py')
    source = Path('.tmp_v1068_supported_teacher_20261130')
    result = json.loads((source/'results.json').read_text())
    cases = []
    keys = ('features', 'action', 'mask', 'frame', 'stage', 'native_deaths_delta', 'native_bombs_spent', 'native_stage_change', 'reward')
    for row in result['episodes']:
        folder = source/'training'/f"campaign-{row['seed']}"
        assert sha256(folder/'trajectory.npz') == row['trajectory_sha256']
        meta = json.loads((Path(row['warm_prefix']['folder'])/'metadata.json').read_text())
        old_folder = Path(meta['source'])
        old = json.loads((old_folder/'episode.json').read_text())
        assert sha256(old_folder/'trajectory.npz') == old['trajectory_sha256']
        start = meta['source_decisions']
        equal, first_change = {}, {}
        with np.load(old_folder/'trajectory.npz', allow_pickle=False) as reference, np.load(folder/'trajectory.npz', allow_pickle=False) as actual:
            for key in keys:
                a, b = reference[key][start:], actual[key]
                equal[key] = np.array_equal(a, b)
                if not equal[key]:
                    n = min(len(a), len(b))
                    changed = np.flatnonzero(np.any(a[:n] != b[:n], axis=1) if a.ndim == 2 else a[:n] != b[:n])
                    first_change[key] = int(changed[0]) if len(changed) else n
        cases.append({'seed': row['seed'], 'old_clear': old['normal_cleared'], 'new_clear': row['normal_cleared'],
                      'equal_arrays': equal, 'first_changed_suffix_row': first_change,
                      'native_final_equal': old['final_native_status'] == row['final_native_status']})
        print('transfer comparison', row['seed'], all(equal.values()), old['normal_cleared'], row['normal_cleared'], flush=True)
    save_json(out/'verification.json', {'checkpoint_sha256': result['checkpoint_sha256'], 'cases': cases,
              'unchanged_complete_suffixes': sum(all(row['equal_arrays'].values()) for row in cases),
              'repaired': [row['seed'] for row in cases if row['new_clear'] and not row['old_clear']],
              'regressed': [row['seed'] for row in cases if row['old_clear'] and not row['new_clear']],
              'scope': 'paired64 exposed training roots only; localized training repairs are not held-out generalization or acceptance'})


if __name__ == '__main__':
    main()
