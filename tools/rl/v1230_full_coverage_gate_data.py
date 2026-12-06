"""Keep all actual teacher labels and add independently replayed safe winning states."""
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

OUT = Path('.tmp_v1230_full_coverage_gate_data_20261130')
DATA = Path('.tmp_v1221_current_student_terminal_data_20261130')
ANCHORS = Path('.tmp_v1228_successful_reference_anchors_20261130')

def main():
    OUT.mkdir(exist_ok=False)
    shutil.copy2(__file__, OUT / 'runner_source.py')
    deadline = time.monotonic() + 2700
    while not all((p / 'manifest.json').exists() for p in (DATA, ANCHORS)):
        if time.monotonic() > deadline:
            raise TimeoutError('actual native576 datasets required')
        time.sleep(5)
    meta = json.loads((DATA / 'manifest.json').read_text())
    anchors = json.loads((ANCHORS / 'manifest.json').read_text())
    assert sha256(DATA / 'gate.npz') == meta['gate_sha256']
    assert sha256(ANCHORS / 'anchors.npz') == anchors['anchors_sha256']
    with np.load(DATA / 'gate.npz', allow_pickle=False) as data:
        x = data['features'].copy()
        y = data['intervene'].copy()
    with np.load(ANCHORS / 'anchors.npz', allow_pickle=False) as data:
        extra = data['features'].copy()
    assert extra.shape[1] == x.shape[1] == 576
    np.savez_compressed(OUT / 'gate.npz', features=np.r_[x, extra], intervene=np.r_[y, np.zeros(len(extra), np.float32)])
    save_json(OUT / 'manifest.json', {**meta, 'rows': len(x)+len(extra), 'gate_sha256': sha256(OUT / 'gate.npz'),
        'additional_safe_winning_rows': len(extra), 'additional_safe_winning_sources': len(anchors['sources']),
        'teacher_actions_location': str(DATA / 'teacher_actions.npz'),
        'source_data_manifest_sha256': sha256(DATA / 'manifest.json'), 'anchor_manifest_sha256': sha256(ANCHORS / 'manifest.json'),
        'scope': '11true teachers +4current-student DAgger + original96-safe winning anchors, actual576; no dev/final data'})
    print('full coverage intervention data', len(x)+len(extra), int(y.sum()), flush=True)

if __name__ == '__main__':
    main()
