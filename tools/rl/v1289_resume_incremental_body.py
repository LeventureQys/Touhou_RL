"""Resume the paused real-data action update in a fresh output directory."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl import v1277_incremental_campaign_body_training as training
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.control.mkdir(exist_ok=False)
    assert not args.out.exists(), 'Keep the paused output; resume in a new directory'
    manifest = json.loads((args.data / 'manifest.json').read_text())
    assert manifest['rows'] == 611319 and manifest['positive'] == 6969
    assert manifest['new_successful_sources'] == 16
    assert manifest['new_training_panel'] == list(range(36628, 36644))
    assert sha256(args.data / 'teacher_actions.npz') == manifest['teacher_actions_sha256']
    assert sha256(args.data / 'gate.npz') == manifest['gate_sha256']
    original = ROOT / 'tools/rl/v1277_incremental_campaign_body_training.py'
    shutil.copy2(__file__, args.control / Path(__file__).name)
    save_json(args.control / 'launch.json', {
        'resumed_by_explicit_user_goal_activation': True,
        'prior_pause': '.tmp_v1288_user_pause_20261201/pause_report.json',
        'data': str(args.data), 'data_manifest_sha256': sha256(args.data / 'manifest.json'),
        'out': str(args.out), 'training_source_sha256': sha256(original),
        'prior_optimizer_sha256': sha256(ROOT / '.tmp_v1264_wide_campaign_body_refinement_20261130/optimizer.pt'),
        'prior_steps': 18000, 'additional_steps': 8000, 'expected_final_steps': 26000,
        'scope': 'actual saved Adam continuation on verified training-only data; old paused output unchanged; no dev/final labels',
    })
    training.OUT = args.out
    training.DATA = args.data
    training.main()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, default=Path('.tmp_v1276_incremental_campaign_teacher_data_20261130'))
    main(p.parse_args())
