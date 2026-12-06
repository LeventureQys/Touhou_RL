"""Fit the next real-data gate with verified winning features and bounded native batches."""
import argparse
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl import v1307_cached_winning_refilter as refilter
from tools.rl import v1298_campaign_preservation_gate as merge
from tools.rl import v1323_bounded_campaign_gate_training as training
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    values = SimpleNamespace(
        body=Path('.tmp_v1319_incremental48_body_training_20261201/raw_policy.ts'),
        data=Path('.tmp_v1294_gradient_data_stream_20261201/panel-48'),
        cache=Path('.tmp_v1297_winning_campaign_disagreements_20261201'),
        out=args.out,
    )
    code = refilter.main(values)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    if code:
        return code
    merge.main(SimpleNamespace(data=values.data, winning=args.out, body=values.body,
                               out=args.gate_data, gate_out=None))
    save_json(args.out / 'next_stage_plan.json', {
        'actual_audited_body_sha256': sha256(values.body),
        'fixed_gradient_dataset_sha256': sha256(values.data / 'manifest.json'),
        'gate_data': str(args.gate_data), 'gate_output': str(args.gate_out),
        'trainer': 'tools/rl/v1323_bounded_campaign_gate_training.py',
        'trainer_sha256': sha256(ROOT / 'tools/rl/v1323_bounded_campaign_gate_training.py'),
        'native_maximum_batch': 8, 'no_dev_or_final_gradient_labels': True,
        'scope': 'verified full48 training-side data and known-winning current-state cache; no future queries during student inference',
    })
    training.main(SimpleNamespace(data=args.gate_data, body=values.body,
                                  out=args.gate_out, kind='campaign'))
    save_json(args.out / 'next_stage_exit.json', {'exit_code': 0, 'goal_complete': False})
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gate-data', type=Path, required=True)
    parser.add_argument('--gate-out', type=Path, required=True)
    args = parser.parse_args()
    try:
        sys.exit(main(args))
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
