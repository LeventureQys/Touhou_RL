"""Measure full teacher inputs impossible for movement-only logit corrections."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1063_terminal_teacher_training import REFERENCE
from touhou_rl.training_arena.logic import sha256


def main():
    out = Path('.tmp_v1084_teacher_representability_20261130')
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out/'runner_source.py')
    torch.set_num_threads(1)
    model = torch.jit.load(str(REFERENCE)).eval()
    plan_path = Path('.tmp_v1081_completed_teacher_training_20261130/plan.json')
    plan = json.loads(plan_path.read_text())
    cases, mismatches, unique = [], [], set()
    for record in plan['selected_macros']:
        root = Path(record['source'])
        states = json.loads((root/'states.json').read_text())['states']
        index = next(i for i, state in enumerate(states) if state['seed'] == record['seed'])
        folder = root/f"choice-{record['choice']}-group-{index//8}"/f"campaign-{record['seed']}"
        assert sha256(folder/'trajectory.npz') == record['trajectory_sha256']
        row = json.loads((folder/'episode.json').read_text())
        assert row['normal_cleared'] and row['forced_action_steps'] == 16
        with np.load(folder/'trajectory.npz', allow_pickle=False) as data:
            x = torch.from_numpy(data['features'][:16].copy())
            actions = data['action'][:16].copy()
        wrong = []
        with torch.inference_mode():
            for offset, (vector, action) in enumerate(zip(x, actions)):
                logits = model(vector)[0].unflatten(-1, (18, 4))
                movement, buttons = divmod(int(action), 4)
                immutable_buttons = int(logits[movement].argmax())
                gap = float(logits[movement].max()-logits[movement, buttons])
                key = (vector.numpy().tobytes(), int(action))
                unique.add(key)
                if immutable_buttons != buttons and gap > 1e-4:
                    wrong.append(offset)
                    mismatches.append({'seed': record['seed'], 'choice': record['choice'], 'offset': offset,
                                       'teacher_action': int(action), 'best_representable_buttons': immutable_buttons,
                                       'conditional_logit_gap': gap, 'player_state': int(vector[8:12].argmax())})
        cases.append({'seed': record['seed'], 'choice': record['choice'], 'trajectory_sha256': record['trajectory_sha256'],
                      'unrepresentable_full_input_rows': wrong})
    save_json(out/'verification.json', {'reference_sha256': sha256(REFERENCE), 'source_plan_sha256': sha256(plan_path),
              'selected_successful_macros': len(cases), 'full_input_rows': len(cases)*16, 'unique_observation_action_pairs': len(unique),
              'macros_with_unrepresentable_inputs': sum(bool(row['unrepresentable_full_input_rows']) for row in cases),
              'unrepresentable_rows': len(mismatches), 'cases': cases, 'mismatches': mismatches,
              'reason': 'adding one scalar to each movement adds the same scalar to all4 shoot/bomb alternatives and cannot change their conditional argmax',
              'scope': 'exact frozen logits on actual successful teacher traces; does not prove every winning policy or movement-only student impossible'})
    print('full teacher input representability', len(mismatches), '/', len(cases)*16,
          'rows unreachable by movement-only corrections; affected macros', sum(bool(row['unrepresentable_full_input_rows']) for row in cases), flush=True)


if __name__ == '__main__':
    main()
