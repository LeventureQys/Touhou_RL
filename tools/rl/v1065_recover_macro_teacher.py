"""Recover a failed boot's teacher group in a new path; preserve all old data."""

import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256
import tools.rl.v1060_macro_branch_teacher as teacher


def main():
    source = teacher.OUT
    out = Path('.tmp_v1065_macro_teacher_recovery_20261130')
    out.mkdir(exist_ok=False)
    for relative in ('tools/rl/v1065_recover_macro_teacher.py', 'tools/rl/v1060_macro_branch_teacher.py',
                     'tools/rl/v985_fast_campaign.py', 'touhou_rl/training_arena/logic.py'):
        target = out/'sources'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
    states = json.loads(Path('.tmp_v1058_terminal_branch_teacher_20261130/states.json').read_text())['states']
    paths = {i: source/f'choice-{i}.json' for i in range(36) if (source/f'choice-{i}.json').exists()}
    missing = sorted(set(range(36))-set(paths))
    save_json(out/'plan.json', {'old_completed_choices': sorted(paths), 'missing': missing,
              'old_terminal_exit_code': 1, 'failure': 'idle startup DEBUG threads2 before RESET',
              'recovery': 'new private run paths, same controller/actions/native binary; idle bounded wait, thread1 still required',
              'old_data_preserved': True, 'scope': 'training teacher only'})
    teacher.OUT = out
    for choice in missing:
        teacher.collect((choice, states))
        paths[choice] = out/f'choice-{choice}.json'
    labels = []
    records = {i: json.loads(path.read_text()) for i, path in paths.items()}
    for state in states:
        scores = [int(next(row for row in records[i]['episodes'] if row['seed'] == state['seed'])['normal_cleared']) for i in range(36)]
        labels.append({'seed': state['seed'], 'scores': scores, 'mixed': 0 < sum(scores) < 36,
                       'winning_choices': [i for i, score in enumerate(scores) if score]})
    save_json(out/'results.json', {'labels': labels, 'teacher_trials': 288, 'teacher_successes': sum(sum(r['scores']) for r in labels),
              'mixed_states': sum(r['mixed'] for r in labels),
              'choice_sources': {str(i): {'path': str(path), 'sha256': sha256(path)} for i, path in paths.items()},
              'scope': 'complete full-ending macro teacher labels assembled from35 preserved groups and new missing-group recovery; no student or acceptance score',
              'goal_complete': False})
    print('macro recovery complete', sum(sum(r['scores']) for r in labels), 'mixed', sum(r['mixed'] for r in labels), flush=True)


if __name__ == '__main__':
    main()
