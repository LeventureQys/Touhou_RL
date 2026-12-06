"""Test the learned long-teacher head without a narrow support guard."""

import json
from pathlib import Path
import shutil
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v1063_terminal_teacher_training import BINARY, REFERENCE, RECIPE
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv

OUT = Path('.tmp_v1078_raw_teacher_control_20261130')
SOURCE = Path('.tmp_v1074_long_teacher_training_20261130')


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    for relative in ('tools/rl/v1078_raw_teacher_control.py', 'tools/rl/v985_fast_campaign.py',
                     'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/phase_logic.py'):
        target = OUT/'sources'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
    save_json(OUT/'waiting_plan.json', {'source': str(SOURCE), 'objective': 'test whether the trained minimal-margin head transfers without memorizing narrow teacher neighborhoods',
              'scope': 'all64 training roots, then full online32 development only if at least reference37/64; no final allocation'})
    started = time.monotonic()
    checkpoint = SOURCE/'raw_policy.ts'
    while not checkpoint.exists() or not (SOURCE/'update.json').exists():
        if time.monotonic()-started > 14400:
            raise TimeoutError('real completed teacher training checkpoint not available in4hours')
        print('raw teacher control waiting for actual completed3000step update', flush=True)
        time.sleep(30)
    update = json.loads((SOURCE/'update.json').read_text())
    assert update['optimizer_steps'] == 3000 and sha256(checkpoint) == update['raw_checkpoint_sha256']
    model = torch.jit.load(str(checkpoint)).eval()
    assert not model.use_support and model.prefix_policy_sha256 == sha256(REFERENCE)
    reference = torch.jit.load(str(REFERENCE)).state_dict()
    assert all(torch.equal(value, model.base.state_dict()[key]) for key, value in reference.items())
    save_json(OUT/'plan.json', {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
              'update_sha256': sha256(SOURCE/'update.json'), 'binary_sha256': sha256(BINARY),
              'guard': False, 'frozen_base_equal': True, 'scope': 'same actual learned weights as supported arms; current-observation inference only'})
    manifest = json.loads(Path('.tmp_v1057_diverse_prefix_collection_20261130/manifest.json').read_text())
    assert manifest['usable'] and len(manifest['prefixes']) == 64
    prefixes = {s['seed']: (Path(s['folder']), REFERENCE) for s in manifest['prefixes']}
    rows = []
    for start in range(0, 64, 8):
        rows.extend(batch_campaigns(BINARY, '/root/v400-data/game', OUT/'training', manifest['training_roots'][start:start+8], checkpoint,
                                    RECIPE, env_class=PhaseLogicEnv, warm_prefixes=prefixes))
        save_json(OUT/'training-progress.json', {'summary': summary(rows)})
    training = {'episodes': rows, 'summary': summary(rows)}
    save_json(OUT/'training-results.json', {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
              'episodes': rows, 'summary': summary(rows), 'scope': 'training roots, not held-out acceptance'})
    development = None
    if training['summary']['normal_clears'] >= manifest['reference_training_summary']['normal_clears']:
        seeds = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
        rows = []
        for start in range(0, 32, 8):
            rows.extend(batch_campaigns(BINARY, '/root/v400-data/game', OUT/'development', seeds[start:start+8], checkpoint,
                                        RECIPE, env_class=PhaseLogicEnv))
            save_json(OUT/'development-progress.json', {'summary': summary(rows)})
        development = {'episodes': rows, 'summary': summary(rows)}
    save_json(OUT/'results.json', {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
              'training': training, 'development': development, 'goal_complete': False,
              'next': 'independent full online audit and fresh freeze before any final64; raw development score alone cannot complete the goal'})


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--source', type=Path, default=SOURCE)
    args = parser.parse_args()
    OUT = args.out
    SOURCE = args.source
    main()
