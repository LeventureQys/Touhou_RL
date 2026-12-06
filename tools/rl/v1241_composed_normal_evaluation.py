"""Measure joint frozen neural policies from natural frame0, with no prefix reuse."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1240_composed_normal_policy import ComposedNormalPolicy
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.dual_horizon import DualHorizonEnv
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    for source in (Path(__file__), ROOT / 'tools/rl/v1240_composed_normal_policy.py'):
        shutil.copy2(source, args.out / source.name)
    actor = ComposedNormalPolicy(args.early, args.late).eval()
    assert actor.prefix_policy_sha256 == sha256(REFERENCE)
    checkpoint = args.out / 'policy.ts'
    jit = torch.jit.script(actor)
    jit.save(str(checkpoint))
    arrays = []
    with np.load('.tmp_v1230_full_coverage_gate_data_20261130/gate.npz', allow_pickle=False) as data:
        arrays.append(data['features'][::max(1, len(data['features'])//2048)].copy())
    with np.load('.tmp_v1193_full_gate_geometry_20261130/gate.npz', allow_pickle=False) as data:
        arrays.append(data['features'][::max(1, len(data['features'])//2048)].copy())
    rows = torch.from_numpy(np.concatenate(arrays))
    differences = 0
    with torch.no_grad():
        for x in rows.split(64):
            early, ev = actor.early(x)
            late, lv = actor.late(x)
            selected = torch.where((x[:,167]>.5).unsqueeze(-1), late, early)
            py, pyv = actor(x)
            ts, tsv = jit(x)
            assert torch.allclose(py, selected, atol=1e-5) and torch.allclose(py, ts, atol=1e-5)
            differences += int((selected.argmax(-1) != ts.argmax(-1)).sum())
    assert differences == 0
    save_json(args.out / 'preflight.json', {'early_sha256': sha256(args.early), 'late_sha256': sha256(args.late),
        'checkpoint_sha256': sha256(checkpoint), 'actual_feature_rows': len(rows), 'python_jit_selected_child_action_mismatches': 0,
        'additional_optimizer_steps': 0, 'all_child_parameters_frozen': True,
        'scope': 'frozen NN composition and current-input export check; no prefix reused in campaign evaluation'})
    manifest = json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text())
    seeds = manifest['training_roots']
    expected = sum(r['normal_cleared'] for r in manifest['reference_episodes'] if r['seed'] in seeds[:16])
    records = batch_campaigns(BINARY, '/root/v400-data/game', args.out/'training', seeds[:16], checkpoint, RECIPE, env_class=DualHorizonEnv)
    if summary(records)['normal_clears'] < expected:
        save_json(args.out/'results.json', {'first16_gate_passed': False, 'training_summary': summary(records),
            'reference_first16_clears': expected, 'goal_complete': False})
        return
    for start in range(16, len(seeds), 8):
        records.extend(batch_campaigns(BINARY, '/root/v400-data/game', args.out/'training', seeds[start:start+8], checkpoint, RECIPE, env_class=DualHorizonEnv))
        save_json(args.out/'progress.json', {'training_summary': summary(records)})
    assert len(records) == len({r['seed'] for r in records}) == 128
    training = {'episodes': records, 'summary': summary(records)}
    save_json(args.out/'training-results.json', training)
    development = None
    if training['summary']['normal_clears'] >= manifest['reference_training_summary']['normal_clears']:
        roots = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
        rows = []
        for start in range(0,32,8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',args.out/'development',roots[start:start+8],checkpoint,RECIPE,env_class=DualHorizonEnv))
            save_json(args.out/'development-progress.json', {'summary': summary(rows)})
        development = {'episodes': rows, 'summary': summary(rows)}
    save_json(args.out/'results.json', {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
        'training_summary': training['summary'], 'development': development, 'goal_complete': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--early',type=Path,default=Path('.tmp_v1192_learned_intervention_training_20261130/candidate-0/policy.ts'))
    parser.add_argument('--late',type=Path,default=Path('.tmp_v1226_diverse_terminal_gate_training_20261130/candidate-1/policy.ts'))
    parser.add_argument('--out',type=Path,default=Path('.tmp_v1241_composed_normal_evaluation_20261130'))
    main(parser.parse_args())
