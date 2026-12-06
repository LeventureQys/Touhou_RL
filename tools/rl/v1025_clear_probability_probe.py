"""Train on actual completed campaigns with sole terminal native clear reward."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import Recipe, save_json
from tools.rl.v912_normal_campaign import summary
from tools.rl.v942_stable_normal_ppo import update
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v1005_phase_policy import export_phase
from tools.rl.v1025_clear_probability_policy import ClearProbabilityPolicy
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv


def main(out):
    out.mkdir(exist_ok=False)
    for name in ('v1025_clear_probability_policy.py', 'v1025_clear_probability_probe.py',
                 'v942_stable_normal_ppo.py', 'v1005_phase_policy.py', 'v985_fast_campaign.py'):
        shutil.copy2(Path(__file__).with_name(name), out / name)
    parent = Path('.tmp_v1008_phase_feature_training_20261130/masked')
    source = Path('.tmp_v1012_masked_continuation_20261130/sample-1')
    foundation = Path('.tmp_v989_diverse_normal_ppo_20261130/initial.ts')
    binary = Path('/root/v1004_native_phase_20261130/build/th08-sim')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    snapshot = torch.load(parent / 'optimizer.pt', map_location='cpu', weights_only=True)
    anchor = torch.jit.load(str(parent / 'policy.ts'), map_location='cuda').eval()
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)
    model = ClearProbabilityPolicy(foundation, False)
    model.load_state_dict(snapshot['model'])
    model.reset_probability_head()
    export_phase(model, out / 'initial.ts')
    model.cuda()
    optimizer = torch.optim.AdamW([
        {'params': list(model.context.parameters()) + list(model.adjustment.parameters()), 'lr': .0001},
        {'params': model.critic.parameters(), 'lr': .0006}], weight_decay=.001)
    optimizer.load_state_dict(snapshot['optimizer'])
    # Critic now has a new target scale; actor momentum is retained, critic momentum reset.
    for parameter in model.critic.parameters():
        optimizer.state.pop(parameter, None)
    folders = [source / f'campaign-{seed}' for seed in range(34000, 34016)]
    records = []
    verified = 0
    maximum_logp = 0.
    for folder in folders:
        row = json.loads((folder / 'episode.json').read_text())
        assert row['checkpoint_sha256'] == sha256(parent / 'policy.ts')
        assert row['mode'] == 'sample' and row['warm_prefix'] is None and row['end'] != 'frame_cap'
        assert row['trajectory_sha256'] == sha256(folder / 'trajectory.npz')
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
            part = {key: data[key].copy() for key in ('features', 'action', 'stochastic', 'log_prob')}
            for start in range(0, len(part['features']), 1024):
                end = start + 1024
                x = torch.from_numpy(part['features'][start:end]).float().cuda()
                with torch.no_grad():
                    logits, values = model(x)
                    expected, _ = anchor(x)
                    assert torch.equal(logits, expected)
                    assert torch.all(values == .5)
                    actions = torch.from_numpy(part['action'][start:end]).long().cuda()
                    logp = torch.distributions.Categorical(logits=logits / .1).log_prob(actions).cpu().numpy()
                mask = part['stochastic'][start:end].astype(bool)
                if mask.any():
                    maximum_logp = max(maximum_logp, float(np.max(np.abs(logp[mask] - part['log_prob'][start:end][mask]))))
                verified += len(x)
        records.append({'seed': row['seed'], 'folder': str(folder), 'trajectory_sha256': row['trajectory_sha256'],
                        'normal_cleared': row['normal_cleared']})
    assert maximum_logp < .0001
    plan = {'parent': str(parent), 'parent_checkpoint_sha256': sha256(parent / 'policy.ts'),
            'parent_optimizer_sha256': sha256(parent / 'optimizer.pt'), 'foundation_sha256': sha256(foundation),
            'binary_sha256': sha256(binary), 'data': records, 'reward_objective': 'full_clear_probability',
            'gamma': 1., 'gae_lambda': 1., 'terminal_reward': {'native_full_normal_clear': 1., 'otherwise': 0.},
            'temperature': .1, 'anchor': 'frozen retained 26/32 policy',
            'critic': 'sigmoid probability; final layer reset to predict .5; critic momentum reset',
            'actor': 'same retained weights and resumed momentum; learning rate unchanged',
            'initial_actor_exact_on_actual_rows': verified, 'maximum_source_logp_error': maximum_logp,
            'scope': 'same real on-policy batch; new objective plus critic scale and anchor, not a one-factor comparison; development only'}
    save_json(out / 'plan.json', plan)
    torch.random.set_rng_state(snapshot['rng'])
    torch.cuda.set_rng_state(snapshot['cuda_rng'])
    before = time.perf_counter()
    metrics = update(model, optimizer, folders, .1, gae_lambda=1., anchor_policy=anchor,
                     reward_objective='full_clear_probability')
    torch.cuda.synchronize()
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    assert all(torch.equal(value, state[key]) for key, value in snapshot['model'].items() if key.startswith('base.'))
    cpu = ClearProbabilityPolicy(foundation, False)
    cpu.load_state_dict(state)
    checkpoint = out / 'policy.ts'
    export_phase(cpu, checkpoint)
    torch.save({'model': state, 'optimizer': optimizer.state_dict(), 'rng': torch.random.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state(), 'plan_sha256': sha256(out / 'plan.json')}, out / 'optimizer.pt')
    record = {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint), 'update': metrics,
              'update_seconds': time.perf_counter() - before, 'frozen_base_equal': True,
              'actor_changed': any(not torch.equal(value, snapshot['model'][key]) for key, value in state.items() if key.startswith('adjustment.'))}
    assert record['actor_changed']
    save_json(out / 'update.json', record)
    print('pure clear probability trained', record, flush=True)
    del model, optimizer, cpu, anchor
    torch.cuda.empty_cache()
    development = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
    recipe = Recipe(horizon=16, margin=4., aim=.04, target_y=368., bomb_margin=-2.)
    rows = []
    for start in range(0, len(development), 8):
        rows.extend(batch_campaigns(binary, '/root/v400-data/game', out / 'development', development[start:start + 8],
                                    checkpoint, recipe, env_class=PhaseLogicEnv))
        save_json(out / 'progress.json', {'summary': summary(rows)})
    save_json(out / 'results.json', {'plan': plan, 'candidate': record, 'development': summary(rows), 'episodes': rows,
                                   'goal_complete': False})
    print('pure clear probability development', summary(rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
