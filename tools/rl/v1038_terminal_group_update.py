"""Use actual within-seed full-clear differences to learn a restricted 6B actor."""

import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.nn import functional as F
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import Recipe, save_json
from tools.rl.v912_normal_campaign import cleared, summary
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v1005_phase_policy import export_phase
from tools.rl.v1038_terminal_linear_policy import TerminalLinearPolicy
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv


def main():
    out = Path('.tmp_v1038_terminal_group_update_20261130')
    out.mkdir(exist_ok=False)
    for name in ('v1038_terminal_linear_policy.py', 'v1038_terminal_group_update.py', 'v1005_phase_policy.py', 'v985_fast_campaign.py'):
        shutil.copy2(Path(__file__).with_name(name), out / name)
    source = Path('.tmp_v1029_terminal_group_collection_20261130')
    groups = json.loads((source / 'results.json').read_text())
    parent = Path(groups['plan']['checkpoint'])
    identity = sha256(parent)
    assert identity == groups['plan']['checkpoint_sha256']
    binary = Path('/root/v1004_native_phase_20261130/build/th08-sim')
    assert sha256(binary) == groups['plan']['binary_sha256']
    torch.set_num_threads(1)
    torch.manual_seed(1038)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = TerminalLinearPolicy(parent, identity)
    export_phase(model, out / 'initial.ts')
    original_state = {key: value.detach().clone() for key, value in model.state_dict().items() if key.startswith('base.')}
    model.cuda()
    parts = []
    counts = []
    maximum_logp = 0.
    actor_exact = 0
    for group in groups['groups']:
        outcomes = group['outcomes']
        assert len(outcomes) == 4
        for item in group['trajectories']:
            folder = Path(item['source'])
            row = json.loads((folder / 'episode.json').read_text())
            assert sha256(folder / 'trajectory.npz') == row['trajectory_sha256'] == item['trajectory_sha256']
            assert row['checkpoint_sha256'] == identity and row['warm_prefix'] is None
            assert row['normal_cleared'] == bool(item['outcome']) == cleared(row['final_native_status'], row['visited_stages'])
            assert row['end'] != 'frame_cap' and row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
            assert row['sample_from_stage'] == 7 and row['sampling_temperature'] == .1
            with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
                part = {key: data[key].copy() for key in ('features', 'action', 'log_prob', 'stochastic', 'stage')}
            mask = part['stochastic'].astype(bool)
            assert np.array_equal(mask, (part['stage'] == 7) & (part['features'][:, 8] > .5))
            # Whole-campaign native success is the sole objective. The other
            # three independent action samples supply a seed-specific baseline.
            advantage = item['outcome'] - (sum(outcomes) - item['outcome']) / 3.
            x = part['features'][mask].copy()
            actions = part['action'][mask].copy()
            logp = part['log_prob'][mask].copy()
            with torch.no_grad():
                for start in range(0, len(x), 1024):
                    chunk = torch.from_numpy(x[start:start + 1024]).float().cuda()
                    logits, _ = model(chunk)
                    expected, _ = model.base(chunk)
                    assert torch.equal(logits, expected)
                    actual = Categorical(logits=logits / .1).log_prob(torch.from_numpy(actions[start:start + len(chunk)]).long().cuda()).cpu().numpy()
                    maximum_logp = max(maximum_logp, float(np.max(np.abs(actual - logp[start:start + len(chunk)]))))
                    actor_exact += len(chunk)
            parts.append((x, actions, logp, np.full(len(x), advantage, np.float32), np.full(len(x), item['outcome'], np.float32)))
            counts.append({'seed': row['seed'], 'repeat': item['repeat'], 'outcome': item['outcome'],
                           'advantage': advantage, 'stochastic_decisions': len(x), 'record_sha256': sha256(folder / 'episode.json')})
    assert maximum_logp < .0002, maximum_logp
    arrays = [np.concatenate([part[i] for part in parts]) for i in range(5)]
    del parts
    x, actions, old, advantage, target = [torch.from_numpy(array).cuda() for array in arrays]
    del arrays
    x = x.float()
    actions = actions.long()
    mixed = advantage != 0
    assert mixed.any() and groups['mixed_groups'] >= 2
    advantage[mixed] = advantage[mixed] / advantage[mixed].std().clamp_min(1e-6)
    with torch.no_grad():
        prior = torch.cat([(model.base(chunk)[0] / .1).softmax(-1) for chunk in x.split(1024)])
    plan = {'source_result_sha256': sha256(source / 'results.json'), 'parent_checkpoint_sha256': identity,
            'binary_sha256': sha256(binary), 'data': counts, 'initial_actor_exact_rows': actor_exact,
            'maximum_initial_logp_error': maximum_logp, 'temperature': .1, 'objective': 'native full Normal clear1/failure0, gamma1',
            'advantage': 'outcome minus mean of other3 outcomes on identical game seed; zero for all-win/all-fail groups',
            'actor': '9 bounded global risk/motion/persistence/Bomb/shoot coefficients; gated strictly to ALIVE 6B',
            'actor_learning_rate': .00005, 'critic_learning_rate': .0006, 'raw_parameter_bound': .01,
            'ppo_clip': .1, 'anchor_kl_coefficient': .1, 'epoch_kl_stop': .002,
            'scope': 'new restricted policy and paired terminal learning; original full trajectories immutable; no final evidence'}
    save_json(out / 'plan.json', plan)
    optimizer = torch.optim.AdamW([{'params': [model.weights], 'lr': .00005},
                                  {'params': model.critic.parameters(), 'lr': .0006}], weight_decay=.001)
    stats = []
    before = time.perf_counter()
    for epoch in range(3):
        epoch_kls = []
        for index in torch.randperm(len(x)).split(512):
            index = index.cuda()
            logits, values = model(x[index])
            distribution = Categorical(logits=logits / .1)
            ratio = (distribution.log_prob(actions[index]) - old[index]).exp()
            active = mixed[index]
            policy = -torch.minimum(ratio[active] * advantage[index][active], ratio[active].clamp(.9, 1.1) * advantage[index][active]).mean() if active.any() else logits.sum() * 0.
            anchor = F.kl_div((logits / .1).log_softmax(-1), prior[index], reduction='batchmean')
            value = F.mse_loss(values, target[index])
            loss = policy + .5 * value + .1 * anchor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([model.weights, *model.critic.parameters()], .5)
            optimizer.step()
            with torch.no_grad():
                model.weights.clamp_(-.01, .01)
                log_ratio = distribution.log_prob(actions[index]) - old[index]
                kl = float((log_ratio.exp() - 1 - log_ratio).mean())
            epoch_kls.append(kl)
            stats.append((float(policy.detach()), float(value.detach()), float(anchor.detach()), kl))
        if np.mean(epoch_kls) > .002:
            break
    torch.cuda.synchronize()
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    assert all(torch.equal(value, state[key]) for key, value in original_state.items())
    assert torch.any(state['weights'] != 0)
    cpu = TerminalLinearPolicy(parent, identity)
    cpu.load_state_dict(state)
    checkpoint = out / 'policy.ts'
    export_phase(cpu, checkpoint)
    torch.save({'model': state, 'optimizer': optimizer.state_dict(), 'rng': torch.random.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state(), 'plan_sha256': sha256(out / 'plan.json')}, out / 'optimizer.pt')
    record = {'checkpoint_sha256': sha256(checkpoint), 'optimizer_steps': len(stats), 'states': len(x),
              'mixed_states': int(mixed.sum()), 'mean_losses': np.mean(stats, axis=0).tolist(),
              'coefficients': (state['weights'].tanh() * state['scales']).tolist(), 'frozen_base_equal': True,
              'update_seconds': time.perf_counter() - before}
    save_json(out / 'update.json', record)
    print('terminal paired update', record, flush=True)
    del model, optimizer, cpu, x, actions, old, advantage, target, prior
    torch.cuda.empty_cache()
    development = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
    recipe = Recipe(horizon=16, margin=4., aim=.04, target_y=368., bomb_margin=-2.)
    rows = []
    for start in range(0, len(development), 8):
        rows.extend(batch_campaigns(binary, '/root/v400-data/game', out / 'development', development[start:start + 8],
                                    checkpoint, recipe, env_class=PhaseLogicEnv))
        save_json(out / 'progress.json', {'summary': summary(rows)})
    save_json(out / 'results.json', {'plan': plan, 'update': record, 'episodes': rows, 'development': summary(rows), 'goal_complete': False})
    print('terminal paired development', summary(rows), flush=True)


if __name__ == '__main__':
    main()
