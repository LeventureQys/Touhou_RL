"""Locate exact CPU/CUDA support differences before any retained-PPO update."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1320_sparse_binary_policy import SparseBinaryCampaignPolicy
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

SOURCE = Path('.tmp_v1325_preserved_binary_sampling_20261201')
SEED = Path('.tmp_v1305_selected_preservation_gate_20261201/policy.ts')


def describe(model, values, at, action):
    with torch.inference_mode():
        logits, value = model(values)
        p, q, relative, score = model.components(values)
        if values.dim() == 1:
            p, q, score, logits = p.unsqueeze(0), q.unsqueeze(0), score.unsqueeze(0), logits.unsqueeze(0)
            at = 0
        pa, qa = p[at].topk(2).values, q[at].topk(2).values
        return {'reference_action': int(p[at].argmax()), 'proposed_action': int(q[at].argmax()),
            'prior_top_gap': float(pa[0] - pa[1]), 'proposal_top_gap': float(qa[0] - qa[1]),
            'gate_score': float(score[at]), 'action_log_probability': float(logits[at].log_softmax(-1)[action]),
            'greedy_action': int(logits[at].argmax())}


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    initial = torch.jit.load(str(SOURCE / 'initial.ts')).eval()
    actor = SparseBinaryCampaignPolicy(SEED, binary_temperature=1.).eval()
    actor.load_state_dict(initial.state_dict())
    actor.cuda()
    checked, sampled, out_of_support, probability_failures, maximum = 0, 0, 0, 0, 0.
    first = None
    counts = []
    for seed in range(36716, 36732):
        folder = SOURCE / 'sample' / f'campaign-{seed}'
        row = json.loads((folder / 'episode.json').read_text())
        assert sha256(folder / 'trajectory.npz') == row['trajectory_sha256']
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
            x, actions = data['features'].copy(), data['action'].copy()
            mask, old = data['stochastic'].astype(bool), data['log_prob'].copy()
            frames = data['frame'].copy()
        support_count = error_count = 0
        with torch.inference_mode():
            for begin in range(0, len(x), 512):
                values = torch.from_numpy(x[begin:begin + 512]).cuda()
                logits, value = actor(values)
                selected = torch.from_numpy(actions[begin:begin + 512]).long().cuda()
                active = torch.from_numpy(mask[begin:begin + 512]).cuda()
                logp = logits.log_softmax(-1).gather(-1, selected[:, None]).squeeze(-1)
                error = (logp - torch.from_numpy(old[begin:begin + 512]).cuda()).abs()
                bad = active & (logp < -1e8)
                failed = active & (error >= 1e-4)
                support_count += int(bad.sum())
                error_count += int(failed.sum())
                if bool(active.any()):
                    maximum = max(maximum, float(error[active].max()))
                    sampled += int(active.sum())
                if first is None and bool(failed.any()):
                    i = int(torch.nonzero(failed).flatten()[0])
                    first = {'seed': seed, 'source_index': begin + i, 'actual_frame_before_action': int(frames[begin + i]) - 2,
                        'source_record_sha256': sha256(folder / 'episode.json'), 'recorded_action': int(actions[begin + i]),
                        'recorded_log_probability': float(old[begin + i]),
                        'cuda512': describe(actor, values, i, int(actions[begin + i])),
                        'cuda_scalar': describe(actor, values[i], 0, int(actions[begin + i])),
                        'cpu1_512': describe(initial, values.cpu(), i, int(actions[begin + i])),
                        'cpu1_scalar': describe(initial, values[i].cpu(), 0, int(actions[begin + i]))}
                checked += len(values)
        counts.append({'seed': seed, 'out_of_support_sampled_actions': support_count, 'probability_failures': error_count})
        out_of_support += support_count
        probability_failures += error_count
    assert first is not None
    index, seed, action = first['source_index'], first['seed'], first['recorded_action']
    start = 36716 if seed < 36724 else 36724
    group, position = [], None
    for other in range(start, start + 8):
        folder = SOURCE / 'sample' / f'campaign-{other}'
        row = json.loads((folder / 'episode.json').read_text())
        if index >= row['decisions']:
            continue
        if other == seed:
            position = len(group)
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
            group.append(data['features'][index].copy())
    assert position is not None
    torch.set_num_threads(2)
    first['exact_cpu2_source_cohort'] = describe(initial, torch.from_numpy(np.stack(group)), position, action)
    assert abs(first['exact_cpu2_source_cohort']['action_log_probability'] - first['recorded_log_probability']) < 1e-4
    save_json(args.out / 'verification.json', {
        'initial_checkpoint_sha256': sha256(SOURCE / 'initial.ts'), 'actual_decisions': checked,
        'actual_sampled_probabilities': sampled, 'cuda_out_of_support_sampled_actions': out_of_support,
        'cuda_probability_failures_at_original_threshold': probability_failures,
        'maximum_cuda_error': maximum, 'episodes': counts, 'first_counterexample': first,
        'actual_optimizer_steps': 0,
        'scope': 'unchanged actual source data and model, no SGD; compare frozen expert support and gate arithmetic across exact source cohorts and CUDA, original1e-4 unchanged',
    })
    print('support diagnostic complete', out_of_support, 'out-of-support actions;', probability_failures,
          'probability failures;', first['seed'], first['source_index'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
