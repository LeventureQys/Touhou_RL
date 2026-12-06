"""Constrain rescue probability on actual maximal-return Phi prefixes, without fabricated action fates."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1533_diverse_gate import WestGate
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

SOURCE = Path('.tmp_v1530_diverse_refinement_protocol_20261202/phase128')
DATA = Path('.tmp_v1532_diverse_measured_pairs_20261202')
RETENTION = Path('.tmp_v1536_winning_context_probe_20261202')


def main(args):
    torch.set_num_threads(1)
    torch.manual_seed(1537)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'source': str(SOURCE), 'measured_pairs': str(DATA), 'retention': str(RETENTION),
        'partial_label_derivation': 'actual Phi outcome1 plus maximum outcome1 implies West8-Phi<=0; no claim whether untested West8 is0 or1',
        'retention_loss': '-log(P_delta_minus1 + P_delta_zero), weight5, actual winning gradient prefixes only',
        'same_current_phase211_network_decoder_mean_scale_centres_and_frozen_Phi': True,
        'Adam_resume_initial_steps': 2000, 'new_updates_maximum': 4000, 'anchor_batch': 256,
        'training_only_stop_guard': 'all supported winning-prefix P_rescue<=.75; actual positive points trigger in at least2 gradient worlds',
        'no_selection_validation_or_development_labels_added': True, 'new_final_allocation': False})
    prior = json.loads((SOURCE / 'verification.json').read_text())
    feasibility = json.loads((RETENTION / 'verification.json').read_text())
    assert prior['checkpoint_sha256'] == feasibility['phase_source_checkpoint_sha256'] == sha256(SOURCE / 'policy.ts')
    assert sha256(RETENTION / 'phase_winning_support.npz') == feasibility['phase_cache_sha256']
    assert all(not x for x in feasibility['models']['phase128']['positive_collisions'].values())
    saved = torch.load(SOURCE / 'last.pt', map_location='cpu', weights_only=False)
    model = WestGate(use_phase=True).eval()
    model.centres = torch.empty_like(saved['model_state']['centres'])
    model.load_state_dict(saved['model_state'])
    frozen = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith('head.')}
    assert torch.equal(model.mean, torch.tensor(feasibility['mean'])) and torch.equal(model.scale, torch.tensor(feasibility['scale']))
    with np.load(DATA / 'measured_pairs.npz', allow_pickle=False) as z:
        features = torch.from_numpy(z['features'].copy())
        labels = torch.from_numpy(z['delta'].copy() + 1).long()
        seeds = z['seed'].copy()
        train = torch.from_numpy(z['gradient_allowed'].copy())
    with np.load(RETENTION / 'phase_winning_support.npz', allow_pickle=False) as z:
        anchors = torch.from_numpy(z['normalized_context'].copy())
    assert len(anchors) == feasibility['phase_supported_retention_rows'] > 0
    with torch.no_grad():
        prior_logits = torch.stack([model.reference(row[:522])[0] for row in features])
        encoded = model.normalized(features, prior_logits)
    optimizer = torch.optim.Adam(model.head.parameters(), lr=.001, weight_decay=.001)
    optimizer.load_state_dict(saved['optimizer_state'])
    assert all(int(v['step']) == 2000 for v in optimizer.state_dict()['state'].values())
    generator = torch.Generator().manual_seed(1537)
    weights = torch.tensor([4., 1., 1.])
    history, promotable, additional = [], False, 0
    for additional in range(1, 4001):
        batch = anchors[torch.randint(len(anchors), (256,), generator=generator)]
        optimizer.zero_grad(set_to_none=True)
        measured = nn.functional.cross_entropy(model.head(encoded[train]), labels[train], weight=weights)
        logits = model.head(batch)
        upper_bound = (torch.logsumexp(logits, -1) - torch.logsumexp(logits[:, :2], -1)).mean()
        loss = measured + 5. * upper_bound
        loss.backward()
        optimizer.step()
        if additional % 500 == 0:
            with torch.no_grad():
                anchor_max = float(model.head(anchors).softmax(-1)[:, 2].max())
                probability, distance, trigger = model.predict(features, prior_logits)
                positive = train & (labels == 2) & trigger
                positive_worlds = len(set(seeds[positive.numpy()]))
                promotable = anchor_max <= .75 and positive_worlds >= 2
            history.append({'additional_updates': additional, 'measured_actual_CE': float(measured.detach()),
                'maximal_return_upper_bound_loss': float(upper_bound.detach()),
                'winning_support_max_P_rescue': anchor_max, 'actual_positive_trigger_worlds': positive_worlds,
                'training_guard_passed': promotable})
            print('retention actual updates', history[-1], flush=True)
            if promotable:
                break
    model.eval()
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in frozen.items())
    exported = torch.jit.script(model)
    with torch.no_grad():
        for x in features:
            assert all(torch.equal(a, b) for a, b in zip(model(x), exported(x)))
    exported.save(str(args.out / 'policy.ts'))
    torch.save({'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(),
        'actual_additional_updates': additional, 'cumulative_actor_updates': 2000 + additional,
        'gradient_seeds': prior['gradient_roots'], 'retention_cache_sha256': feasibility['phase_cache_sha256']}, args.out / 'last.pt')
    reopened = torch.load(args.out / 'last.pt', map_location='cpu', weights_only=False)
    counters = [int(x['step']) for x in reopened['optimizer_state']['state'].values()]
    assert counters and all(x == 2000 + additional for x in counters)
    loaded = torch.jit.load(str(args.out / 'policy.ts')).eval()
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in model.state_dict().items())
    with torch.inference_mode():
        final_prob = loaded.head(anchors).softmax(-1)
        assert float(final_prob[:, 2].max()) == history[-1]['winning_support_max_P_rescue']
    save_json(args.out / 'verification.json', {'checkpoint_sha256': sha256(args.out / 'policy.ts'),
        'training_state_sha256': sha256(args.out / 'last.pt'), 'actual_supervised_updates': additional,
        'actual_additional_updates': additional, 'cumulative_actor_updates': 2000 + additional,
        'initial_actor_updates': 2000, 'all_Adam_steps': counters, 'actual_new_PPO_updates': 0,
        'mask_phase': False, 'gradient_roots': prior['gradient_roots'],
        'selection_roots_never_gradient': prior['selection_roots_never_gradient'], 'train_points': int(train.sum()),
        'source_sha256': sha256(__file__), 'class_source_sha256': sha256(Path('tools/rl/v1533_diverse_gate.py')),
        'source_proof_sha256': sha256(DATA / 'verification.json'), 'source_npz_sha256': sha256(DATA / 'measured_pairs.npz'),
        'retention_cache_sha256': feasibility['phase_cache_sha256'], 'retention_feasibility_sha256': sha256(RETENTION / 'verification.json'),
        'frozen_reference_and_all_non_head_buffers_equal': True, 'export_all_tensors_equal': True,
        'actual48_inputs_python_JIT_equal': True, 'retention_is_partial_return_upper_bound_not_fake_West_outcome': True,
        'history': history, 'training_guard_passed': promotable, 'new_final_allocation': False, 'goal_complete': False})
    print('retention constrained fitting complete', additional, 'training guard', promotable, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
