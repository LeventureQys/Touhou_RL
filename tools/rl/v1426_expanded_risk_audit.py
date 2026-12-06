"""Audit broad risk training against actual128-game futures and all37 branches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1415_calibrated_lastlife_policy import CalibratedLastLifePolicy
from tools.rl.v1416_lastlife_risk_training import INITIAL, OLD
from tools.rl.v1425_expanded_lastlife_training import START, OBSERVED
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v912_normal_campaign import cleared
from touhou_rl.training_arena.logic import sha256


def check_query(q):
    torch.set_num_threads(1)
    path = Path(q['verification'])
    assert sha256(path) == q['verification_sha256']
    proof = json.loads(path.read_text())
    assert proof['original576_equal'] and proof['parent_hash_unchanged']
    assert len(proof['cases']) == 37 and len(proof['independent_cases']) == 2
    assert all(c['all576_equal'] and c['native_final_equal'] for c in proof['independent_cases'])
    assert all(c['muted'] for c in proof['parent_audio'])
    assert sha256(path.parent / 'trace.npz') == proof['trace_sha256']
    source = Path(proof['source'])
    row = json.loads((source / 'episode.json').read_text())
    assert sha256(source / 'episode.json') == proof['source_record_sha256']
    assert row['natural_start'] and row['mode'] == 'student' and row['warm_prefix'] is None
    assert sha256(source / 'trajectory.npz') == proof['source_trajectory_sha256']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as data:
        at = proof['source_index']
        source_x = data['features'][at:at + 48].copy()
        source_a = data['action'][at:at + 48].copy()
    with np.load(path.parent / 'trace.npz', allow_pickle=False) as d:
        x, actions, lengths, scores, origin = [d[k].copy() for k in ('features', 'action', 'lengths', 'native_scores', 'initial_features')]
    reference = torch.jit.load(str(REFERENCE)).eval()
    decisions = 0
    for choice, case in enumerate(proof['cases']):
        assert case['option'] == choice and case['decisions'] == lengths[choice]
        assert np.array_equal(scores[choice], case['score'])
        assert np.array_equal(x[choice, 0], origin) and all(c['muted'] for c in case['audio'])
        count = int(lengths[choice]); xx = x[choice, :count]
        priors = canonical_prior(reference, xx).argmax(-1)
        early = ((xx[:, 164] > .5) | (xx[:, 165] > .5)) & (xx[:, 8] > .5)
        late = (xx[:, 167] > .5) & ((xx[:, 8] > .5) | (xx[:, 11] > .5))
        eligible = (xx[:, 3] == 0) & (early | late)
        remaining, option, held = 0, 0, -1
        fatal_at = 49
        initial_deaths = float(origin[5] * 4)
        for i in range(count):
            if not eligible[i]:
                remaining, option, held = 0, 0, -1
            if eligible[i] and remaining == 0:
                option = choice if i == 0 else 0
                remaining = 16 if i == 0 and option != 0 else 1
                held = -1 if option == 0 else ((option - 1) // 2) * 4 + (priors[i] // 2 % 2) * 2 + (option - 1) % 2
            expected = int(priors[i]) if option == 0 else int(held)
            assert actions[choice, i] == expected and 0 <= action_mask(expected) <= 255
            if i + 1 < count:
                after_dying = xx[i + 1, 10] > .5
                after_bombs, after_deaths = float(xx[i + 1, 3] * 8), float(xx[i + 1, 5] * 4)
            else:
                final = case['final_state']
                after_dying = final['player_state'] == 2
                after_bombs, after_deaths = final['bombs_remaining'], final['deaths']
            fatal = (((xx[i, 8] > .5) or (xx[i, 11] > .5)) and after_dying and after_bombs <= 0) or after_deaths > initial_deaths
            if fatal:
                fatal_at = min(fatal_at, i)
            remaining = max(0, remaining - 1)
        assert scores[choice, 1] == case['final_state']['deaths'] - initial_deaths
        assert scores[choice, 2] == int(fatal_at <= 48) and scores[choice, 3] == -fatal_at
        assert scores[choice, 0] == -int(cleared(case['native'], [0, 1, 2, 4, 5, 7]))
        if choice == 0:
            common = min(count, len(source_x))
            assert np.array_equal(xx[:common], source_x[:common]) and np.array_equal(actions[0, :common], source_a[:common])
        decisions += count
    return {'seed': proof['seed'], 'index': at, 'cases': 37, 'actual_branch_decisions': decisions,
        'all_forced32_thenPhi_controls_equal': True, 'all_native_fatal_and_death_targets_equal': True,
        'source_Phi96_equal': True, 'two_independent_native_replays': True}


def verify_observed():
    meta = json.loads((OBSERVED / 'manifest.json').read_text())
    assert not meta['internal16_development_final_used']
    assert sha256(OBSERVED / 'observed_targets.npz') == meta['observed_targets_sha256']
    with np.load(OBSERVED / 'observed_targets.npz', allow_pickle=False) as data:
        x, pp, y, roots, indices = [data[k].copy() for k in ('features', 'prior', 'targets', 'roots', 'source_indices')]
    for source in meta['sources']:
        seed = source['seed']; folder = Path(source['source'])
        row = json.loads((folder / 'episode.json').read_text())
        assert sha256(folder / 'episode.json') == source['source_record_sha256']
        assert sha256(folder / 'trajectory.npz') == source['source_trajectory_sha256']
        audit_path = Path('.tmp_v1422_phi_cohort_audit_20261201') / f'campaign-{seed}' / 'verification.json'
        assert sha256(audit_path) == source['source_audit_sha256']
        audit = json.loads(audit_path.read_text())
        assert audit['all_actual72_inputs_equal'] and audit['native_events_and_terminal_reward_equal']
        selected = np.flatnonzero(roots == seed)
        assert len(selected) == source['rows']
        if not len(selected):
            continue
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as d:
            full = d['features'].copy(); actions = d['action'].copy(); death = d['native_deaths_delta'].copy()
        at = indices[selected]
        assert np.array_equal(x[selected], full[at])
        assert np.array_equal(pp[selected].argmax(-1), actions[at])
        after_dying = np.r_[full[1:, 10] > .5, row['final_state']['player_state'] == 2]
        bombs = np.r_[full[1:, 3] * 8, row['final_state']['bombs_remaining']]
        event = ((((full[:, 8] > .5) | (full[:, 11] > .5)) & after_dying & (bombs == 0)) | (death > 0))
        for k, horizon in enumerate((4, 16, 48)):
            # Recompute by direct actual-future slices, independently of the
            # prefix-sum label generation used by v1424.
            expected = np.array([0 if event[i:min(i + horizon, len(full))].any()
                else 1 if i + horizon <= len(full) or row['normal_cleared'] else -1 for i in at])
            assert np.array_equal(y[selected, k], expected) and (expected >= 0).all()
    return x, pp, y, roots


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    deadline = time.monotonic() + 14400
    while not (args.source / 'verification.json').exists():
        if (args.source / 'execution_failure.json').exists():
            raise RuntimeError('actual risk training failed')
        if time.monotonic() > deadline:
            raise TimeoutError('actual optimizer/export required')
        time.sleep(10)
    plan = json.loads((args.source / 'plan.json').read_text())
    proof = json.loads((args.source / 'verification.json').read_text())
    assert plan['no_internal16_development_final_gradients']
    assert plan['new_fit_roots'] == list(range(37000, 37112))
    assert plan['new_heldout_roots'] == list(range(37112, 37128))
    assert not set(plan['old_fit_roots']) & set(plan['old_heldout_roots'])
    meta = json.loads((args.data / 'manifest.json').read_text())
    assert sha256(args.data / 'manifest.json') == plan['new_manifest_sha256']
    assert sha256(args.data / 'counterfactuals.npz') == meta['counterfactuals_sha256']
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        queries = list(pool.map(check_query, meta['queries']))
    x, pp, y, roots = verify_observed()
    assert sha256(OBSERVED / 'manifest.json') == plan['observed_manifest_sha256']
    torch.manual_seed(1425)
    model = CalibratedLastLifePolicy(REFERENCE, INITIAL).eval()
    model.load_state_dict(torch.jit.load(str(START)).state_dict())
    original = torch.jit.load(str(REFERENCE)).eval()
    initial = torch.jit.load(str(args.source / 'initial.ts')).eval()
    assert all(torch.equal(v, initial.state_dict()[k]) for k, v in model.state_dict().items())
    assert not torch.isin(torch.tensor([2, 5]), model.context_indices).any()
    selected_step = proof['selected_new_Adam_updates']
    selected_path = args.source / f'selected-{selected_step}.pt'
    assert sha256(selected_path) == proof['selected_checkpoint_sha256']
    assert sha256(args.source / 'last.pt') == proof['last_checkpoint_sha256']
    selected = torch.load(selected_path, weights_only=False, map_location='cpu')
    last = torch.load(args.source / 'last.pt', weights_only=False, map_location='cpu')
    for record, count in ((selected, selected_step), (last, proof['actual_new_Adam_updates'])):
        assert record['actual_new_Adam_steps'] == count
        assert {int(s['step']) for s in record['optimizer']['state'].values()} == {count}
        assert all(torch.equal(v, record['model']['reference.' + k]) for k, v in original.state_dict().items())
    feasible = [r for r in proof['history'] if r['dense_harm'] <= r['dense_help']]
    assert selected_step == min(feasible, key=lambda r: r['heldout_BCE'])['step']
    model.load_state_dict(selected['model'])
    export = torch.jit.load(str(args.source / 'policy.ts')).eval()
    assert sha256(args.source / 'policy.ts') == proof['checkpoint_sha256']
    assert all(torch.equal(v, export.state_dict()[k]) for k, v in model.state_dict().items())
    oldmeta = json.loads((OLD / 'manifest.json').read_text())
    assert sha256(OLD / 'manifest.json') == plan['old_manifest_sha256']
    assert sha256(OLD / 'counterfactuals.npz') == oldmeta['counterfactuals_sha256']
    with np.load(OLD / 'counterfactuals.npz', allow_pickle=False) as data:
        ox, op = data['features'].copy(), data['frozen_reference_logits'].copy()
    with np.load(args.data / 'counterfactuals.npz', allow_pickle=False) as data:
        nx = data['features'].copy()
    all_x = np.concatenate((ox, nx, x)); all_p = np.concatenate((op, canonical_prior(original, nx), pp))
    with torch.inference_mode():
        for begin in range(0, len(all_x), 128):
            xx, prior = torch.from_numpy(all_x[begin:begin + 128]), torch.from_numpy(all_p[begin:begin + 128])
            assert torch.equal(model.option_logits(xx, prior)[0], export.option_logits(xx, prior)[0])
        for i in np.linspace(0, len(all_x) - 1, 128).astype(int):
            xx = torch.from_numpy(all_x[i])
            assert torch.equal(model(xx)[0], export(xx)[0])
    result = {'checkpoint_sha256': proof['checkpoint_sha256'], 'initial_checkpoint_sha256': proof['initial_checkpoint_sha256'],
        'baseline_checkpoint_sha256': proof['baseline_checkpoint_sha256'],
        'actual_new_Adam_updates': proof['actual_new_Adam_updates'], 'selected_new_Adam_updates': selected_step,
        'all_selected_and_last_Adam_counters_equal': True, 'frozen_Phi_all_tensors_equal': True,
        'export_all_tensors_equal': True, 'all_native_query_controls_targets_checked': queries,
        'actual_branch_controls_checked': sum(q['actual_branch_decisions'] for q in queries),
        'observed_Phi_targets_reconstructed': len(x), 'observed128_source_future_slices_independently_equal': True, 'python_jit_actual_inputs_equal': len(all_x),
        'scalar_actual_inputs_equal': 128, 'no_internal16_development_final_gradients': True, 'goal_complete': False}
    save_json(args.out / 'verification.json', result)
    print('expanded lastlife risk training independently audited', selected_step, len(all_x), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'data', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    main(p.parse_args())
