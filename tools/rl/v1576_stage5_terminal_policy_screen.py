"""Screen the frozen one-intervention actor with audited natural prefixes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import BINARY, REFERENCE
from tools.rl.v1508_early_stage_paired_endings import NATURAL
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1557_stage5_first_trigger_endings import paired_endings
from tools.rl.v1565_stage5_mixed_action_evaluation import physical_choice
from tools.rl.v1567_stage5_coverage_endings import check, start
from tools.rl.v1572_stage5_timing_contrasts import baseline, origin as geometry_origin
from tools.rl.v1575_stage5_terminal_policy_fit import ARMS
from touhou_rl.training_arena.logic import sha256


def find_first(model, data):
    stage5 = np.flatnonzero(data['stage'] == 5)
    if len(stage5) <= 2:
        return None, 0
    eligible = stage5[2:]
    eligible = eligible[data['features'][eligible, 8] > .5]
    # Scalar decisions match how an online controller sees each observation.
    with torch.inference_mode():
        for seen, i in enumerate(eligible, start=1):
            obs = torch.from_numpy(data['features'][i])
            previous = torch.tensor(int(data['action'][i-1]))
            prior = model.reference(obs[:522])[0]
            original = int(prior.argmax())
            assert original == int(data['action'][i])
            score, radius, decision = model.decide(obs, prior, previous)
            choice = int(decision)
            if choice:
                if choice == 4:
                    assert obs[3] > 0 and obs[393] == 0 and original % 2 == int(previous) % 2 == 0
                action = geometry_origin(data, int(i), 0)['actions']['geometry8'] if choice == 5 else physical_choice(choice, original)
                return {'source_index': int(i), 'frame': int(data['frame'][i-1]), 'arm': ARMS[choice],
                    'action': action, 'baseline_action': original, 'previous_action': int(previous),
                    'logits': score.tolist(), 'support_distance': float(radius[choice-1])}, seen
    return None, len(eligible)


def candidate_end(source, row, data, first, folder, model):
    if first is None:
        return {'normal_cleared': row['normal_cleared'], 'native_new_suffix': False,
            'native_full576_replayed': False, 'controls': 0}
    folder.mkdir()
    job = (folder / first['arm'], row, data, first['source_index'], first['arm'], first['action'], source)
    result, = paired_endings([job], model.reference, start)
    proof = check((job[0], folder / 'audit', True))
    assert proof['all_NN_actions_masks_memory_rewards_equal'] and proof['native_full576_replayed']
    assert proof['normal_cleared'] == result['normal_cleared']
    assert result['source_index'] == first['source_index'] and result['forced_action'] == first['action']
    return {'normal_cleared': result['normal_cleared'], 'native_new_suffix': True,
        'native_full576_replayed': True, 'controls': proof['decisions'], 'suffix_audit': str(folder / 'audit' / 'verification.json'),
        'suffix_audit_sha256': sha256(folder / 'audit' / 'verification.json')}


def main(fit, out):
    identity()
    plan = json.loads((fit / 'plan.json').read_text())
    trained = json.loads((fit / 'verification.json').read_text())
    checkpoint = fit / 'policy.ts'
    assert trained['checkpoint_sha256'] == sha256(checkpoint) and trained['plan_sha256'] == sha256(fit / 'plan.json')
    assert tuple(plan['action_order']) == ARMS and plan['Phi_sha256'] == sha256(REFERENCE)
    seeds = plan['selection_roots_never_gradient']
    assert len(seeds) == len(set(seeds)) == 14 and set(seeds).isdisjoint(plan['training_roots'])
    assert set(seeds).issubset(plan['heldout_roots'])
    model = torch.jit.load(str(checkpoint)).eval()
    phi = torch.jit.load(str(REFERENCE)).eval()
    assert all(torch.equal(value, model.reference.state_dict()[key]) for key, value in phi.state_dict().items())
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    source_files = (Path(__file__).relative_to(ROOT).as_posix(), 'tools/rl/v1575_stage5_terminal_policy_fit.py',
        'tools/rl/v1572_stage5_timing_contrasts.py', 'tools/rl/v1557_stage5_first_trigger_endings.py',
        'tools/rl/v1567_stage5_coverage_endings.py', 'tools/rl/v1508_early_stage_paired_endings.py',
        'tools/rl/v1509_early_stage_paired_audit.py', 'touhou_rl/training_arena/campaign_logic.py',
        'touhou_rl/training_arena/logic.py')
    closure = {p: sha256(p) for p in source_files}
    save_json(out / 'plan.json', {'seeds': seeds, 'checkpoint_sha256': sha256(checkpoint),
        'binary_sha256': sha256(BINARY), 'source_sha256': closure, 'SDL_AUDIODRIVER': 'dummy',
        'procedure': 'audited natural reference prefix, causal scalar first crossing, new native suffix and full576 suffix replay',
        'scope': 'eligibility begins after two stage5 decisions; one eight-frame intervention; frozen reference elsewhere',
        'selection_only': True, 'new_final_seeds': False})
    rows = []
    with ThreadPoolExecutor(max_workers=3) as endings:
        pending = []
        for seed in seeds:
            assert all(sha256(p) == h for p, h in closure.items())
            assert sha256(checkpoint) == trained['checkpoint_sha256']
            source = NATURAL / f'campaign-{seed}'
            episode = json.loads((source / 'episode.json').read_text())
            proof = Path('.tmp_v1422_phi_cohort_audit_20261201') / source.name / 'verification.json'
            info = {'seed': seed, 'source': str(source), 'audit': str(proof), 'audit_sha256': sha256(proof),
                'normal_cleared': episode['normal_cleared'], 'record_sha256': sha256(source / 'episode.json'),
                'trajectory_sha256': episode['trajectory_sha256']}
            source, row, data = baseline(info)
            first, decisions = find_first(model, data)
            detail = {'seed': seed, 'Phi_clear': row['normal_cleared'], 'first_trigger': first,
                'causal_candidate_decisions_recomputed': decisions, 'source_audit_sha256': info['audit_sha256']}
            pending.append((detail, endings.submit(candidate_end, source, row, data, first, out / f'campaign-{seed}', model)))
            print('terminal policy first trigger', seed, first, flush=True)
            if len(pending) == 3 or seed == seeds[-1]:
                rows.extend({**entry, **future.result()} for entry, future in pending)
                pending.clear()
                save_json(out / 'progress.json', {'audited_worlds': len(rows), 'rows': rows})
    assert len(rows) == 14
    summary = {'selection_worlds': len(rows), 'candidate_clears': sum(r['normal_cleared'] for r in rows),
        'Phi_clears': sum(r['Phi_clear'] for r in rows),
        'new_native_suffixes': sum(r['native_new_suffix'] for r in rows),
        'actual_suffix_controls': sum(r['controls'] for r in rows),
        'native_suffix_replays': sum(r['native_full576_replayed'] for r in rows),
        'rescues': [r['seed'] for r in rows if r['normal_cleared'] and not r['Phi_clear']],
        'regressions': [r['seed'] for r in rows if not r['normal_cleared'] and r['Phi_clear']],
        'checkpoint_sha256': sha256(checkpoint), 'new_full_cold_online_games': 0, 'goal_complete': False}
    save_json(out / 'verification.json', {**summary, 'rows': rows})
    print('first-crossing terminal policy screen verified', summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args.fit, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
