"""Run the terminal-return policy cold on the fixed 32 development seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import BINARY, REFERENCE
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1562_stage5_formal_development import BASELINE, PROTOCOL, REGISTRY
from tools.rl.v1565_stage5_mixed_action_evaluation import audit, collect
from tools.rl.v1575_stage5_terminal_policy_fit import ARMS
from touhou_rl.training_arena.logic import sha256


def main(fit, screen, out):
    identity()
    training_plan = json.loads((fit / 'plan.json').read_text())
    trained = json.loads((fit / 'verification.json').read_text())
    selected = json.loads((screen / 'verification.json').read_text())
    checkpoint = fit / 'policy.ts'
    fixed = sha256(checkpoint)
    assert fixed == selected['checkpoint_sha256'] == trained['checkpoint_sha256']
    assert sha256(fit / 'plan.json') == trained['plan_sha256'] and tuple(training_plan['action_order']) == ARMS
    assert selected['selection_worlds'] == 14 and selected['candidate_clears'] >= 10 and len(selected['regressions']) <= 1
    assert selected['native_suffix_replays'] == selected['new_native_suffixes']
    assert all(r['native_full576_replayed'] for r in selected['rows'] if r['normal_cleared'] != r['Phi_clear'])
    model, phi = (torch.jit.load(str(path)).eval() for path in (checkpoint, REFERENCE))
    assert all(torch.equal(param, model.reference.state_dict()[key]) for key, param in phi.state_dict().items())
    seeds = json.loads(PROTOCOL.read_text())['development_roots']
    assert seeds == list(range(35000, 35008)) + list(range(35100, 35124))
    assert set(seeds).isdisjoint(training_plan['training_roots'] + training_plan['selection_roots_never_gradient'])
    baseline = json.loads(BASELINE.read_text())
    assert baseline['checkpoint_sha256'] == training_plan['Phi_sha256'] == sha256(REFERENCE)
    annotated = {r['seed']: r for r in baseline['episodes']}
    assert set(annotated) == set(seeds) and sum(r['normal_cleared'] for r in annotated.values()) == 26
    for row in annotated.values():
        assert row['native_flags_valid'] and row['reward_recomputed']
        assert row['record_sha256'] == sha256(Path(row['source']) / 'episode.json')
    registry = {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    assert registry == {'panel-000.json': 'c44f2511bb92f410a541f6b1e873cf5f511e5989370d3c074a9313abef3d5d91'}
    out.mkdir(exist_ok=False)
    (out / 'audit').mkdir()
    shutil.copy2(__file__, out / Path(__file__).name)
    runner = Path('tools/rl/v1565_stage5_mixed_action_evaluation.py')
    shutil.copy2(runner, out / runner.name)
    sources = (Path(__file__).relative_to(ROOT).as_posix(), runner, PROTOCOL,
        'tools/rl/v1254_campaign_fast_rollouts.py', 'tools/rl/v1508_early_stage_paired_endings.py',
        'touhou_rl/training_arena/campaign_logic.py', 'touhou_rl/training_arena/logic.py')
    lock = {str(p): sha256(Path(p)) for p in sources}
    save_json(out / 'plan.json', {'seeds': seeds, 'checkpoint_sha256': fixed, 'binary_sha256': sha256(BINARY),
        'baseline_sha256': sha256(BASELINE), 'screen_sha256': sha256(screen / 'verification.json'),
        'source_sha256': lock, 'development_qualification_clears': 30, 'SDL_AUDIODRIVER': 'dummy',
        'stage5_steps_before_eligible': 2, 'action_order': ARMS, 'historical_baseline_width': 522,
        'final_registry': registry, 'natural_reset_each_seed': True, 'train_updates': 0})
    confirm = partial(audit, option_names=ARMS, initial_stage5_steps=2, hold_requires_bomb=False)
    checked = []
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        for offset in range(0, len(seeds), 8):
            assert sha256(checkpoint) == fixed and all(sha256(Path(p)) == h for p, h in lock.items())
            batch = seeds[offset:offset + 8]
            rows = collect(out / 'campaigns', batch, checkpoint, model, option_names=ARMS, initial_stage5_steps=2)
            candidate = {r['seed']: r for r in rows}
            jobs = []
            for seed in batch:
                prior = annotated[seed]
                native_replay = seed == seeds[0] or candidate[seed]['normal_cleared'] != prior['normal_cleared']
                folder = f'campaign-{seed}'
                jobs.append((out / 'campaigns' / folder, out / 'audit' / folder, Path(prior['source']), checkpoint, native_replay, prior))
            checked.extend(pool.map(confirm, jobs))
            save_json(out / 'progress.json', {'audited': len(checked), 'candidate_clears': sum(r['candidate_clear'] for r in checked),
                'Phi_clears': sum(r['Phi_clear'] for r in checked), 'actual_controls': sum(r['controls'] for r in checked)})
    assert [r['seed'] for r in checked] == seeds and all(r['all_actions_masks_resources_and_endings_audited'] for r in checked)
    assert checked[0]['native_replayed'] and all(r['native_replayed'] for r in checked if r['candidate_clear'] != r['Phi_clear'])
    assert {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')} == registry
    wins = sum(r['candidate_clear'] for r in checked)
    result = {'audited_cold_games': len(checked), 'candidate_clears': wins, 'Phi_clears': 26,
        'rescues': [r['seed'] for r in checked if r['candidate_clear'] and not r['Phi_clear']],
        'regressions': [r['seed'] for r in checked if r['Phi_clear'] and not r['candidate_clear']],
        'actual_controls': sum(r['controls'] for r in checked), 'native_full576_replays': sum(r['native_replayed'] for r in checked),
        'checkpoint_sha256': fixed, 'development_qualified': wins >= 30, 'final_seeds_allocated': False}
    save_json(out / 'verification.json', {**result, 'checks': checked})
    print('terminal policy cold development verified', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit', 'screen', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args.fit, args.screen, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
