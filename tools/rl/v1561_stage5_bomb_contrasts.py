"""Measure a one-switch stage-five Bomb contrast to actual Normal endings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v1508_early_stage_paired_endings import initialize
from tools.rl.v1509_early_stage_paired_audit import audit
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1557_stage5_first_trigger_endings import paired_endings
from touhou_rl.training_arena.logic import sha256


def start(job):
    folder, row, trace, index, arm, forced, source, stock = job
    slot = initialize((folder, row, trace, index, arm, forced))
    state = slot['origin_state']
    if state['stage'] != 5 or state['player_state'] != 0 or state['bombs_remaining'] != stock or slot['cooldown'] != 0:
        slot['env'].close()
        raise RuntimeError('native Bomb origin disagrees with the planned live zero-cooldown state')
    slot.update(source=source, original=row, index=index)
    return slot


def prepare(info, out, model):
    source = Path(info['source'])
    assert sha256(source / 'episode.json') == info['record_sha256']
    assert sha256(source / 'trajectory.npz') == info['trajectory_sha256']
    row = json.loads((source / 'episode.json').read_text())
    assert row['normal_cleared'] == info['Phi_clear'] and row['seed'] == info['seed'] and row['recipe'] == asdict(RECIPE)
    assert row['binary_sha256'] == info['binary_sha256'] == sha256(BINARY)
    assert row['natural_start'] and row['warm_prefix'] is None and not row['continues']
    check = Path('.tmp_v1422_phi_cohort_audit_20261201') / source.name / 'verification.json'
    assert sha256(check) == info['baseline_proof_sha256']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as d:
        trace = {k: d[k] for k in ('features', 'action', 'mask', 'frame', 'stage')}
    i = info['source_index']
    assert trace['frame'][i - 1] == info['native_frame'] and trace['stage'][i] == trace['stage'][i + 4] == 5
    with torch.inference_mode():
        ref = int(model(torch.from_numpy(trace['features'][i, :522]))[0].argmax())
    assert ref == trace['action'][i] == info['reference_action'] and ref % 2 == 0
    assert info['arms'] == {'hold8': ref, 'bomb8': ref + 1}
    out.mkdir()
    return [(out / arm, row, trace, i, arm, action, source, info['actual_bomb_stock']) for arm, action in info['arms'].items()]


def main(survey, out, panel):
    identity()
    p = json.loads((survey / 'plan.json').read_text())
    proof = json.loads((survey / 'verification.json').read_text())
    cases_file = survey / 'proposed_bomb_branches.json'
    assert sha256(cases_file) == proof['proposal_sha256']
    choices = json.loads(cases_file.read_text())['cases']
    wins = [r for r in choices if r['Phi_clear']]
    losses = [r for r in choices if not r['Phi_clear']]
    assert len(wins) == len(losses) == 8
    cases = [row for pair in zip(wins[panel::2], losses[panel::2]) for row in pair]
    assert len(cases) == len({r['seed'] for r in cases}) == 8
    assert set(r['seed'] for r in cases).isdisjoint(p['protected_roots_never_loaded'])
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    sources = [Path(__file__).relative_to(ROOT).as_posix(), 'tools/rl/v1557_stage5_first_trigger_endings.py',
        'tools/rl/v1508_early_stage_paired_endings.py', 'tools/rl/v1509_early_stage_paired_audit.py',
        'touhou_rl/training_arena/campaign_logic.py', 'touhou_rl/training_arena/logic.py']
    closure = {k: sha256(k) for k in sources}
    save_json(out / 'plan.json', {'cases': cases, 'candidate_proof_sha256': sha256(cases_file), 'source_sha256': closure,
        'binary_sha256': sha256(BINARY), 'reference_sha256': sha256(REFERENCE), 'SDL_AUDIODRIVER': 'dummy',
        'arms': '8 identical frames except the physical Bomb input bit, then frozen Phi through native ending',
        'causal_endpoint': 'paired Bomb-on minus Bomb-off native clear; compare both to Phi separately',
        'pilot_panel': panel, 'balanced_four_wins_four_losses': True})
    model = torch.jit.load(str(REFERENCE)).eval()
    checks, effects = [], []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        for off in range(0, len(cases), 4):
            assert all(sha256(k) == v for k, v in closure.items())
            group = cases[off:off + 4]
            jobs = [j for r in group for j in prepare(r, out / f"seed-{r['seed']}", model)]
            collected = {(r['seed'], r['arm']): r for r in paired_endings(jobs, model, start)}
            tasks = []
            for k, info in enumerate(group):
                seed = info['seed']
                hold, bomb = [collected[seed, arm] for arm in ('hold8', 'bomb8')]
                assert hold['origin_state'] == bomb['origin_state'] and hold['origin_native'] == bomb['origin_native']
                assert hold['forced_action'] ^ bomb['forced_action'] == 1
                assert hold['forced_action'] % 2 == 0 and bomb['forced_action'] % 2 == 1
                for record in (hold, bomb):
                    arm = record['arm']
                    folder = out / f'seed-{seed}' / arm
                    replay = k == 0 or hold['normal_cleared'] != bomb['normal_cleared'] or record['normal_cleared'] != info['Phi_clear']
                    tasks.append((str(folder), str(out / f'audit-{seed}-{arm}'), replay))
            rows = list(pool.map(audit, tasks))
            for info, (hold, bomb) in zip(group, zip(rows[::2], rows[1::2])):
                spent = []
                for r in (hold, bomb):
                    with np.load(Path(r['source']) / 'trajectory.npz', allow_pickle=False) as data:
                        spent.append(float(data['native_bombs_spent'][:4].sum()))
                if bomb['normal_cleared'] != hold['normal_cleared']:
                    assert bomb['native_full576_replayed'] and hold['native_full576_replayed']
                effects.append({'seed': info['seed'], 'Phi_clear': info['Phi_clear'], 'hold_clear': hold['normal_cleared'],
                    'bomb_clear': bomb['normal_cleared'], 'bomb_minus_hold': int(bomb['normal_cleared']) - int(hold['normal_cleared']),
                    'actual_spent_during_hold8_and_bomb8': spent})
            checks.extend(rows)
            save_json(out / 'progress.json', {'audited_branches': len(checks), 'actual_suffix_controls': sum(r['decisions'] for r in checks),
                'current_bomb_minus_hold': sum(r['bomb_minus_hold'] for r in effects)})
    identity()
    assert len(checks) == 16 and all(r['all_NN_actions_masks_memory_rewards_equal'] for r in checks)
    result = {'actual_branches': len(checks), 'actual_suffix_controls': sum(r['decisions'] for r in checks),
        'native_replays': sum(r['native_full576_replayed'] for r in checks),
        'Phi_clears': sum(r['Phi_clear'] for r in effects), 'hold_clears': sum(r['hold_clear'] for r in effects),
        'bomb_clears': sum(r['bomb_clear'] for r in effects), 'bomb_beats_hold': [r['seed'] for r in effects if r['bomb_minus_hold'] > 0],
        'bomb_loses_to_hold': [r['seed'] for r in effects if r['bomb_minus_hold'] < 0],
        'observed_additional_bomb_spend': sum(r['actual_spent_during_hold8_and_bomb8'][1] > r['actual_spent_during_hold8_and_bomb8'][0] for r in effects),
        'effects': effects, 'checks': checks, 'goal_complete': False}
    save_json(out / 'verification.json', result)
    print('stage5 matched Bomb trial result', {k: v for k, v in result.items() if k not in ('effects', 'checks')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--survey', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--panel', type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args.survey, args.out, args.panel)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
