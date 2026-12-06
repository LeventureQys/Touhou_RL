"""Measure counterfactuals on training games left untouched by the mixed policy."""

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
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v912_normal_campaign import cleared
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v1508_early_stage_paired_endings import initialize, prior_actions, restore
from tools.rl.v1509_early_stage_paired_audit import audit, reference, source_arrays
from tools.rl.v1541_west8_trigger_endings import GAME, identity
from tools.rl.v1557_stage5_first_trigger_endings import paired_endings
from tools.rl.v1565_stage5_mixed_action_evaluation import NAMES, physical_choice
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256


def start(job):
    folder, row, data, index, arm, forced, source = job
    slot = initialize((folder, row, data, index, arm, forced))
    if slot['origin_state']['stage'] != 5 or slot['origin_state']['player_state'] != 0:
        slot['env'].close()
        raise RuntimeError('only live stage-five origins can be evaluated')
    slot.update(source=source, original=row, index=index)
    return slot


def prepare(case, out, model):
    source = Path(case['source'])
    assert sha256(source / 'episode.json') == case['record_sha256']
    assert sha256(source / 'trajectory.npz') == case['trajectory_sha256']
    audit_file = Path('.tmp_v1422_phi_cohort_audit_20261201') / source.name / 'verification.json'
    assert sha256(audit_file) == case['source_audit_sha256']
    proof = json.loads(audit_file.read_text())
    assert proof['source_record_sha256'] == case['record_sha256'] and proof['all_actual72_inputs_equal']
    original = json.loads((source / 'episode.json').read_text())
    assert original['normal_cleared'] == case['Phi_clear'] and original['recipe'] == asdict(RECIPE)
    assert original['seed'] == case['seed'] and original['natural_start'] and original['warm_prefix'] is None
    assert original['binary_sha256'] == sha256(BINARY) and not original['continues']
    data = source_arrays(str(source))
    item = case['uncovered_origin']
    i = item['index']
    ref, previous = int(data['action'][i]), int(data['action'][i - 1])
    assert data['stage'][i] == data['stage'][i+4] == 5 and data['frame'][i-1] == item['native_frame']
    assert ref == item['baseline_action'] and previous == item['previous_action']
    obs = torch.from_numpy(data['features'][i])
    assert obs[8] > .5
    with torch.inference_mode():
        logits = model.reference(obs[:522])[0]
        assert int(logits.argmax()) == ref and int(model.decide(obs, logits, torch.tensor(previous))[2]) == 0
    static = bool(obs[3] > 0 and obs[393] == 0 and ref % 2 == previous % 2 == 0)
    assert static == item['proper_static_scope']
    assigned = range(1, 5) if static else range(1, 3)
    out.mkdir()
    return [(out / NAMES[k], original, data, i, NAMES[k], physical_choice(k, ref), source) for k in assigned]


def check(job):
    folder, out, replay = [Path(job[0]), Path(job[1]), job[2]]
    row = json.loads((folder / 'episode.json').read_text())
    if 7 in row['visited_stages']:
        return audit((str(folder), str(out), replay))
    # A real failure before 6B still has a valid terminal label. Verify its
    # entire suffix natively and leave the entry resources absent.
    assert not row['normal_cleared'] and (row['final_native_status']['retry_menu'] or row['final_native_status']['supervisor'] == 9)
    assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
    assert row['binary_sha256'] == sha256(BINARY) and row['checkpoint_sha256'] == sha256(REFERENCE)
    assert sha256(folder / 'trajectory.npz') == row['trajectory_sha256']
    source = Path(row['source'])
    base = json.loads((source / 'episode.json').read_text())
    assert sha256(source / 'episode.json') == row['source_record_sha256']
    assert sha256(source / 'trajectory.npz') == row['source_trajectory_sha256']
    original = source_arrays(str(source))
    ix = row['source_index']
    with np.load(folder / 'trajectory.npz', allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    x = d['features']
    assert np.array_equal(x[0], original['features'][ix]) and not d['reward'].any()
    with torch.inference_mode():
        refs = np.concatenate([prior_actions(reference(), part) for part in np.array_split(x, (len(x) + 255)//256)])
    expected = refs.copy()
    expected[:4] = row['forced_action']
    assert np.array_equal(d['reference_action'], refs) and np.array_equal(d['action'], expected)
    out.mkdir()
    with CampaignLogicEnv(BINARY, GAME, out / 'engine') as env:
        state, vector, cd, status = restore(env, base, original, ix)
        assert state == row['origin_state'] and status == row['origin_native']
        for j, a in enumerate(expected):
            mask = action_mask(int(a))
            assert mask == d['mask'][j] and np.array_equal(vector, x[j])
            assert state['stage'] == d['stage'][j] and d['forced_steps_before'][j] == max(0, 4-j)
            before = state
            state, vector, cd, _, status = env.fast_step(int(a), mask, cd, RECIPE, 2)
            assert env.frames == d['frame'][j]
            assert max(0., state['deaths'] - before['deaths']) == d['native_deaths_delta'][j]
            assert max(0., before['bombs_remaining'] - state['bombs_remaining']) == d['native_bombs_spent'][j]
        assert state == row['final_state'] and status == row['final_native_status'] and not cleared(status, row['visited_stages'])
        env.close()
        audio = env.audio
    result = {'source': str(folder), 'episode_sha256': sha256(folder / 'episode.json'), 'seed': row['seed'],
        'origin_stage': 5, 'arm': row['arm'], 'normal_cleared': False, 'original_clear': base['normal_cleared'],
        'decisions': len(x), 'origin_state': row['origin_state'], 'origin_native': row['origin_native'], 'entry6B': None,
        'all_NN_actions_masks_memory_rewards_equal': True, 'native_full576_replayed': True, 'replay_audio': audio}
    save_json(out / 'verification.json', result)
    return result


def main(survey, out):
    identity()
    s = json.loads((survey / 'plan.json').read_text())
    proof = json.loads((survey / 'verification.json').read_text())
    proposed = survey / 'proposed_coverage_branches.json'
    assert sha256(proposed) == proof['proposal_sha256']
    selection = json.loads(proposed.read_text())
    assert selection['source_plan_sha256'] == sha256(survey / 'plan.json')
    cases = selection['cases']
    assert cases and len(cases) == len({r['seed'] for r in cases})
    assert set(r['seed'] for r in cases).isdisjoint(s['heldouts_never_loaded'])
    assert all(r['first_proposal'] is None and 37000 <= r['seed'] < 37112 for r in cases)
    model_path = Path(s['checkpoint'])
    assert sha256(model_path) == s['checkpoint_sha256']
    model = torch.jit.load(str(model_path)).eval()
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    files = (Path(__file__).relative_to(ROOT).as_posix(), 'tools/rl/v1557_stage5_first_trigger_endings.py',
        'tools/rl/v1508_early_stage_paired_endings.py', 'tools/rl/v1509_early_stage_paired_audit.py',
        'tools/rl/v1565_stage5_mixed_action_evaluation.py', 'touhou_rl/training_arena/campaign_logic.py', 'touhou_rl/training_arena/logic.py')
    closure = {k: sha256(k) for k in files}
    save_json(out / 'plan.json', {'cases': cases, 'sampling_proposal_sha256': sha256(proposed), 'source_sha256': closure,
        'checkpoint_sha256': sha256(model_path), 'binary_sha256': sha256(BINARY), 'SDL_AUDIODRIVER': 'dummy',
        'arms': 'North and West; add hold and Bomb only in their feasible scope; restore current stage state and run frozen Phi to native ending'})
    checks = []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        for off in range(0, len(cases), 3):
            assert sha256(model_path) == s['checkpoint_sha256'] and all(sha256(k) == h for k, h in closure.items())
            group = cases[off:off+3]
            jobs = [j for case in group for j in prepare(case, out / f"seed-{case['seed']}", model)]
            before = {c['seed']: c['Phi_clear'] for c in group}
            results = paired_endings(jobs, model.reference, start)
            tasks = [(out / f"seed-{r['seed']}" / r['arm'], out / f"audit-{r['seed']}-{r['arm']}",
                r['seed'] == group[0]['seed'] or r['normal_cleared'] != before[r['seed']]) for r in results]
            audited = list(pool.map(check, tasks))
            for seed in before:
                rows = [r for r in audited if r['seed'] == seed]
                assert len(rows) in (2, 4) and all(r['origin_state'] == rows[0]['origin_state'] and r['origin_native'] == rows[0]['origin_native'] for r in rows)
            checks.extend(audited)
            save_json(out / 'progress.json', {'audited_branches': len(checks), 'training_seeds_audited': len({r['seed'] for r in checks}),
                'rescued_worlds': sorted({r['seed'] for r in checks if r['normal_cleared'] and not r['original_clear']})})
    identity()
    assert all(r['all_NN_actions_masks_memory_rewards_equal'] for r in checks)
    assert all(r['native_full576_replayed'] for r in checks if r['normal_cleared'] != r['original_clear'])
    result = {'training_seeds': len(cases), 'actual_native_branches': len(checks), 'all_changed_endings_replayed': True,
        'rescued_worlds': sorted({r['seed'] for r in checks if r['normal_cleared'] and not r['original_clear']}),
        'regressed_worlds': sorted({r['seed'] for r in checks if not r['normal_cleared'] and r['original_clear']}),
        'actual_suffix_controls': sum(r['decisions'] for r in checks), 'native_replays': sum(r['native_full576_replayed'] for r in checks),
        'checks': checks, 'new_gradient_steps': 0, 'goal_complete': False}
    save_json(out / 'verification.json', result)
    print('stage5 coverage branch results', {k: v for k, v in result.items() if k != 'checks'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--survey', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args.survey, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
