"""Measure the remaining unknown first proposals of the coverage-refit policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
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
from tools.rl.v1058_terminal_branch_teacher import BINARY, REFERENCE
from tools.rl.v1509_early_stage_paired_audit import source_arrays
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1557_stage5_first_trigger_endings import paired_endings
from tools.rl.v1565_stage5_mixed_action_evaluation import NAMES, physical_choice
from tools.rl.v1567_stage5_coverage_endings import check, start
from touhou_rl.training_arena.logic import sha256


def main(coverage, fit, out):
    identity()
    d = json.loads((fit / 'training_deployment_coverage.json').read_text())
    previous = json.loads((coverage / 'plan.json').read_text())
    p = json.loads((fit / 'plan.json').read_text())
    assert d['source_proof_sha256'] == sha256(coverage / 'verification.json')
    checkpoint = fit / 'mixed/policy.ts'
    assert sha256(checkpoint) == d['checkpoint_sha256']
    cases = {r['seed']: r for r in previous['cases']}
    unknown = [r for r in d['rows'] if r['source_of_target'] == 'unmeasured_first_proposal']
    assert len(unknown) == d['summary']['new_unmeasured_first_proposals'] and unknown
    assert all(r['seed'] in cases and 37000 <= r['seed'] < 37112 for r in unknown)
    assert set(r['seed'] for r in unknown).isdisjoint(p['excluded_all_heldout_roots'])
    model = torch.jit.load(str(checkpoint)).eval()
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    sources = [str(Path(__file__).relative_to(ROOT).as_posix()), 'tools/rl/v1557_stage5_first_trigger_endings.py',
        'tools/rl/v1567_stage5_coverage_endings.py', 'tools/rl/v1565_stage5_mixed_action_evaluation.py',
        'tools/rl/v1509_early_stage_paired_audit.py', 'tools/rl/v1508_early_stage_paired_endings.py',
        'touhou_rl/training_arena/campaign_logic.py', 'touhou_rl/training_arena/logic.py']
    closure = {s: sha256(s) for s in sources}
    save_json(out / 'plan.json', {'cases': unknown, 'deployment_probe_sha256': sha256(fit / 'training_deployment_coverage.json'),
        'checkpoint_sha256': sha256(checkpoint), 'Phi_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY),
        'source_sha256': closure, 'SDL_AUDIODRIVER': 'dummy', 'scope': 'new actual timing proposed by refit; training roots only'})
    jobs = []
    for item in unknown:
        seed = item['seed']
        origin = cases[seed]
        source = Path(origin['source'])
        assert sha256(source / 'episode.json') == origin['record_sha256']
        assert sha256(source / 'trajectory.npz') == origin['trajectory_sha256']
        baseline = json.loads((source / 'episode.json').read_text())
        data = source_arrays(str(source))
        at, chosen = item['exact_first_proposal']
        assert 1 < at < len(data['stage']) - 4 and data['stage'][at] == data['stage'][at+4] == 5
        obs = torch.from_numpy(data['features'][at])
        ref, prior = int(data['action'][at]), int(data['action'][at-1])
        with torch.inference_mode():
            logits = model.reference(obs[:522])[0]
            assert int(logits.argmax()) == ref and NAMES[int(model.decide(obs, logits, torch.tensor(prior))[2])] == chosen
        allowed_static = bool(obs[3] > 0 and obs[393] == 0 and prior % 2 == ref % 2 == 0)
        arms = range(1, 5) if allowed_static else range(1, 3)
        assert NAMES.index(chosen) in arms
        slot = out / f'seed-{seed}'
        slot.mkdir()
        jobs.extend((slot / NAMES[arm], baseline, data, at, NAMES[arm], physical_choice(arm, ref), source) for arm in arms)
    assert all(sha256(s) == h for s, h in closure.items())
    endings = paired_endings(jobs, model.reference, start)
    items = [(out / f"seed-{r['seed']}" / r['arm'], out / f"audit-{r['seed']}-{r['arm']}", True) for r in endings]
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        audited = list(pool.map(check, items))
    assert len(audited) == len(jobs) and all(r['native_full576_replayed'] for r in audited)
    result = []
    for item in unknown:
        seed = item['seed']
        found = [r for r in audited if r['seed'] == seed]
        assert all(r['origin_state'] == found[0]['origin_state'] and r['origin_native'] == found[0]['origin_native'] for r in found)
        outcomes = {r['arm']: int(r['normal_cleared']) - int(r['original_clear']) for r in found}
        chosen = item['exact_first_proposal'][1]
        result.append({'seed': seed, 'chosen': chosen, 'actual_deployed_delta': outcomes[chosen], 'observed_outcomes': outcomes})
    identity()
    report = {'native_branches': len(audited), 'all_full_native_replays': True, 'cases': result, 'checks': audited,
        'actual_suffix_controls': sum(r['decisions'] for r in audited), 'new_gradients': 0, 'goal_complete': False}
    save_json(out / 'verification.json', report)
    print('refit actual proposal outcomes', {k: v for k, v in report.items() if k != 'checks'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('coverage', 'fit', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args.coverage, args.fit, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
