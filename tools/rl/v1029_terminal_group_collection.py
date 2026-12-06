"""Collect repeated natural campaigns, with exploration confined to 6B."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import Recipe, save_json
from tools.rl.v912_normal_campaign import cleared, summary
from tools.rl.v985_fast_campaign import batch_campaigns
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv


def collect(job):
    binary, checkpoint, out, seeds, repeat = job
    recipe = Recipe(horizon=16, margin=4., aim=.04, target_y=368., bomb_margin=-2.)
    rows = batch_campaigns(binary, '/root/v400-data/game', out, seeds, checkpoint, recipe, 'sample', .1,
                           rng_offset=102900000 + repeat * 1000003, env_class=PhaseLogicEnv, sample_from_stage=7)
    return repeat, rows


def main():
    out = Path('.tmp_v1029_terminal_group_collection_20261130')
    out.mkdir(exist_ok=False)
    relatives = ('tools/rl/v1029_terminal_group_collection.py', 'tools/rl/v985_fast_campaign.py',
                 'tools/rl/v990_fast_rollout_audit.py', 'touhou_rl/training_arena/logic.py',
                 'touhou_rl/training_arena/fast_logic.py', 'touhou_rl/training_arena/phase_logic.py')
    sources = {}
    for relative in relatives:
        target = out / 'sources' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
        sources[relative] = sha256(ROOT / relative)
    binary = Path('/root/v1004_native_phase_20261130/build/th08-sim')
    checkpoint = Path('.tmp_v1008_phase_feature_training_20261130/masked/policy.ts')
    assert sha256(checkpoint) == 'e11c5a460a4261e0997f602e51a7ec4491529dd74f8eca1761865ce91e9c3d67'
    seeds = list(range(36000, 36016))
    protocol = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())
    assert not set(seeds).intersection(protocol['development_roots']) and max(seeds) < 38000
    plan = {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint), 'binary_sha256': sha256(binary),
            'training_roots': seeds, 'repeats': 4, 'source_sha256': sources,
            'sampling': 'temperature .1 only while ALIVE in stage7 (6B); frozen greedy actor before 6B',
            'rng': '91200 + game_seed + 102900000 + repeat_index * 1000003',
            'native_semantics': 'full natural starts; no resource writes, prefixes, continues or practice; private muted cfg and dummy audio',
            'purpose': '64 real training rollouts on 16 new seeds; estimate within-seed terminal-outcome variation; not final success evidence'}
    save_json(out / 'plan.json', plan)
    torch.set_num_threads(1)
    jobs = [(binary, checkpoint, out / f'repeat-{repeat}', seeds[start:start + 8], repeat)
            for repeat in range(4) for start in (0, 8)]
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(collect, job) for job in jobs]
        for future in as_completed(pending):
            repeat, batch = future.result()
            rows.extend({'repeat': repeat, 'episode': row} for row in batch)
            save_json(out / 'progress.json', {'summary': summary([r['episode'] for r in rows]), 'completed_rollouts': len(rows)})
            print('terminal group collection', len(rows), '/64', summary(batch), flush=True)
    groups = []
    for seed in seeds:
        variants = sorted([r for r in rows if r['episode']['seed'] == seed], key=lambda r: r['repeat'])
        assert [v['repeat'] for v in variants] == list(range(4))
        prefix = None
        outcomes = []
        trajectories = []
        for item in variants:
            row = item['episode']
            folder = out / f"repeat-{item['repeat']}" / f'campaign-{seed}'
            assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages'])
            assert row['checkpoint_sha256'] == plan['checkpoint_sha256']
            assert row['sample_from_stage'] == 7 and row['warm_prefix'] is None and row['end'] != 'frame_cap'
            assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
            assert sha256(folder / 'trajectory.npz') == row['trajectory_sha256']
            with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
                part = {key: data[key].copy() for key in ('features', 'stage', 'stochastic', 'action', 'frame')}
            expected = (part['stage'] >= 7) & (part['features'][:, 8] > .5)
            assert np.array_equal(part['stochastic'].astype(bool), expected)
            end = int(np.flatnonzero(part['stage'] == 7)[0]) if (part['stage'] == 7).any() else len(part['stage'])
            before = {key: part[key][:end].copy() for key in ('features', 'action', 'frame', 'stage')}
            if prefix is None:
                prefix = before
            else:
                assert all(np.array_equal(prefix[key], before[key]) for key in prefix), (seed, 'early greedy prefix diverged')
            outcomes.append(int(row['normal_cleared']))
            trajectories.append({'repeat': item['repeat'], 'source': str(folder), 'trajectory_sha256': row['trajectory_sha256'],
                                 'outcome': outcomes[-1], 'stochastic_decisions': row['stochastic_decisions']})
        groups.append({'seed': seed, 'outcomes': outcomes, 'early_prefix_decisions_exact': len(prefix['action']),
                       'mixed_outcome': 0 < sum(outcomes) < 4, 'trajectories': trajectories})
    result = {'plan': plan, 'groups': groups, 'summary': summary([r['episode'] for r in rows]),
              'mixed_groups': sum(g['mixed_outcome'] for g in groups), 'goal_complete': False,
              'scope': 'training data and actual within-seed variation, not independent held-out performance'}
    save_json(out / 'results.json', result)
    print('terminal groups complete', result['summary'], 'mixed', result['mixed_groups'], flush=True)


if __name__ == '__main__':
    main()
