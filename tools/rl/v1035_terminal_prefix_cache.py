"""Verify frozen-actor natural inputs through the actual 6B transition."""

from concurrent.futures import ProcessPoolExecutor
import argparse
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
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv


def build(job):
    seed, outroot = job
    torch.set_num_threads(1)
    source = Path(f'.tmp_v1029_terminal_group_collection_20261130/repeat-0/campaign-{seed}')
    out = Path(outroot) / f'seed-{seed}'
    binary = Path('/root/v1004_native_phase_20261130/build/th08-sim')
    checkpoint = Path('.tmp_v1008_phase_feature_training_20261130/masked/policy.ts')
    row = json.loads((source / 'episode.json').read_text())
    assert row['checkpoint_sha256'] == sha256(checkpoint)
    assert row['sample_from_stage'] == 7 and row['warm_prefix'] is None
    assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as data:
        part = {key: data[key].copy() for key in ('features', 'action', 'mask', 'frame', 'stage', 'stochastic')}
    index = int(np.flatnonzero(part['stage'] == 7)[0])
    assert not part['stochastic'][:index].any()
    model = torch.jit.load(str(checkpoint)).eval()
    with torch.inference_mode():
        for start in range(0, index, 512):
            x = torch.from_numpy(part['features'][start:min(start + 512, index)]).float()
            logits, _ = model(x)
            top = logits.topk(2, dim=-1).values
            for i in torch.nonzero(top[:, 0] - top[:, 1] < .0001).flatten().tolist():
                logits[i] = model(x[i])[0]
            assert np.array_equal(logits.argmax(-1).numpy(), part['action'][start:start + len(x)])
    counts = np.diff(np.r_[0, part['frame'][:index]])
    prefix = np.repeat(part['mask'][:index], counts).astype(np.uint16)
    previous = int(part['action'][index - 1])
    cooldown = round(float(part['features'][index, 393]) * 32)
    event = next(e for e in row['events'] if e['event'] == 'stage_enter' and e['frame'] == len(prefix) and e['state']['stage'] == 7)
    recipe = Recipe(**row['recipe'])
    with PhaseLogicEnv(binary, '/root/v400-data/game', out) as env:
        reset = env.reset(seed)
        assert reset == row['reset_state'] and env.reset_reply['hash'] == row['reset_hash']
        state, info = env.sequence(prefix)
        assert not info['terminated'] and env.frames == len(prefix)
        state, vector, _ = env.observe(previous, cooldown, recipe)
        save_json(out / 'comparison.json', {'source_event': event, 'actual_state': state, 'actual_native': env.status(),
                  'state_differences': {key: [event['state'][key], value] for key, value in state.items() if event['state'][key] != value},
                  'observation_max_error': float(np.max(np.abs(vector - part['features'][index]))),
                  'different_observation_indices': np.flatnonzero(vector != part['features'][index]).tolist(),
                  'sequence_seconds': info['seconds'], 'frames': len(prefix)})
        # This exported observer counter starts at the first capture in each
        # stage. Sequence captures every frame, while online collection uses2.
        # Preserve that difference; all physical/resource fields remain exact.
        differences = {key: [event['state'][key], value] for key, value in state.items() if event['state'][key] != value}
        assert set(differences).issubset({'stage_generation'}), (seed, differences)
        assert env.status() == event['native'], (seed, 'native transition flags mismatch')
        assert np.array_equal(vector, part['features'][index]), (seed, float(np.max(np.abs(vector - part['features'][index]))))
        np.save(out / 'prefix.npy', prefix)
        np.save(out / 'expected_observation.npy', vector)
        np.save(out / 'native_hashes.npy', info['hashes'])
    record = {'seed': seed, 'source': str(source), 'source_record_sha256': sha256(source / 'episode.json'),
              'trajectory_sha256': row['trajectory_sha256'], 'checkpoint_sha256': sha256(checkpoint), 'binary_sha256': sha256(binary),
              'frames': len(prefix), 'source_decisions': index, 'previous': previous, 'cooldown': cooldown,
              'state': state, 'native': event['native'], 'reset_state': reset, 'reset_hash': row['reset_hash'], 'recipe': row['recipe'],
              'prefix_sha256': sha256(out / 'prefix.npy'), 'observation_sha256': sha256(out / 'expected_observation.npy'),
              'native_hashes_sha256': sha256(out / 'native_hashes.npy'), 'sequence_seconds': info['seconds'], 'audio': env.audio,
              'observer_origin_differences': differences,
              'scope': 'all early neural actions recomputed; native replay matches every physical/resource field, native flags and all522 observations; explicitly recorded observer-relative generation origin may differ; no resource writes; training only'}
    save_json(out / 'metadata.json', record)
    print('6B prefix verified', seed, len(prefix), 'frames', info['seconds'], 'seconds', flush=True)
    return record


def main(args):
    out = args.out
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / 'runner_source.py')
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(build, [(seed, out) for seed in args.seeds]))
    save_json(out / 'manifest.json', {'prefixes': rows, 'training_roots': args.seeds,
                                     'scope': 'verified actual natural inputs for 6B-only policy modifications; final evaluation remains fully online'})
    print('all terminal prefixes verified', len(rows), 'roots', sum(r['frames'] for r in rows), 'frames', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(36000, 36016)))
    main(parser.parse_args())
