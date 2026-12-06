"""Export real 6B teacher decisions across three training seeds and resource levels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl import v1620_reactive_teacher_action_data as labels
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from touhou_rl.training_arena.logic import sha256


def main(args):
    identity()
    pilot = labels.read(args.pilot / 'verification.json')
    extra = labels.read(args.extra / 'verification.json')
    assert pilot['training_only'] and extra['training_only'] and extra['actual_roots'] == 2
    row = next(row for row in pilot['rows'] if row['takeover_stage'] == 7)
    assert row['native_clear'] and row['6B_entry_lives_Bomb'] == [1, 2]
    cases = [(args.pilot / 'takeover-7', {'seed': 38605, **row})]
    cases += [(args.extra / f"seed-{row['seed']}", row) for row in extra['rows']]
    evidence = [args.pilot / 'verification.json', args.extra / 'verification.json']
    if args.additional is not None:
        more = labels.read(args.additional / 'verification.json')
        assert more['training_only'] and more['actual_roots'] == 4
        assert {row['seed'] for row in more['rows']} == {38906, 38907, 38911, 38912}
        cases += [(args.additional / f"seed-{row['seed']}", row) for row in more['rows']]
        evidence.append(args.additional / 'verification.json')
    seeds = {row['seed'] for _, row in cases}
    protected = set(labels.read(args.fit / 'plan.json')['protected_never_gradient'])
    assert len(seeds) == len(cases) and {38603, 38605, 38607}.issubset(seeds) and seeds.isdisjoint(protected)
    for source, row in cases:
        proof = source / 'independent-audit' / 'verification.json'
        assert sha256(proof) == row['replay_sha256']
        native = labels.read(proof)['native_final_status']
        assert native['practice'] == native['retries'] == 0
        assert row['native_clear'] == bool(native['cleared'] and native['supervisor'] == 9)

    out = args.out
    out.mkdir(exist_ok=False)
    for path in (Path(__file__), Path(labels.__file__), Path(labels.replay.__file__)):
        shutil.copy2(path, out / path.name)
    save_json(out / 'plan.json', {'training_only': True, 'seeds': sorted(seeds), 'stage': 7,
              'teacher_proofs': {str(p): sha256(p) for p in evidence},
              'protection_proof_sha256': sha256(args.fit / 'plan.json'), 'binary_sha256': sha256(BINARY), 'Phi_sha256': sha256(REFERENCE),
              'source_sha256': sha256(__file__), 'gather_sha256': sha256(labels.__file__),
              'geometry_replay_sha256': sha256(labels.replay.__file__), 'SDL_AUDIODRIVER': 'dummy',
              'native_horizon_frames': 96, 'geometry': 'current 576 observations with danger geometry on mobile positive-Bomb states and zero-Bomb states',
              'future_label_scope': 'native short branches and separate teacher episode terminal outcome; neither becomes model input'})

    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        tasks = [pool.submit(labels.gather, (source, out, {**row, 'independent_replay_sha256': row['replay_sha256']}),
                             seeds, retain_geometry_with_bombs=True) for source, row in cases]
        shards = [task.result() for task in tasks]
    data = {key: np.concatenate([part[key] for part in shards]) for key in shards[0]}
    assert set(data['seed']) == seeds and np.all(data['stage'] == 7)
    data['teacher_campaign_clear'] = np.isin(data['seed'], [row['seed'] for _, row in cases if row['native_clear']])
    file = out / 'local_actions.npz'
    np.savez_compressed(file, **data)
    configs = list(out.glob('shards/*/game/th08.cfg'))
    assert len(configs) == len(seeds)
    for cfg in configs:
        fields = decode(cfg)
        assert all(fields.get(k) == 0 for k in FIELDS), cfg
    selected = data['teacher_selected_action']
    positive = data['features'][:, 3] > 0
    result = {'training_only': True, 'seeds': sorted(seeds), 'gradient_updates': 0, 'actual_origins': len(selected),
              'actual_positive_Bomb_origins': int(positive.sum()), 'actual_short_native_queries': data['physical_action'].size,
              'actual_committed_repairs': int((selected >= 0).sum()),
              'actual_committed_Bomb_repair_origins': int(((selected >= 0) & (selected % 2 != 0)).sum()),
              'teacher_full_clear_roots': sorted(set(data['seed'][data['teacher_campaign_clear']].tolist())),
              'private_audio_configs_muted': len(configs), 'data_sha256': sha256(file),
              'per_seed_origins': {str(seed): int((data['seed'] == seed).sum()) for seed in sorted(seeds)}}
    if args.additional is not None:
        torch.set_num_threads(2)
        phi = torch.jit.load(str(REFERENCE)).eval()
        best = canonical_prior(phi, data['features']).argmax(axis=1)
        held = (selected == best) & (selected % 2 == 0) & ~positive
        hold_choices = data['physical_action'][held] == selected[held, None]
        assert np.all(hold_choices.sum(axis=1) == 1)
        native = data['native_first_fatal_step'][held]
        chosen = native[hold_choices]
        result['teacher_selected_hold_current_Phi'] = int(held.sum())
        result['hold_current_Phi_avoided_first32f_fatal'] = int(((native[:, 0] < 16) & (chosen >= 16)).sum())
        result['hold_current_Phi_roots'] = sorted(set(data['seed'][held].tolist()))
    save_json(out / 'verification.json', result)
    print('6B low-stock training labels', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pilot', 'extra', 'fit', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--additional', type=Path)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
