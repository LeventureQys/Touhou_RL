"""Profile one complete real query and verify it reproduces prior native results."""
import argparse
import cProfile
import json
from pathlib import Path
import pstats
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1412_lastlife_counterfactuals import collect_query, PHI
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    original = json.loads((args.query / 'verification.json').read_text())
    source = Path(original['source']); row = json.loads((source / 'episode.json').read_text())
    assert sha256(source / 'episode.json') == original['source_record_sha256']
    assert sha256(source / 'trajectory.npz') == original['source_trajectory_sha256']
    assert sha256(args.query / 'trace.npz') == original['trace_sha256']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as d:
        arrays = {k: d[k].copy() for k in ('features', 'action', 'mask', 'frame', 'stage', 'option', 'option_decision', 'native_deaths_delta')}
    model = torch.jit.load(str(PHI)).eval()
    profile = cProfile.Profile(); began = time.perf_counter(); profile.enable()
    x, score, record = collect_query(source, row, arrays, original['source_index'], model, args.out / 'query', 48)
    profile.disable(); elapsed = time.perf_counter() - began
    profile.dump_stats(str(args.out / 'query.prof'))
    with (args.out / 'profile.txt').open('w') as stream:
        pstats.Stats(profile, stream=stream).strip_dirs().sort_stats('cumtime').print_stats(35)
    with np.load(args.query / 'trace.npz', allow_pickle=False) as old, np.load(args.out / 'query' / 'trace.npz', allow_pickle=False) as new:
        assert old.files == new.files
        assert all(np.array_equal(old[k], new[k]) for k in old.files)
    result = {'source_query': str(args.query), 'source_query_sha256': sha256(args.query / 'verification.json'),
        'profiled_query_sha256': sha256(args.out / 'query' / 'verification.json'), 'seconds': elapsed,
        'all_actual37_traces_equal': True, 'parent_hash_unchanged': record['parent_hash_unchanged'],
        'two_independent_native576_replays': len(record['independent_cases']) == 2,
        'data_rows_added_to_training': 0, 'actual_new_gradient_updates': 0,
        'scope': 'repeated known actual query for timing attribution, not new training or capability evidence', 'goal_complete': False}
    save_json(args.out / 'verification.json', result)
    print('actual complete native37 query profiled', elapsed, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('query', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    main(p.parse_args())
