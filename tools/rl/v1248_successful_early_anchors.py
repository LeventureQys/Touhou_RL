"""Cover safe states from complete original-policy training wins, without dev/final data."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl import v1148_dual_collision_features as replay
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from touhou_rl.training_arena.logic import sha256

OUT = Path('.tmp_v1248_successful_early_anchors_20261130')
replay.OUT = OUT


def main():
    OUT.mkdir(exist_ok=False)
    (OUT / 'shards').mkdir()
    shutil.copy2(__file__, OUT / 'runner_source.py')
    meta = json.loads(Path('.tmp_v1141_collision_labels_20261130/manifest.json').read_text())
    development = set(json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'])
    jobs, records = [], []
    for item in meta['baseline_sources']:
        source = Path(item['source'])
        row = json.loads((source / 'episode.json').read_text())
        assert row['seed'] < 38000 and row['seed'] not in development
        assert sha256(source / 'episode.json') == item['record_sha256']
        assert row['checkpoint_sha256'] == sha256(REFERENCE)
        assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
        if not row['normal_cleared']:
            continue
        with np.load(source / 'trajectory.npz', allow_pickle=False) as data:
            x = data['features'].copy()
            deaths = data['native_deaths_delta'].copy()
        assert x.shape[1] == 522
        dying = np.r_[x[1:, 10] > .5, row['final_state']['player_state'] == 2]
        bombs = np.r_[x[1:, 3] * 8, row['final_state']['bombs_remaining']]
        fatal = (((x[:, 8] > .5) | (x[:, 11] > .5)) & dying & (bombs <= 0)) | (deaths > 0)
        total = np.r_[0, np.cumsum(fatal)]
        indices = np.arange(2, max(2, len(x)-48+1))
        eligible = (((x[indices, 164] > .5) | (x[indices, 165] > .5)) & (x[indices, 8] > .5)
                    & (x[indices, 3] == 0) & (total[indices+48] == total[indices]))
        available = indices[eligible]
        if not len(available):
            continue
        chosen = available[np.linspace(0, len(available)-1, min(1024, len(available))).astype(int)]
        label = f"safe-early-win-{row['seed']}"
        jobs.append((label, source, chosen, x[chosen]))
        records.append({'seed': row['seed'], 'source': str(source), 'source_record_sha256': item['record_sha256'],
                        'rows': len(chosen), 'all_safe96_rows': len(available)})
    assert len({r['seed'] for r in records}) == len(records) > 80
    save_json(OUT / 'plan.json', {'sources': records, 'reference_sha256': sha256(REFERENCE),
        'scope': '4B/5 PS0 Bomb0 successful training roots only; next96 native frames free of zeroBomb contact and counted death; up to1024 evenly spaced states per full win; actual576 replay; no dev/final'})
    paths = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        pending = [pool.submit(replay.attach, job) for job in jobs]
        for future in as_completed(pending):
            label, path = future.result()
            paths[label] = path
            save_json(OUT / 'progress.json', {'completed': len(paths), 'total': len(jobs)})
    arrays = []
    for label, _, _, expected in jobs:
        with np.load(paths[label], allow_pickle=False) as data:
            values = data['features'].copy()
        assert np.array_equal(values[:, :522], expected)
        arrays.append(values)
    anchors = np.concatenate(arrays)
    np.savez_compressed(OUT / 'anchors.npz', features=anchors)
    save_json(OUT / 'manifest.json', {'sources': records, 'rows': len(anchors), 'anchors_sha256': sha256(OUT / 'anchors.npz'),
        'reference_sha256': sha256(REFERENCE), 'features': 576, 'all_peeks_zero_advance': True,
        'scope': 'independently replayed current features from native96-safe states in known training wins; action-preservation labels only, not held-out capability'})
    print('successful early training win anchors verified', len(records), len(anchors), flush=True)


if __name__ == '__main__':
    main()
