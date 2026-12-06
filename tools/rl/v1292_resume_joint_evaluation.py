"""Finish the frozen joint candidate's interrupted cold Normal evaluation."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1254_campaign_fast_rollouts import batch_campaigns
from tools.rl.v990_fast_rollout_audit import audit
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary, cleared
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256


def audit_one(job):
    source, checkpoint = job
    return audit(Path(source), Path(checkpoint), 0)


def main(args):
    args.out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    source = Path('.tmp_v1260_paired_campaign_gate_20261130')
    selected = json.loads((source / 'selection.json').read_text())
    checkpoint = Path(selected['selected'])
    candidate = next(r for r in selected['candidates'] if r['checkpoint'] == str(checkpoint))
    identity = candidate['checkpoint_sha256']
    assert sha256(checkpoint) == identity
    manifest = json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text())
    roots = manifest['training_roots']
    paused = json.loads(Path('.tmp_v1288_user_pause_20261201/readme_progress_snapshot.json').read_text(encoding='utf-8-sig'))
    frozen_rows = {r['seed']: r for r in paused['panels']['paired_campaign_training']['rows']}
    rows, sources = [], {}
    for seed in roots:
        folder = checkpoint.parent / 'training' / f'campaign-{seed}'
        if seed not in frozen_rows:
            continue
        path = folder / 'episode.json'
        assert sha256(path) == frozen_rows[seed]['sha256']
        row = json.loads(path.read_text())
        assert row['seed'] == seed and row['checkpoint_sha256'] == identity
        assert row['mode'] == 'student' and row['warm_prefix'] is None and row['start_stage'] == 0
        assert row['reset_state']['stage'] == 0 and row['observation_encoder'] == CampaignLogicEnv.encoder_label
        assert row['observation_features'] == 576
        assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
        assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages'])
        assert all(all(c[k] == 0 for k in ('musicMode', 'playSounds', 'musicVolume', 'sfxVolume')) for c in row['audio'])
        assert sha256(folder / 'trajectory.npz') == row['trajectory_sha256']
        rows.append(row)
        sources[str(seed)] = str(folder)
    assert len(rows) == 112 and sum(r['normal_cleared'] for r in rows) == 88
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {
        'checkpoint': str(checkpoint), 'checkpoint_sha256': identity, 'additional_optimizer_steps': 0,
        'source_selection_sha256': sha256(source / 'selection.json'), 'reused_complete_episodes': 112,
        'observation_encoder': CampaignLogicEnv.encoder_label,
        'scope': 'reuse exact112 complete natural cold episodes; remaining16 run anew in new paths, then cold32 development and independent audit; no final allocation',
    })
    save_json(args.out / 'reused_episodes.json', {'summary': summary(rows), 'source_episodes': sources})
    remaining = [s for s in roots if str(s) not in sources]
    new = batch_campaigns(BINARY, '/root/v400-data/game', args.out / 'training', remaining, checkpoint, RECIPE,
                          env_class=CampaignLogicEnv, inference_threads=2)
    rows.extend(new)
    for seed in remaining:
        sources[str(seed)] = str(args.out / 'training' / f'campaign-{seed}')
    assert len(rows) == len({r['seed'] for r in rows}) == 128
    training = {'episodes': rows, 'summary': summary(rows), 'source_episodes': sources, 'reused_complete_episodes': 112}
    save_json(args.out / 'training-results.json', training)
    development = None
    if training['summary']['normal_clears'] >= 86:
        seeds = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
        assert len(seeds) == 32 and not set(seeds) & set(roots)
        records = []
        for start in range(0, 32, 16):
            records.extend(batch_campaigns(BINARY, '/root/v400-data/game', args.out / 'development', seeds[start:start+16],
                checkpoint, RECIPE, env_class=CampaignLogicEnv, inference_threads=2))
            save_json(args.out / 'development-progress.json', {'summary': summary(records)})
        development = {'episodes': records, 'summary': summary(records)}
        save_json(args.out / 'development-results.json', development)
        jobs = [(str(args.out / 'development' / f'campaign-{s}'), str(checkpoint)) for s in seeds]
        with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
            checks = list(pool.map(audit_one, jobs))
        dest = args.out / 'development-audit'
        dest.mkdir()
        save_json(dest / 'verification.json', {'checkpoint_sha256': identity, 'episodes': checks,
            'decisions': sum(r['decisions'] for r in checks), 'rng_draws': 0,
            'scope': 'all32 real natural cold NN actions/rewards/native flags recomputed on CPU1thread; no new final panel'})
    save_json(args.out / 'results.json', {'checkpoint': str(checkpoint), 'checkpoint_sha256': identity,
        'training_summary': training['summary'], 'development': development, 'additional_optimizer_steps': 0,
        'qualification_ready': development is not None and development['summary']['normal_clears'] >= 30,
        'final_allocated': False, 'goal_complete': False})
    print('joint frozen continuation', training['summary']['normal_clears'], '/128 train; colddev',
          None if development is None else development['summary']['normal_clears'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
