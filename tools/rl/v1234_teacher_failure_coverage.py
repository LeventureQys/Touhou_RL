"""Audit coverage of all42 original failed training roots by actual teacher paths."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main():
    out = Path('.tmp_v1234_teacher_failure_coverage_20261130')
    out.mkdir(exist_ok=False)
    reference = Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json')
    old = json.loads(reference.read_text())
    expected = {r['seed'] for r in old['reference_episodes'] if not r['normal_cleared']}
    assert len(expected) == 42
    sources = []
    for name, kind in [('.tmp_v1170_resource_teacher_hashes_20261130', 'resource_only4B5'),
                       ('.tmp_v1186_expanded_resource_hashes_20261130', 'resource_only4B5'),
                       ('.tmp_v1200_full_teacher_repair_hashes_20261130', 'full_reactive')]:
        folder = Path(name)
        manifest = json.loads((folder / 'manifest.json').read_text())
        sources.extend((Path(r['source']), Path(r['verification']), kind) for r in manifest['verified_sources'])
    sources.extend([(Path('.tmp_v1154_resource_teacher_36570_20261130'),
        Path('.tmp_v1158_resource_teacher_hashes_20261130/verification.json'), 'resource_only4B5'),
        (Path('.tmp_v1194_reactive_full_teacher_36549_20261130'),
        Path('.tmp_v1198_reactive_full_teacher_hashes_20261130/verification.json'), 'full_reactive')])
    records = []
    for source, proof, kind in sources:
        row = json.loads((source / 'episode.json').read_text())
        verification = json.loads(proof.read_text())
        plan = json.loads(proof.with_name('plan.json').read_text())
        assert row['normal_cleared'] and row['end'] == 'normal_clear'
        assert row['seed'] in expected and verification['seed'] == row['seed']
        assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
        assert plan['source_record_sha256'] == sha256(source / 'episode.json')
        assert verification['all_per_frame_hashes_equal'] and verification['per_frame_mismatches'] == 0
        status = verification['native_final_status']
        assert status['cleared'] == 1 and status['supervisor'] == 9 and status['practice'] == status['retries'] == 0
        assert verification['frames'] == row['frames']
        records.append({'seed': row['seed'], 'kind': kind, 'source': str(source),
            'record_sha256': sha256(source / 'episode.json'), 'trajectory_sha256': row['trajectory_sha256'],
            'verification': str(proof), 'verification_sha256': sha256(proof), 'frames': row['frames'], 'deaths': row['deaths']})
    assert len(records) == len({r['seed'] for r in records}) == 42
    assert {r['seed'] for r in records} == expected
    save_json(out / 'verification.json', {'source_reference_manifest_sha256': sha256(reference),
        'original_failed_training_roots': 42, 'verified_teacher_success_paths': 42,
        'resource_only_paths': sum(r['kind'] == 'resource_only4B5' for r in records),
        'full_reactive_paths': sum(r['kind'] == 'full_reactive' for r in records),
        'full_input_frames': sum(r['frames'] for r in records), 'sources': sorted(records, key=lambda r: r['seed']),
        'same_frozen_policy': False, 'student_acceptance': False,
        'scope': 'coverage by multiple future-query teachers on known failed training roots only; not one frozen student, not unseen95% acceptance'})
    print('all42 original training failures have independent actual teacher clear paths', flush=True)


if __name__ == '__main__':
    main()
