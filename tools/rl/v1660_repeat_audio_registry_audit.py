"""Read-only audit of private sound configurations and the retired final panel."""

import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1562_stage5_formal_development import REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from touhou_rl.training_arena.logic import sha256

EXPECTED_PANEL = 'c44f2511bb92f410a541f6b1e873cf5f511e5989370d3c074a9313abef3d5d91'
FIELDS = ('musicMode', 'playSounds', 'musicVolume', 'sfxVolume')
RUNS = {
    1650: ('seed-*/parent/game/th08.cfg', 'seed-*/independent-audit/engine-*/game/th08.cfg',
           'seed-*/parent/game/fork-private-*/th08.cfg'),
    1652: ('*/campaign-*/game/th08.cfg', 'audit/*/engine/game/th08.cfg'),
    1653: ('student/campaign-*/game/th08.cfg', 'audit/*/engine/game/th08.cfg'),
    1654: ('seed-*/parent/game/th08.cfg', 'seed-*/audit-*/game/th08.cfg',
           'seed-*/parent/game/fork-private-*/th08.cfg'),
    1655: ('seed-*/option-*/campaign-*/game/th08.cfg', 'seed-*/audit-*/engine/game/th08.cfg'),
    1657: ('option-*/campaign-*/game/th08.cfg', 'audit/engine/game/th08.cfg'),
    1658: ('shards/*/game/th08.cfg',),
    1659: ('seed-*/option-*/campaign-*/game/th08.cfg', 'seed-*/audit-*/engine/game/th08.cfg'),
}
MINIMUM = {1650: 16, 1652: 32, 1653: 8, 1654: 178, 1655: 20, 1657: 2, 1658: 4, 1659: 2}


def live_engines(folders):
    result = []
    for process in Path('/proc').glob('[0-9]*'):
        try:
            if (process / 'comm').read_text().strip() != 'th08-sim':
                continue
            cwd = (process / 'cwd').resolve(strict=True)
            if not any(cwd.is_relative_to(folder) for folder in folders):
                continue
            muted = b'SDL_AUDIODRIVER=dummy' in (process / 'environ').read_bytes().split(b'\0')
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        assert muted, str(cwd)
        result.append({'working_directory': str(cwd.relative_to(ROOT)), 'SDL_AUDIODRIVER_dummy': True})
    return sorted(result, key=lambda item: item['working_directory'])


def main(out):
    folders = {}
    for number in RUNS:
        matched = list(ROOT.glob(f'.tmp_v{number}_*_20261202'))
        assert len(matched) == (2 if number == 1655 else 1)
        folders[number] = next(p for p in matched if 'compatibility_source_archive' not in p.name)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    live = live_engines(folders.values())
    save_json(out / 'live_sample.json', {'matched_running_engines': len(live), 'engines': live})
    print('live sound sample', len(live), flush=True)
    results = {}
    for number, folder in folders.items():
        files = sorted({p for pattern in RUNS[number] for p in folder.glob(pattern)})
        assert len(files) >= MINIMUM[number], (number, len(files))
        failures = []
        for path in files:
            fields = decode(path) or {}
            if not all(fields.get(field) == 0 for field in FIELDS):
                failures.append(str(path.relative_to(ROOT)))
        results[folder.name] = {'private_configs': len(files), 'all_four_sound_fields_zero': not failures,
                                'failed_paths': failures, 'scoped_patterns': RUNS[number]}
        print(number, len(files), len(failures), flush=True)
    panel_files = {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    assert panel_files == {'panel-000.json': EXPECTED_PANEL}
    retirement = ROOT / '.tmp_v992_retired_acceptance_audit_20261130/verification.json'
    assert read(retirement)['checkpoint_sha256'] == read(REGISTRY / 'panel-000.json')['checkpoint_sha256']
    muted = all(row['all_four_sound_fields_zero'] for row in results.values())
    save_json(out / 'verification.json', {'scoped_private_configs': sum(row['private_configs'] for row in results.values()),
        'all_four_sound_fields_zero': muted, 'live_processes_matched': len(live), 'runs': results,
        'panel_files': panel_files, 'final_panel_allocations_since_retirement': 0,
        'retired_panel_audit_sha256': sha256(retirement), 'source_sha256': sha256(__file__)})
    assert muted


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
