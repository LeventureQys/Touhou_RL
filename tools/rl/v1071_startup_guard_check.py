"""Check idle-boundary rejection with explicit DEBUG metadata fault injection."""

import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import LogicEnv, require_muted, sha256
from touhou_rl.v400.gym.protocol import HarnessClient

OUT = Path('.tmp_v1071_startup_guard_check_20261130')
BINARY = Path('/root/v1004_native_phase_20261130/build/th08-sim')


def main():
    OUT.mkdir(exist_ok=False)
    shutil.copy2(__file__, OUT/'runner_source.py')
    shutil.copy2(ROOT/'touhou_rl/training_arena/logic.py', OUT/'logic_source.py')
    original_debug = HarnessClient.debug
    original_reset = HarnessClient.reset
    expected = json.loads(Path('.tmp_v1066_startup_cold_parity_20261130/campaign-35115/episode.json').read_text())
    rows = []
    for mode in ('transient', 'persistent', 'initial_nonidle', 'changed_during_wait'):
        native_debug, resets = [], []

        def debug(client):
            actual = original_debug(client)
            native_debug.append(dict(actual))
            injected = dict(actual)
            if mode != 'transient' or len(native_debug) <= 2:
                injected['threads'] = '2'
            if mode == 'initial_nonidle' or mode == 'changed_during_wait' and len(native_debug) > 1:
                injected['globals'] = '1'
            return injected

        def reset(client, **kwargs):
            resets.append(kwargs)
            return original_reset(client, **kwargs)

        error = None
        with LogicEnv(BINARY, '/root/v400-data/game', OUT/mode) as env:
            with patch.object(HarnessClient, 'debug', debug), patch.object(HarnessClient, 'reset', reset):
                try:
                    state = env.reset(35115)
                except RuntimeError as exc:
                    error = str(exc)
            if mode == 'transient':
                assert error is None and len(resets) >= 1
                assert state == expected['reset_state'] and env.reset_reply['hash'] == expected['reset_hash']
                observations = json.loads((env.run_dir/'startup_threads.jsonl').read_text().splitlines()[0])['observations']
                assert [row['threads'] for row in observations] == ['2', '2', '1']
            else:
                assert error is not None and not resets, (mode, error, resets)
                if mode == 'changed_during_wait':
                    assert 'startup changed outside the idle boundary' in error
            assert all(row['frames'] == '0' and row['globals'] == '0' for row in native_debug)
        audio = require_muted(env.data)
        rows.append({'mode': mode, 'native_reset_calls': len(resets), 'debug_calls': len(native_debug),
                     'error': error, 'audio': audio, 'native_debug': native_debug})
    save_json(OUT/'verification.json', {'cases': rows, 'binary_sha256': sha256(BINARY), 'passed': 4,
              'scope': 'real idle engine with explicitly injected DEBUG metadata faults; validates wrapper wait/rejection/reset identity, does not reproduce real physical threads2 or prove campaign ability'})
    print('startup guard checks4 passed; injected metadata only, no physical threads2 claim', flush=True)


if __name__ == '__main__':
    main()
