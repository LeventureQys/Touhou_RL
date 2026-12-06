"""Observe idle startup threads without resetting or advancing game logic."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import muted_data, require_muted, sha256
from touhou_rl.v400.gym.protocol import HarnessClient

OUT = Path('.tmp_v1064_startup_thread_probe_20261130')
BINARY = Path('/root/v1004_native_phase_20261130/build/th08-sim')


def probe(index):
    folder = OUT/f'boot-{index}'
    folder.mkdir()
    audio = [muted_data(folder/'game', Path('/root/v400-data/game'))]
    client = HarnessClient(BINARY, (folder/'game').resolve(), role='shadow', timeout=240)
    samples = []
    try:
        assert client._env['SDL_AUDIODRIVER'] == 'dummy'
        client.start()
        hello = client.hello()
        assert hello['role'] == 'shadow'
        started = time.monotonic()
        stable = 0
        while time.monotonic()-started < 2:
            debug = client.debug()
            tasks = []
            for task in Path(f'/proc/{client._proc.pid}/task').iterdir():
                try:
                    tasks.append({'tid': int(task.name), 'comm': (task/'comm').read_text().strip()})
                except FileNotFoundError:
                    pass
            samples.append({'elapsed': time.monotonic()-started, 'debug': debug, 'tasks': tasks})
            assert debug['frames'] == '0' and debug['globals'] == '0' and debug['subthread'] == '0'
            stable = stable+1 if debug['threads'] == '1' else 0
            if stable >= 4:
                break
            time.sleep(.005)
        assert stable >= 4, samples
    finally:
        client.close()
        audio.append(require_muted(folder/'game'))
    record = {'index': index, 'samples': samples, 'audio': audio, 'single_thread_verified': True,
              'transient_extra_threads': any(s['debug']['threads'] != '1' for s in samples),
              'scope': 'idle startup only, no RESET/STEP/resource write or gameplay score'}
    save_json(folder/'record.json', record)
    return record


def main():
    OUT.mkdir(exist_ok=False)
    shutil.copy2(__file__, OUT/'runner_source.py')
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(probe, i) for i in range(512)]
        for future in as_completed(futures):
            rows.append(future.result())
            if len(rows) % 64 == 0:
                print('idle boot probes', len(rows), 'transients', sum(r['transient_extra_threads'] for r in rows), flush=True)
    save_json(OUT/'verification.json', {'binary_sha256': sha256(BINARY), 'boots': len(rows),
              'transient_cases': [r for r in rows if r['transient_extra_threads']],
              'all_idle_frames_zero': True, 'all_eventually_single_thread': True,
              'scope': 'startup scheduling observation, not campaign capability'})


if __name__ == '__main__':
    main()
