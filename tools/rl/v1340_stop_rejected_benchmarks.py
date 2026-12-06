"""Stop only owned post-training benchmarks after cold dev cannot qualify."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json


def proc(pid):
    path = Path('/proc') / str(pid)
    try:
        stat = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        return {'pid': pid, 'ppid': int(stat[1]), 'state': stat[0], 'start': stat[19],
                'command': (path / 'cmdline').read_bytes().replace(b'\0', b' ').decode(),
                'cwd': os.readlink(path / 'cwd')}
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def same(before):
    now = proc(before['pid'])
    return now is not None and now['start'] == before['start'] and now['command'] == before['command'] and now['state'] != 'Z'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    args.out.mkdir(exist_ok=False)
    jobs = [
        (315313, 'tools/rl/v1324_incremental48_pipeline.py',
         Path('.tmp_v1338_incremental48_priority_development_20261201'),
         Path('.tmp_v1324_incremental48_preservation_gate_20261201'),
         '.tmp_v1324_incremental48_preservation_gate_20261201'),
        (433122, 'tools/rl/v1336_cpu_canonical_retained_ppo.py',
         Path('.tmp_v1339_retained_ppo_priority_development_20261201'),
         Path('.tmp_v1336_cpu_canonical_retained_ppo_20261201'),
         '.tmp_v1336_cpu_canonical_retained_ppo_20261201/evaluation'),
    ]
    report = []
    for pid, command, priority, source, child_prefix in jobs:
        development = json.loads((priority / 'development-progress.json').read_text())['summary']
        assert development['campaigns'] - development['normal_clears'] > 2
        proof = json.loads((source / 'update-audit/verification.json').read_text())
        assert proof['actual_optimizer_steps'] > 0 and proof['all_exported_tensors_equal']
        if pid == 433122:
            assert proof['actual_optimizer_steps'] == 6000 and proof['retained_action_mismatches'] == 0
        critical = [source / 'optimizer.pt', source / 'update.json', source / 'update-audit/verification.json',
                    source / ('raw_policy.ts' if pid == 315313 else 'policy.ts')]
        hashes = {str(path): digest(path) for path in critical}
        root = proc(pid)
        item = {'root_pid': pid, 'development': development, 'critical_hashes_before': hashes,
                'reason': 'fixed cold32 development already has more than2failures; stop only redundant post-update training benchmark, retain ongoing full32/audit'}
        if root is None or root['state'] == 'Z':
            item['already_terminal'] = True
            report.append(item)
            continue
        assert command in root['command'] and Path(root['cwd']).resolve() == ROOT.resolve(), root
        processes = [proc(int(p.name)) for p in Path('/proc').iterdir() if p.name.isdigit()]
        processes = [p for p in processes if p is not None]
        owned, parents = [root], {pid}
        while True:
            children = [p for p in processes if p['ppid'] in parents and p['pid'] not in parents]
            if not children:
                break
            owned.extend(children)
            parents.update(p['pid'] for p in children)
        for child in owned[1:]:
            assert (('th08-sim' in child['command'] and child_prefix in child['command'])
                    or 'multiprocessing.resource_tracker' in child['command']), child
        item['owned_processes_before'] = owned
        assert same(root)
        os.kill(pid, signal.SIGINT)
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and any(same(p) for p in owned):
            time.sleep(.1)
        terminated = []
        for child in owned:
            if same(child):
                os.kill(child['pid'], signal.SIGTERM)
                terminated.append(child['pid'])
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and any(same(p) for p in owned):
            time.sleep(.1)
        item['needed_sigterm'] = terminated
        item['remaining_owned_live'] = [p['pid'] for p in owned if same(p)]
        assert not item['remaining_owned_live'], item
        assert all(digest(Path(path)) == value for path, value in hashes.items())
        item['all_saved_updates_unchanged'] = True
        report.append(item)
        save_json(args.out / 'progress.json', {'jobs': report, 'goal_status': 'active'})
    save_json(args.out / 'verification.json', {'jobs': report, 'goal_status': 'active', 'goal_complete': False,
        'scope': 'identity/start-time/ancestry checked; no data deletion, no saved update edits, no global pause, no other controllers or final seeds touched'})
    print('rejected post-update benchmarks stopped; saved checkpoints unchanged; goal active', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
