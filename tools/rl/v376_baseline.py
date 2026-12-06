"""Record reproducible source identities without copying datasets or weights."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('new output directory required')
    # Inherit stdout via file handles: no piped child-process capture on Windows.
    a.out.mkdir(parents=True, exist_ok=False)
    git = {}
    for key, args in [('head', ['rev-parse', 'HEAD']), ('status', ['status', '--porcelain=v1']),
                      ('diff', ['diff', 'HEAD', '--binary']),
                      ('submodule', ['submodule', 'status'])]:
        dest = a.out / (key + '.txt')
        with dest.open('wb') as stream:
            code = subprocess.run(['git', *args], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT).returncode
        git[key] = dict(path=dest.name, sha256=sha(dest), exit_code=code)
    paths = []
    for base in ['touhou_rl', 'tools', 'tests', 'Document/Update/Alpha/v3.7.6']:
        for path in (ROOT / base).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and not any(x in path.parts for x in ('reports', 'evidence')) and path.suffix in ('.py', '.json', '.md'):
                paths.append(path)
    files = [{'path': p.relative_to(ROOT).as_posix(), 'sha256': sha(p), 'bytes': p.stat().st_size} for p in sorted(set(paths))]
    source_digest = hashlib.sha256(''.join(x['path'] + ':' + x['sha256'] + '\n' for x in files).encode()).hexdigest()
    baseline = ROOT / 'third_party/th08/build/rl/runs/v104-v3-E5-s7/policy.pt'
    identities = {}
    for name in ['third_party/th08/build/th08.exe', 'third_party/th08/resources/th08.exe',
                 'third_party/th08/build_fence/th08.exe', 'third_party/th08/build_fence/frame-fence-addresses.json']:
        path = ROOT / name
        identities[name] = dict(sha256=sha(path), bytes=path.stat().st_size) if path.is_file() else {'status': 'not_run'}
    obj = dict(schema='v376-source-baseline/1', python=dict(executable=sys.executable, version=sys.version),
               platform=platform.platform(), dependencies={k: importlib.metadata.version(k) for k in ['numpy','Pillow','torch','pytest']},
               git=git, source_snapshot_sha256=source_digest, source_files=files,
               default_training_baseline=dict(path=baseline.relative_to(ROOT).as_posix(), sha256=sha(baseline)) if baseline.is_file() else {'status':'not_run'},
               binaries=identities, limitations=['Source snapshot includes untracked source bytes, not just git HEAD.', 'No claim that this snapshot alone passes G0 or certifies any capability.', 'Default deployment selection is not inferred from the training baseline path.'])
    with (a.out/'baseline.json').open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({'baseline':str(a.out/'baseline.json'),'source_snapshot_sha256':source_digest}))
    return max(x['exit_code'] for x in git.values())


if __name__ == '__main__':
    raise SystemExit(main())
