"""Check the source baseline tool without touching repository git state."""
import importlib.util
import json
from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve().parents[2] / 'tools/rl/v376_baseline.py'


def test_baseline_snapshots_untracked_source_bytes_and_refuses_overwrite(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('baseline_fixture', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path/'repository'
    root.mkdir()
    (root/'touhou_rl').mkdir()
    (root/'touhou_rl'/'untracked.py').write_text('fixture = True\n')
    monkeypatch.setattr(module, 'ROOT', root)
    calls = []
    def run(argv, **kwargs):
        calls.append(argv)
        kwargs['stdout'].write(b'engineering git fixture\n')
        return type('Result', (), {'returncode': 0})()
    monkeypatch.setattr(module.subprocess, 'run', run)
    monkeypatch.setattr(sys, 'argv', ['baseline', '--out', str(tmp_path/'out')])
    assert module.main() == 0
    result = json.loads((tmp_path/'out/baseline.json').read_text())
    assert len(calls) == 4
    assert result['source_files'][0]['path'] == 'touhou_rl/untracked.py'
    assert result['default_training_baseline']['status'] == 'not_run'
    import pytest
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
