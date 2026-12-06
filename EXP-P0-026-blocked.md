# EXP-P0-026 — Windows/WSL real-binary launcher gate

**Status: BLOCKED (2026-11-08, Windows host)**

## Scope

The requested minimum launcher / single-environment adapter cannot be delivered within the allowed files without changing the protocol or introducing a dependency. The available TH08 runtime artifact is a Windows PE executable, not a Linux ELF control binary, and the checkout contains no `th08-modern` or ELF harness executable.

## Reproduction evidence

Working directory: `D:\WorkShop\Touhou_RL`

1. WSL is installed and is WSL2, but the distro is stopped before invocation:

```text
wsl.exe --status
... Ubuntu
wsl.exe -l -v
* Ubuntu   Stopped   2
```

2. The only discovered game executable is:

```text
third_party/th08/build/play/th08.exe
```

Its WSL file identification is:

```text
/mnt/d/WorkShop/Touhou_RL/third_party/th08/build/play/th08.exe:
PE32 executable (GUI) Intel 80386, for MS Windows
```

The corresponding `build/rl` and `build/play` trees contain no `th08-modern`/ELF control binary.

3. Attempting to invoke this artifact from WSL with the control argument does not provide a Linux control process or protocol endpoint. The artifact is a Windows PE GUI executable; therefore it cannot serve as the requested WSL ELF target.

## Existing transport verification

The current Windows anonymous-pipe reader-thread repair remains unchanged and passes the available protocol regression suite:

```powershell
$env:PYTHONPATH='D:\WorkShop\Touhou_RL'
python -m pytest -p no:cacheprovider --basetemp .tmp_v400_pytest_run -q tests/test_v400_protocol.py
```

Result: **7 passed in 0.08s**.

No `tests/test_v400_wsl_env.py` exists in this checkout, so no additional WSL-env test can be run without creating an out-of-scope implementation/test contract.

## Blocking condition

A real Linux ELF `th08-modern --rl-control` binary (plus its Linux runtime/data contract) is required, or the upstream build must produce one. A Windows-side launcher cannot make the existing Windows PE executable into an ELF process and cannot repair a missing Linux binary. This is an external build/runtime artifact gap, not a Python protocol reader issue.
