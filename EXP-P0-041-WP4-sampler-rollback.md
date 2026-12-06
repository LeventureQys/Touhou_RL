# EXP-P0-041 — WP4 sampler rollback and bounded 16×10

- Provider/model: DeepSeek / DeepSeek v4.1 flash
- Scope: removed the unverified Linux PID sampler implementation and its shared-dict calls from `tools/rl/v400_wsl_vec_stress.py`; preserved the original 16-instance stress workflow and prior EXP039 evidence.
- Linux PID/zombie status: **unknown**. No claim of 16 unique Linux PIDs or no zombies is made because the sampler was not verified.

## Unit test

```powershell
$env:PYTHONPATH='D:\WorkShop\Touhou_RL'; python -m pytest -p no:cacheprovider --basetemp .tmp_v400_pytest_run -q tests/test_v400_wsl_vec_stress.py
```

Exit: `0`; result: `4 passed in 0.07s`.

## Bounded real test

```powershell
$env:PYTHONPATH='D:\WorkShop\Touhou_RL'; python tools/rl/v400_wsl_vec_stress.py --binary /root/Touhou_RL/third_party/th08-rl/build/rl/th08-modern --data-dir /root/v400-data/game --instances 16 --seconds 10 --out .tmp_v400_wp4_diag_041_16x10.json
```

Exit: `0`. All 16 instances reached the 10-second deadline, `all_exit_zero=true`, `all_error_free=true`, cleanup exit `0`, and `remaining_wsl_process_lines=[]`. Raw JSON: `.tmp_v400_wp4_diag_041_16x10.json`.

The output explicitly records `linux_samples={}` and `linux_post_cleanup.status=unknown` with reason `linux_pid_sampler_disabled_unverified`.
