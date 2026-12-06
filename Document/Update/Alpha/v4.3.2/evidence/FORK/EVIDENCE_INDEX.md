# v4.3.2 `evidence/FORK` — 证据索引（结论 → 证据 → 生成命令 → 可复算性）

> 本索引由 `.tmp_v432_evidence/recompute_fork_evidence.py` 生成。命令列里的脚本路径与行号都指向仓库内实际存在的文件；
> WSL 侧解释器只在 `.tmp_v432_park/final2.sh:16` 等处**明写**为 `/root/v400-venv/bin/python`，其余 Python 脚本
> 自带 `sys.path` 注入（如 `fork_verify.py:33-35`）且未在产物里留下解释器路径，故命令列按脚本自身的 Usage/入口书写。

| 结论 | 证据文件（相对仓库根） | 生成命令 / 脚本（真实路径 + 行号） | 可离线复算 | 备注 |
| --- | --- | --- | --- | --- |
| 门 1：`HELLO` 回 `role=shadow`（3/3 次启动） | `.tmp_v432_fork/phase_a.json`、`.tmp_v432_fork/phase_b.json`、`evidence/FORK/smoke.json`（原始为 `.tmp_v432_fork/smoke.json`，已复制入包） | python .tmp_v432_fork/fork_verify.py --phase a；python .tmp_v432_fork/fork_verify.py --phase b；python .tmp_v432_fork/step0_setup_smoke.py | 是（读 JSON 的 `HELLO` 字段） | 不启动引擎、只需 Python |
| 门 2：`DEBUG` 回 `threads=1`（PARK 前后各一次） | `.tmp_v432_fork/phase_b.json`（`raw.DEBUG_before_park`/`raw.DEBUG_end`）、`smoke.json`、`.tmp_v432_park/park_diag.json`、`.tmp_v432_park/shadow_multipark.json` | python .tmp_v432_fork/fork_verify.py --phase b；python .tmp_v432_fork/step0_setup_smoke.py；python .tmp_v432_park/park_diag.py；python .tmp_v432_park/shadow_multipark.py | 是（读 JSON 的 `DEBUG` 字段） | 原始观测需要 WSL 引擎；重算不需要 |
| 门 3：前缀 2,166 个校验点 / 0 不符（其中 2,165 个帧 ≤ 8660，与 R24 的 restore 校验同数） | `evidence/FORK/phase_a_checks.jsonl`（本目录，原始为 `.tmp_v432_fork/phase_a_checks.jsonl`）、`.tmp_v432_fork/phase_a.json`、`.tmp_v432_fork/phase_a_frame_ms.json` | python .tmp_v432_fork/fork_verify.py --phase a | 是（逐行比 `expected`/`got`） | `expected` 列本身来自 S1c tape，重算它需要 tape（资产） |
| 门 4：R24 18 个 `first_death_offset` 18/18 相等 | `.tmp_v432_fork/phase_b.json`（`children[]`）、`evidence/FORK/phase_b_traces.jsonl`（原始为 `.tmp_v432_fork/phase_b_traces.jsonl`）、`Document/Update/Alpha/v4.3.1/evidence/R24/c4_dense.json` | python .tmp_v432_fork/fork_verify.py --phase b（第二次同命令运行的产物保存为 `phase_b_run1.*`） | 是（`children[]` × R24 `rows[]`） | 对齐键 = `cand` |
| 门 5：`PARK` 回 `OK park=1 … frame=8663` | `.tmp_v432_fork/phase_b.json`（`park`、`raw.FRAME_before_park`、`assertions_park`）、`phase_b_transcript.txt`、`.tmp_v432_park/shadow_multipark.json`、`smoke.json`、`branch_crosscheck.json` | python .tmp_v432_fork/fork_verify.py --phase b；python .tmp_v432_park/shadow_multipark.py；python .tmp_v432_fork/step0_setup_smoke.py；python .tmp_v432_fork/branch_crosscheck.py | 是（回执原文） | 无 |
| 同 mask 两次 spawn 的 hash 轨迹逐位相同（196 / 521 帧，0 diffs） | `evidence/FORK/phase_b_traces.jsonl`（20 行 = 18 主 + 2 `kind:duplicate`）、`.tmp_v432_fork/phase_b.json`（`duplicates[]`） | python .tmp_v432_fork/fork_verify.py --phase b | 是（逐元素比较 trace） | 无 |
| 跨两次独立运行重复性（run1 vs run2 offset/轨迹全同） | `.tmp_v432_fork/phase_b_run1.json`、`phase_b_traces_run1.jsonl` 与 `phase_b.json`/`phase_b_traces.jsonl` | 同一命令 `python .tmp_v432_fork/fork_verify.py --phase b` 运行两次，第一次产物改名保留为 `*_run1.*`（`make_report.py:29,47` 读它） | 是 | 无 |
| `parent_untouched`：PARK/SPAWN/CHILD 不推进父进程 | `smoke.json`（`parent_frame_after`/`HASH_after`）、`.tmp_v432_fork/phase_b.json`（`post_park_parent`）、`.tmp_v432_fork/branch_crosscheck.json` | python .tmp_v432_fork/step0_setup_smoke.py；python .tmp_v432_fork/fork_verify.py --phase b；python .tmp_v432_fork/branch_crosscheck.py | 是 | 无 |
| 成本：单帧耗时 mean/p50/p95/max（8,664 样本） | `.tmp_v432_fork/phase_a_frame_ms.json`、`.tmp_v432_fork/phase_a.json`（`frame_ms`） | python .tmp_v432_fork/fork_verify.py --phase a | 是（全量样本在盘） | 无 |
| 成本：`PARK` 0.84 ms、`SPAWN` mean 1.116 ms、child mean 0.096 s | `.tmp_v432_fork/phase_b.json`（`timings`、`park_s`、`children[].wall_s`） | python .tmp_v432_fork/fork_verify.py --phase b | 部分（park/child 可复算；spawn 只有聚合值，n 可由 transcript 复算） | per-spawn ms 未落盘 |
| 观测等价：子进程 `STATE`/`HAZARDS` ≈ R26 的 env 记录（前 200 字符全等、长度相等、`nb/nl/ne` 相等） | `.tmp_v432_fork/phase_b.json`（`observation`）、`Document/Update/Alpha/v4.3.1/evidence/R26/hazards_available.json`、`R26/hazard_probe.json` | python .tmp_v432_fork/fork_verify.py --phase b（D 段） | 部分（200 字符 + 长度 + 计数可复算；240/240 需完整回执） | 完整 12,778 字节回执未落盘 |
| 像素臂仍不可用：env 角色 `threads=5` → `ERR park-unsafe` | `.tmp_v432_park/mode_summary.json`、`env_variants.json`、`env_nodisp_maps.json`、`proc_env_display_before.txt`、`gdb_shadow_nodisplay.txt`、`proc_park_before.txt`、`client_identity.py` | python .tmp_v432_park/park_modes.py；python .tmp_v432_park/env_variants.py；python .tmp_v432_park/env_maps.py（重试：python .tmp_v432_park/env_maps_retry.py）；python .tmp_v432_park/client_identity.py | 是（线程数与 PARK 回执在 JSON 内） | `client_identity.py` 只打印，无落盘产物 |
| R24 参考真值（18 个 offset） | `Document/Update/Alpha/v4.3.1/evidence/R24/c4_dense.json` | v4.3.1 R24 dense driver（本包只读引用；`inspect_r24.py` 把 `rows` 落成 `r24_rows.json`） | 是（只读） | 本包不重跑 R24 |
| R26 参考真值（`engine_frame=8663`、240 字符 head、`nb/nl/ne`） | `Document/Update/Alpha/v4.3.1/evidence/R26/hazards_available.json`、`hazard_probe.json` | v4.3.1 R26 probe（只读引用） | 是（只读） | 本包不重跑 R26 |
| R28 参考真值（9 窗口筛选、4/4 切分；预注册 §3.1 的窗口表） | `Document/Update/Alpha/v4.3.1/evidence/R28/screen_split.json` | v4.3.1 R28 screen（只读引用） | 是（只读） | 本包不重跑 R28 |
| 音频静音（AGENTS.md §9.3） | `.tmp_v432_fork/audio_cfg_audit_self.json`、`.tmp_v432_park/gdb_shadow_nodisplay.txt`（`cfg.musicMode=0` 等） | python .tmp_v432_fork/step0_setup_smoke.py（生成静音 cfg）；python .tmp_v432_fork/audit_audio.py；bash .tmp_v432_park/final2.sh（其中调用 audio_audit.py，写 audio_audit/audio_cfg_audit.json） | 是（解码结果已落盘） | 本包未重新解码 cfg 字节（cfg 不在证据包内） |
| `BRANCH` 独立路径与 SPAWN 子进程轨迹相同（cand0 196 帧 / cand15 300 帧，0 差异） | `.tmp_v432_fork/branch_crosscheck.json`、`branch_transcript.txt` | python .tmp_v432_fork/branch_crosscheck.py | 是（回执内的 trace 与 phase_b trace 比较） | 本包只引用其聚合结论 |
| 差异清单（3 条）与不可复算项（4 条） | 本节 §13（`FIDELITY.md`）、`FIDELITY.json` 的 `discrepancies`/`limitations` | python .tmp_v432_evidence/recompute_fork_evidence.py | 是 | 全部由脚本对比得出 |

## 目录内文件

| 文件 | 来源 | 说明 |
| --- | --- | --- |
| `FIDELITY.md` | 本包生成 | 五条门的结论、重算依据、原始指针；18 项对照表；成本表；PARK=8663 说明；差异清单 |
| `FIDELITY.json` | 本包生成 | 机读汇总（schema `v432-fork-fidelity/1`），含 `source_sha256`（61 个输入文件） |
| `EVIDENCE_INDEX.md` | 本包生成 | 本文件 |
| `phase_a_checks.jsonl` | `.tmp_v432_fork/phase_a_checks.jsonl` 的逐字节副本（220514 字节，2166 行） | sha256 `3e1eb00fe71a699be3a5c8d0f30584ce83c634741fb6e324ad095e63cc2db79d` |
| `phase_b_traces.jsonl` | `.tmp_v432_fork/phase_b_traces.jsonl` 的逐字节副本（106994 字节，20 行） | sha256 `ffee73df838abe8ba21d06b65e124257e5652a880a99403d1da248adc3120166` |
| `smoke.json` | `.tmp_v432_fork/smoke.json` 的逐字节副本（2045 字节） | sha256 `16a9fd08f0933f0bb5fda9d15606037bb86d6e46cc3a876fe098fefb8e96f5f5` |

## 重算命令（离线，不需要引擎/WSL）

```powershell
python .tmp_v432_evidence/recompute_fork_evidence.py
```

脚本只读原始 JSON/JSONL，只写 `Document/Update/Alpha/v4.3.2/evidence/FORK/**` 与 `.tmp_v432_evidence/**`；
日志 `recompute.log`，复制哈希 `copy_sha256.json`。

*生成于 2026-11-21T05:24:21Z（UTC）。*
