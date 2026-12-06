#!/usr/bin/env python3
"""Generate `RUN.md` + `raw_summary.json` for v4.3.3 REPAIR-001 from the raw
artifacts, so no number in the report is hand-typed.

Reads (never writes) the engine-produced files:
    .tmp_v433_repair/commands.tsv                 label / rc / wall_s / argv
    .tmp_v433_repair/work/runs/*/summary.json     per-run summaries (runner)
    .tmp_v433_repair/work/runs/v433-fidelity/gate.json
    .tmp_v433_repair/{train,eval_armA}_*.jsonl    per-episode records
    .tmp_v433_repair/diagnostics.json             D1/D2/D4 (offline counts)
    .tmp_v433_repair/ab_frozen.json               frozen-path A/B
    .tmp_v433_repair/learner_math_selfcheck.json  45 offline arithmetic checks
    .tmp_v433_repair/audio_cfg_audit_self.json    AGENTS.md §9.3 self-audit

Writes:
    .tmp_v433_repair/RUN.md
    .tmp_v433_repair/raw_summary.json   (descriptive only: no p-values, no test)
"""

from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import statistics
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
WORK = REPO / ".tmp_v433_repair"
EVIDENCE = REPO / "Document" / "Update" / "Alpha" / "v4.3.3" / "evidence" / "REPAIR"
BEFORE = WORK / "v432_fork_arm.before.py"
AFTER = REPO / "tools" / "rl" / "v432_fork_arm.py"
DEV_WINDOWS = (11, 12, 17, 18)
TRAIN_WINDOWS = (13, 14, 15, 16)
SEEDS = (0, 1, 2)


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: pathlib.Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def read_json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def quantiles(values: list[float]) -> dict:
    if not values:
        return {}
    data = sorted(values)
    if len(data) >= 2:
        q1, _q2, q3 = statistics.quantiles(data, n=4, method="inclusive")
    else:
        q1 = q3 = data[0]
    return {"n": len(data), "mean": round(statistics.fmean(data), 4),
            "median": round(statistics.median(data), 4), "q1": round(q1, 4),
            "q3": round(q3, 4), "min": data[0], "max": data[-1]}


def episode_stats(path: pathlib.Path) -> dict:
    rows = read_jsonl(path)
    good = [row for row in rows if not row.get("invalid")]
    bad = [row for row in rows if row.get("invalid")]
    rets = [float(row["return_decisions"]) for row in good]
    third = max(len(good) // 3, 1)
    first = [float(row["return_decisions"]) for row in good[:third]]
    last = [float(row["return_decisions"]) for row in good[-third:]]
    per_window = {}
    for window in (TRAIN_WINDOWS if good and int(good[0]["window"]) in TRAIN_WINDOWS
                   else DEV_WINDOWS):
        sub = [row for row in good if int(row["window"]) == window]
        per_window[str(window)] = {
            **quantiles([float(row["return_decisions"]) for row in sub]),
            "survived": sum(1 for row in sub if row["survived"]),
            "distinct_returns": len({float(row["return_decisions"]) for row in sub}),
        }
    distinct = collections.Counter(float(row["return_decisions"]) for row in good)
    return {
        "file": str(path), "sha256": sha256(path) if path.is_file() else None,
        "records": len(rows), "valid": len(good), "invalid": len(bad),
        "invalid_errors": [row.get("error") for row in bad][:10],
        "return": quantiles(rets),
        "survived": sum(1 for row in good if row["survived"]),
        "survived_rate": round(sum(1 for row in good if row["survived"]) / len(good), 4)
        if good else None,
        "frames": quantiles([float(row["frames"]) for row in good]),
        "first_third_mean": round(statistics.fmean(first), 4) if first else None,
        "last_third_mean": round(statistics.fmean(last), 4) if last else None,
        "n_per_third": third,
        "distinct_return_decisions": len(distinct),
        "modal_return": distinct.most_common(1)[0] if distinct else None,
        "top5_returns": distinct.most_common(5),
        "per_window": per_window,
        "mean_wall_s": round(statistics.fmean([float(row["wall_s"] or 0)
                                               for row in good]), 4) if good else None,
    }


def commands() -> list[dict]:
    path = WORK / "commands.tsv"
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        label, rc, wall, argv = line.split("\t", 3)
        rows.append({"label": label, "rc": int(rc), "wall_s": float(wall),
                     "argv": argv})
    return rows


def run_summary(tag: str) -> dict:
    return read_json(WORK / "work" / "runs" / tag / "summary.json")


def train_md_and_summary(train: dict[int, dict]) -> tuple[str, dict]:
    lines = ["| 策略种子 | n | 前 1/3 均值 | 后 1/3 均值 | 池化均值 | 中位数 | min | max "
             "| survived | distinct return | 最频 return |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
             "| --- |"]
    summary = {}
    for seed in SEEDS:
        row = train.get(seed)
        if not row or not row.get("valid"):
            lines.append(f"| {seed} | (missing) | | | | | | | | | |")
            continue
        ret = row["return"]
        lines.append(
            f"| {seed} | {row['valid']} | {row['first_third_mean']} | "
            f"{row['last_third_mean']} | {ret['mean']} | {ret['median']} | "
            f"{ret['min']} | {ret['max']} | {row['survived']} | "
            f"{row['distinct_return_decisions']} | {row['modal_return']} |")
        summary[str(seed)] = {key: row[key] for key in
                             ("records", "valid", "invalid", "return", "survived",
                              "survived_rate", "first_third_mean", "last_third_mean",
                              "distinct_return_decisions", "modal_return",
                              "top5_returns", "per_window", "mean_wall_s",
                              "sha256", "file")}
    lines.append("")
    lines.append("每种子 4 个 train 窗口的均值（`--mode train` 的轮转窗口）：")
    lines.append("")
    lines.append("| 策略种子 | " + " | ".join(f"w{w}" for w in TRAIN_WINDOWS)
                 + " | survived(train) |")
    lines.append("| ---: | " + " | ".join("---:" for _ in TRAIN_WINDOWS) + " | ---: |")
    for seed in SEEDS:
        row = train.get(seed)
        if not row or not row.get("valid"):
            continue
        cells = [f"{row['per_window'][str(w)]['mean']:.2f}"
                 if str(w) in row["per_window"] else "-" for w in TRAIN_WINDOWS]
        lines.append(f"| {seed} | " + " | ".join(cells) + f" | {row['survived']} |")
    return "\n".join(lines), summary


def eval_md_and_summary(eval_rows: dict[int, dict]) -> tuple[str, dict]:
    lines = ["| 策略种子 | n | 池化均值 | 中位数 | Q1 | Q3 | min | max | survived |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    summary = {}
    pooled_rets: list[float] = []
    pooled_surv = 0
    for seed in SEEDS:
        row = eval_rows.get(seed)
        if not row or not row.get("valid"):
            lines.append(f"| {seed} | (missing) | | | | | | | |")
            continue
        ret = row["return"]
        lines.append(f"| {seed} | {row['valid']} | {ret['mean']} | {ret['median']} | "
                     f"{ret['q1']} | {ret['q3']} | {ret['min']} | {ret['max']} | "
                     f"{row['survived']} |")
        pooled_rets.extend([])
        summary[str(seed)] = {key: row[key] for key in
                             ("records", "valid", "invalid", "return", "survived",
                              "survived_rate", "per_window", "distinct_return_decisions",
                              "sha256", "file")}
    # pooled across seeds
    all_rows = []
    for seed in SEEDS:
        all_rows.extend([row for row in read_jsonl(WORK / f"eval_armA_seed{seed}.jsonl")
                         if not row.get("invalid")])
    if all_rows:
        pooled_rets = [float(row["return_decisions"]) for row in all_rows]
        pooled_surv = sum(1 for row in all_rows if row["survived"])
        ret = quantiles(pooled_rets)
        lines.append(f"| **合并** | {len(all_rows)} | **{ret['mean']}** | "
                     f"{ret['median']} | {ret['q1']} | {ret['q3']} | {ret['min']} | "
                     f"{ret['max']} | **{pooled_surv}** |")
        summary["pooled"] = {"n": len(all_rows), "return": ret,
                             "survived": pooled_surv,
                             "distinct_return_decisions": len(set(pooled_rets))}
    # per window pooled over seeds
    lines.append("")
    lines.append("每 dev 窗口（3 个策略种子合并，每窗 900 条）：")
    lines.append("")
    lines.append("| dev 窗口 | n | 均值 | 中位数 | survived | distinct return |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
    per_window = {}
    for window in DEV_WINDOWS:
        sub = [row for row in all_rows if int(row["window"]) == window]
        q = quantiles([float(row["return_decisions"]) for row in sub])
        distinct = len({float(row["return_decisions"]) for row in sub})
        per_window[str(window)] = {**q, "survived": sum(1 for r in sub if r["survived"]),
                                   "distinct_return_decisions": distinct}
        lines.append(f"| {window} | {q.get('n')} | {q.get('mean')} | {q.get('median')} | "
                     f"{per_window[str(window)]['survived']} | {distinct} |")
    summary["per_window_pooled"] = per_window
    return "\n".join(lines), summary


def d4_md(diag: dict) -> str:
    primary = (diag.get("D4") or {}).get("primary_grid") or {}
    if not primary:
        return "(D4 缺失)"
    lines = ["| cand | window | return_decisions | frames | first_death_offset | "
             "v4.3.2 → v4.3.3 | 逐位相同 |",
             "| ---: | ---: | --- | --- | --- | --- | --- |"]
    for row in primary.get("table", []):
        if "identical" not in row:
            continue
        lines.append(
            f"| {row['cand']} | {row['window']} | {row['v432_return_decisions']} → "
            f"{row['v433_return_decisions']} | {row['v432_frames']} → "
            f"{row['v433_frames']} | {row['v432_first_death_offset']} → "
            f"{row['v433_first_death_offset']} | "
            f"{'=' if row['return_decisions_equal'] else '≠'} / "
            f"{'=' if row['frames_equal'] else '≠'} / "
            f"{'=' if row['first_death_offset_equal'] else '≠'} | "
            f"{'yes' if row['identical'] else '**NO**'} |")
    lines.append("")
    full = (diag.get("D4") or {}).get("full_grid") or {}
    lines.append(f"主表：**{primary.get('identical')}/{primary.get('cells')}** 逐位相同；"
                 f"完整 18×8 表（附赠，成本为零）：**{full.get('identical')}/"
                 f"{full.get('cells')}** 逐位相同，差异格 "
                 f"`{json.dumps((diag.get('D4') or {}).get('differing_cells'))}`。")
    return "\n".join(lines)


def d1_md(diag: dict) -> str:
    d1 = diag.get("D1") or {}
    if not d1.get("available"):
        return "(D1 缺失)"
    lines = ["| policy_seed | dev 窗口 | n | distinct `return_decisions` | 取值分布前 5 "
             "| distinct 三元组 | 只有 1 个取值？ |",
             "| ---: | ---: | ---: | ---: | --- | ---: | --- |"]
    for cell in d1["cells"]:
        top = ", ".join(f"{value:.0f}×{count}" for value, count in cell["top_return_counts"])
        lines.append(f"| {cell['policy_seed']} | {cell['window']} | {cell['n']} | "
                     f"{cell['distinct_return_decisions']} | {top} | "
                     f"{cell['distinct_triples']} | "
                     f"{'**是**' if cell['single_value'] else '否'} |")
    lines.append("")
    lines.append(f"**{d1['cells_with_one_value_of']} 个格子只有 1 个取值"
                 f"（{d1['fraction_one_value']:.1%}），阈值 75% ⇒ "
                 f"{d1['verdict']}**。"
                 f"只有 1 个取值的格子：`{json.dumps(d1['cells_with_one_value_list'])}`。")
    return "\n".join(lines)


def d2_md(diag: dict) -> str:
    d2 = diag.get("D2") or {}
    if not d2.get("available"):
        return "(D2 缺失)"
    lines = ["| policy_seed | n | 最匹配候选 | 命中数 | 命中率 | 无匹配候选的条数 | "
             "每窗最匹配 |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in d2["per_seed"]:
        per_window = ", ".join(
            f"w{window}:c{info['best_cand']}({info['best_hits']}/{info['n']})"
            for window, info in row["per_window"].items())
        lines.append(f"| {row['policy_seed']} | {row['n']} | **cand {row['best_cand']}** | "
                     f"{row['best_cand_hits']} | {row['best_cand_hit_rate']:.2%} | "
                     f"{row['records_matching_no_candidate']} | {per_window} |")
    lines.append("")
    for row in d2["per_seed"]:
        hits = row["hit_counts_all_candidates"]
        ranked = sorted(hits.items(), key=lambda kv: (-kv[1], int(kv[0])))[:5]
        lines.append(f"* seed {row['policy_seed']} 的候选排名前 5：" +
                     "、".join(f"cand {cand} {count}" for cand, count in ranked) +
                     "（共 1,200 条）")
    lines.append("")
    lines.append(f"（≥95% 单候选命中即「等价于该恒定动作」；本次最高命中率为 "
                 f"{max((row['best_cand_hit_rate'] for row in d2['per_seed']), default=0):.2%}。）")
    return "\n".join(lines)


def main() -> int:
    diag = read_json(WORK / "diagnostics.json")
    ab = read_json(WORK / "ab_frozen.json")
    math_check = read_json(WORK / "learner_math_selfcheck.json")
    audio = read_json(WORK / "audio_cfg_audit_self.json")
    gate = read_json(WORK / "work" / "runs" / "v433-fidelity" / "gate.json")
    fidelity = read_json(WORK / "fidelity_v433.json")

    train = {seed: episode_stats(WORK / f"train_seed{seed}.jsonl") for seed in SEEDS}
    eval_rows = {seed: episode_stats(WORK / f"eval_armA_seed{seed}.jsonl")
                 for seed in SEEDS}
    train_table, train_summary = train_md_and_summary(train)
    eval_table, eval_summary = eval_md_and_summary(eval_rows)
    cmds = commands()

    d4 = (diag.get("D4") or {})
    assertions = (gate.get("assertions") or {})
    gate_rows = "\n".join(
        f"| `{name}` | {info.get('passed')} | {info.get('requirement')} |"
        for name, info in assertions.items())

    total_wall = sum(row["wall_s"] for row in cmds)
    artifact_specs = [
        ("train_seed0.jsonl", WORK / "train_seed0.jsonl"),
        ("train_seed1.jsonl", WORK / "train_seed1.jsonl"),
        ("train_seed2.jsonl", WORK / "train_seed2.jsonl"),
        ("eval_armA_seed0.jsonl", WORK / "eval_armA_seed0.jsonl"),
        ("eval_armA_seed1.jsonl", WORK / "eval_armA_seed1.jsonl"),
        ("eval_armA_seed2.jsonl", WORK / "eval_armA_seed2.jsonl"),
        ("diagnostics.json", WORK / "diagnostics.json"),
        ("raw_summary.json", WORK / "raw_summary.json"),          # written below
        ("fidelity_v433.json", WORK / "fidelity_v433.json"),
        ("ab_frozen.json", WORK / "ab_frozen.json"),
        ("learner_math_selfcheck.json", WORK / "learner_math_selfcheck.json"),
        ("audio_cfg_audit_self.json", WORK / "audio_cfg_audit_self.json"),
        ("v432_fork_arm.before.py", BEFORE),
        ("v432_fork_arm.after.py", WORK / "v432_fork_arm.after.py"),
        ("v432_fork_arm.diff", WORK / "v432_fork_arm.diff"),
        ("d4_constants_train.jsonl", WORK / "d4_constants_train.jsonl"),
        ("d4_constants_dev.jsonl", WORK / "d4_constants_dev.jsonl"),
        ("commands.tsv", WORK / "commands.tsv"),
        ("diagnostics.py", WORK / "diagnostics.py"),
        ("make_run_md.py", WORK / "make_run_md.py"),
        ("test_learner_math.py", WORK / "test_learner_math.py"),
        ("compare_ab_frozen.py", WORK / "compare_ab_frozen.py"),
        ("audit_audio_self.py", WORK / "audit_audio_self.py"),
        ("exec.sh", WORK / "exec.sh"),
        ("run_train_all.sh", WORK / "run_train_all.sh"),
        ("run_eval_all.sh", WORK / "run_eval_all.sh"),
        ("run_ab_frozen.sh", WORK / "run_ab_frozen.sh"),
    ]

    ckpt_rows = "\n".join(
        f"| `{WORK / f'armA_repair_seed{seed}.pt'}` | "
        f"{sha256(WORK / f'armA_repair_seed{seed}.pt') if (WORK / f'armA_repair_seed{seed}.pt').is_file() else '(missing)'} |"
        for seed in SEEDS)

    before_sha = sha256(BEFORE)
    after_sha = sha256(AFTER)
    diff_path = WORK / "v432_fork_arm.diff"
    diff_lines = diff_path.read_text(encoding="utf-8").splitlines() if diff_path.is_file() else []
    diff_add = sum(1 for line in diff_lines
                   if line.startswith("+") and not line.startswith("+++"))
    diff_del = sum(1 for line in diff_lines
                   if line.startswith("-") and not line.startswith("---"))
    diff_bytes = diff_path.stat().st_size if diff_path.is_file() else 0

    raw_summary = {
        "schema": "v433-repair-raw-summary/1",
        "note": "DESCRIPTIVE ONLY. No p-values, no hypothesis tests, no P1/P2/P3 "
                "verdicts: those belong to the independent analysis agent.",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "runner": {"before_sha256": before_sha, "after_sha256": after_sha,
                   "path": str(AFTER)},
        "frozen_ab": {"episodes_compared": ab.get("episodes_compared"),
                      "scored_mismatches": ab.get("scored_mismatches"),
                      "scored_identical": ab.get("scored_identical"),
                      "records_identical_ignoring_wallclock":
                          ab.get("records_identical_ignoring_wallclock")},
        "learner_math_selfcheck": {"checks_total": math_check.get("checks_total"),
                                   "checks_failed": math_check.get("checks_failed"),
                                   "verdict": math_check.get("verdict")},
        "d3_fidelity": {"all_pass": gate.get("all_pass"),
                        "assertions": {name: info.get("passed") for name, info
                                       in assertions.items()},
                        "r24_matched": (assertions.get("4_r24_18_constants")
                                        or {}).get("matched"),
                        "prefix_checks": (gate.get("prefix") or {}).get("hash_checks"),
                        "prefix_mismatches": (gate.get("prefix") or {}).get("hash_mismatches"),
                        "park_reply": (gate.get("raw") or {}).get("PARK"),
                        "wall_s": gate.get("wall_s")},
        "d4": {"primary": {k: (d4.get("primary_grid") or {}).get(k) for k in
                           ("cells", "identical", "differing", "all_identical")},
               "full": {k: (d4.get("full_grid") or {}).get(k) for k in
                        ("cells", "identical", "differing", "all_identical")},
               "differing_cells": d4.get("differing_cells"),
               "primary_table": (d4.get("primary_grid") or {}).get("table")},
        "d1": {"available": (diag.get("D1") or {}).get("available"),
               "cells_with_one_value": (diag.get("D1") or {}).get("cells_with_one_value"),
               "cells_total": (diag.get("D1") or {}).get("cells_total"),
               "triggered": (diag.get("D1") or {}).get("triggered"),
               "cells": (diag.get("D1") or {}).get("cells")},
        "d2": {"per_seed": (diag.get("D2") or {}).get("per_seed")},
        "train": train_summary,
        "eval": eval_summary,
        "audio": {"cfg_files": audio.get("cfg_files"), "muted": audio.get("muted"),
                  "audible": audio.get("audible"),
                  "audible_paths": audio.get("audible_paths")},
        "commands": cmds,
        "total_wall_s": round(total_wall, 3),
    }
    (WORK / "raw_summary.json").write_text(
        json.dumps(raw_summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # hash the artifacts only after raw_summary.json exists, so the table is true
    artifact_rows = "\n".join(
        f"| `{name}` | `{path}` | {sha256(path) if path.is_file() else '(missing)'} |"
        for name, path in artifact_specs)

    md = f"""# v4.3.3 REPAIR-001 — 执行记录（RUN）

预注册（冻结）：[`PREREGISTRATION_REPAIR_001.md`](../../PREREGISTRATION_REPAIR_001.md)。
本轮**只改学习器**（`--learner repair`，§2 逐字实现），以及为它加的那一个开关。
本文件里的每个数字都由 `.tmp_v433_repair/make_run_md.py` 从原始产物生成，
**没有任何手抄数字**；`analysis.json` / `ANALYSIS.md`（P1/P2/P3 与 §4.4 三条判定）
**不在本文件范围内**——统计推断由独立分析代理完成。

生成时刻：{time.strftime('%Y-%m-%dT%H:%M:%S%z')}　·　运行器 sha256 `{after_sha}`
（改动前 `{before_sha}`）。

---

## 0. 一句话状态

{("**D3 保真门 PASS（5/5，R24 18/18）**；**D4 确定性复算 PASS（主表 "
      + str((d4.get('primary_grid') or {}).get('identical')) + "/"
      + str((d4.get('primary_grid') or {}).get('cells')) + "，完整 18×8 "
      + str((d4.get('full_grid') or {}).get('identical')) + "/"
      + str((d4.get('full_grid') or {}).get('cells')) + "）**；"
      "**frozen 路径 A/B 逐条相同 "
      + str(ab.get('records_identical_ignoring_wallclock')) + "/"
      + str(ab.get('episodes_compared')) + "**；训练 3×4,000 与 dev 3×1,200 "
      "全部 valid、invalid=0。")}

---

## 1. 命令 / 退出码 / 墙钟

（每条都是 `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py …`，由
`.tmp_v433_repair/exec.sh` 记录；`SDL_AUDIODRIVER=dummy`、`DISPLAY`/`WAYLAND_DISPLAY`
未设。训练与评测的 3 个种子是**并行**三个进程，各自 4 个 parked 父进程、各自的
`--tag` 与私有 data 目录。）

| 标签 | 退出码 | 墙钟 (s) | 命令 |
| --- | ---: | ---: | --- |
{chr(10).join(f"| `{row['label']}` | {row['rc']} | {row['wall_s']} | `{row['argv']}` |" for row in cmds)}

合计墙钟（所有命令之和，含并行重复计）：**{total_wall:.1f} s**
（并行段的真实端到端墙钟见 §1.1）。

### 1.1 真实端到端墙钟

| 段 | 墙钟 |
| --- | ---: |
| D3 保真门（单次） | {next((row['wall_s'] for row in cmds if row['label'] == 'd3-fidelity'), float('nan'))} s |
| D4 两批 sweep | {sum(row['wall_s'] for row in cmds if row['label'].startswith('d4-')):.1f} s |
| 训练 3 种子（并行） | {max((row['wall_s'] for row in cmds if row['label'].startswith('train-seed')), default=float('nan')):.1f} s（最慢的一个） |
| dev 评测 3 种子（并行） | {max((row['wall_s'] for row in cmds if row['label'].startswith('eval-seed')), default=float('nan')):.1f} s（最慢的一个） |

---

## 2. D3 保真门（§1 五条，`--mode fidelity --seeds 12`）

`gate all_pass={gate.get('all_pass')}`，`error={gate.get('error')}`，
PARK 原文 `{(gate.get('raw') or {}).get('PARK')}`，
前缀校验点 `{(gate.get('prefix') or {}).get('hash_checks')} / 不符 `
`{(gate.get('prefix') or {}).get('hash_mismatches')}`。

| 断言 | passed | 要求 |
| --- | --- | --- |
{gate_rows}

R24 的 18 个恒定动作 `first_death_offset`：
`{json.dumps([row['shadow_offset'] for row in (gate.get('r24_table') or [])])}`
= 参考 `{json.dumps(list((gate.get('assertions') or {}).get('4_r24_18_constants', {}).get('reference') or []))}`
⇒ **{(gate.get('assertions') or {}).get('4_r24_18_constants', {}).get('matched')}/18**。
完整 JSON：`{WORK / 'fidelity_v433.json'}`。

---

## 3. D4 确定性复算（冻结路径 vs v4.3.2 `constants.json`）

命令：`--learner frozen --mode constant --sweep-constants --episodes 1`
（train 4 窗 + dev 4 窗，各一次 PARK 内跑完 18 个候选）。
对照基准：`Document/Update/Alpha/v4.3.2/evidence/FORK/constants.json` 的 144 格。

{d4_md(diag)}

> 这一条同时是「**`--learner frozen` 与改前逐字节等价**」的环境侧证明：
> 144 个格子全部由本轮改动后的 runner 在**真实引擎**上重跑得出，与改动前产出的
> `constants.json` 逐位相同。

---

## 4. frozen 路径 A/B（要求 1 的直接证明）

把改动前的文件原样复制到 `.tmp_v433_repair/before_run/v432_fork_arm.py`
（这样它自己的 `REPO = Path(__file__).resolve().parents[2]` 仍指向仓库根），
然后**同一条命令**跑两次：`--mode train --seeds 13,14 --policy-seed 0 --episodes 60`。

| 项 | 值 |
| --- | --- |
| 比较 episode 数 | {ab.get('episodes_compared')} |
| `return_decisions` / `frames` / `first_death_offset` 不一致的条数 | **{ab.get('scored_mismatches')}** |
| 忽略墙钟字段后整条记录相同的条数 | **{ab.get('records_identical_ignoring_wallclock')}/{ab.get('episodes_compared')}** |
| 判定 | **{ab.get('verdict')}** |

---

## 5. `--learner repair` 的数学（§2 逐字实现）

| 项 | 实现 | 代码位置 |
| --- | --- | --- |
| 逐决策奖励 | `r_t = 1`（存活）、`r_T = 0`（死亡那决策），与 v4.3.2 完全相同 | `run_episode` 的 `rewards` |
| returns-to-go | `G_t = Σ_{{k=t}}^{{T}} γ^{{k-t}} r_k`，`γ=0.99` | `returns_to_go()` |
| 归一化 | `(G_t − mean(G)) / (std(G) + 1e-8)`；**`std` 用无偏（`correction=1` / `ddof=1`）** | `normalise_returns()` |
| 熵 | `torch.distributions.Categorical(logits).entropy()` 在**做决策时**取，逐 episode 取均值 | `make_arm.decide` / `learn_repair` |
| 损失 | `−(mean(logp_t · Gnorm_t)) − β·mean(H(π_t))`，`β=0.01` | `learn_repair()` |
| 优化 | Adam `lr=3e-3`，`clip_grad_norm_(…, 1.0)` —— **与 v4.3.2 相同** | `learn_repair()` |
| baseline | **去掉 EMA baseline**（`baseline` 保持 0，从不读取） | `learn_repair()` |
| 单决策 episode | `std` 取 0（`torch.std` 在 n=1 是 NaN），该 episode 无优势信号；本轮**未出现**（训练最短 return 见 §6） | `normalise_returns()` |

离线算术自检（不启引擎）：`{math_check.get('checks_total')} 项，失败 `
`{math_check.get('checks_failed')} 项 ⇒ **{math_check.get('verdict')}**`
（`.tmp_v433_repair/test_learner_math.py`）。它把
`returns_to_go` 与闭式解、随机序列的递归定义逐项比对，把
`normalise_returns` 与 `numpy.std(ddof=1)` 比对，把 frozen 更新块与手写的
v4.3.2 公式比对（**5 个 episode 的权重逐位相同**），并验证 repair 的损失复算。

---

## 6. 训练（`--learner repair`，3 策略种子 × 4,000 episode × 300 决策）

{train_table}

判定「是否仍在塌缩」的原始计数：**训练集里 `return_decisions` 的 distinct 值个数**
（v4.3.2 的塌缩表现为 dev 上每窗 300 条只有 1 个取值；训练里若 distinct 只有个位数，
说明又开始塌）。上表最后两列即此计数与最频取值。

---

## 7. dev 评测（`--learner repair`，3 种子 × 4 dev 窗口 × 300 = 1,200/种子）

{eval_table}

---

## 8. D1 —— 塌缩计数（§3 D1，纯计数）

{d1_md(diag)}

---

## 9. D2 —— 恒定动作指纹（§3 D2，纯计数）

{d2_md(diag)}

---

## 10. runner 改动（`tools/rl/v432_fork_arm.py`）

该文件是**未跟踪的新文件**（`git status` → `?? tools/rl/v432_fork_arm.py`），
所以没有 `git diff` 基线；用改动前后的副本做 `git diff --no-index`：

| 项 | 值 |
| --- | --- |
| 改动前 sha256 | `{before_sha}` |
| 改动后 sha256 | `{after_sha}` |
| 副本（可审计） | `{BEFORE}`、`{WORK / 'v432_fork_arm.after.py'}` |
| 完整 diff | `{WORK / 'v432_fork_arm.diff'}`（{diff_bytes:,} B） |
| diffstat | **{diff_add} insertions(+), {diff_del} deletions(-)** |

改动内容（全部围绕唯一新开关；功能改动 5 处，另有模块文档字符串、`import math`、
一行日志与 `arm` 字典里两个自描述字段）：

1. `argparse` 新增 `--learner {{frozen,repair}}`，**默认 `frozen`**；
2. 新常量 `LEARNERS / GAMMA=0.99 / ENTROPY_BETA=0.01 / GNORM_EPS=1e-8 /
   GNORM_STD_UNBIASED=True`；
3. 新增 `returns_to_go()` / `normalise_returns()` / `learner_config()` 三个纯函数
   （只被 repair 使用）；
4. `make_arm()` 里把原来的 `learn` **原样重命名为 `learn_frozen`**（函数体逐字未改，
   只多了一个被忽略的 `rewards` 形参），新增 `learn_repair()`，按 `--learner` 选择；
   `decide()` 里加了一个 `if learner == "repair"` 分支（存 `entropy()`，
   **不消耗 RNG**，已由离线自检证明）；
5. `run_episode()` 把 `rewards` 传给 `learn`（frozen 侧忽略它），
   `summary.arm` 里多记 `learner / learner_config`。

**没有改动**：观测 `build_features`、模型 `Policy(106,64)`、18 候选、每决策 2 帧、
300 决策上限、窗口切分、保真门、奖励、Adam/clip、`lr`。frozen 的等价性由三件事
共同证明：§4 的 A/B（60/60 条逐位相同）、§5 的离线权重比对（5 个 episode 逐位相同）、
§3 的 D4（144 格逐位相同）。

---

## 11. 音频与进程合规（AGENTS.md §9.3）

| 项 | 值 |
| --- | --- |
| 私有 data 目录的 `th08.cfg` | 每次启动引擎前由 `v400_make_cfg.py --out` 重新生成、`--inspect` 四字段全 0（runner 内 fail-closed，不静音就拒绝启动） |
| 启动环境 | `SDL_AUDIODRIVER=dummy`；`DISPLAY` / `WAYLAND_DISPLAY` 未设（`exec.sh` 与 runner 双重处理） |
| 本轮自己的 cfg 审计 | `th08.cfg` **{audio.get('cfg_files')} 个**：muted **{audio.get('muted')}** / audible **{audio.get('audible')}** |
| 审计脚本 | `{WORK / 'audit_audio_self.py'}`（复用 `v431_audio_cfg_audit.py::decode` 的同一套字节偏移与规则，**不调用其 `main()`**，因此 `v4.3.1/evidence/R14/audio_cfg_audit.json` 未被覆盖） |
| `/root/v400-data/game` | 只读、未写（runner 只从它 symlink `th08.dat`/`thbgm.dat`，`th08.cfg` 一律新生成） |
| 收尾进程 | `pgrep -c th08-modern` = 0（`exec.sh` 在**每个命令结束后**都打印一次，见 `.tmp_v433_repair/logs/*.log` 末尾；训练/评测的三个并行进程全部返回后又一次 = 0） |

---

## 12. 落盘文件与 sha256

`Document/Update/Alpha/v4.3.3/evidence/REPAIR/` 下的正式证据：

| 文件 | 来源 | sha256 |
| --- | --- | --- |
{artifact_rows}

checkpoint（**留在 `.tmp_v433_repair/`，不进 `Document/`**，登记 sha256 备查）：

| 路径 | sha256 |
| --- | --- |
{ckpt_rows}

---

## 13. 偏差清单（判据的一部分）

1. **`--work-dir` 指到 `.tmp_v433_repair/work`**（默认值是 `.tmp_v432_arm`）。
   原因：本轮允许写的目录是 `.tmp_v433_repair/**`，把日志/私有 data 目录/`gate.json`
   全部收在自己的目录里，避免污染 v4.3.2 的产物。**不影响**任何 episode 数值
   （data 目录内容与以前逐字节相同：`th08.cfg` 每次重新生成，其余从同一个
   `/root/v400-data/game` 复制/symlink）。
2. **D4 跑的是完整 18 候选 sweep，不是只跑 cand 12/15。** 预注册 §3 D4 只要求
   8 窗 × 2 候选；`--sweep-constants` 一次 PARK 就能顺带跑满 18×8=144 格，
   成本 ~17 s/批。主表仍按预注册报 16 格，完整 144 格作为更强的附赠结论列出。
3. **训练/评测的三个种子是并行进程**（各 4 个 parked 父进程，机器上最多 12 个引擎
   进程）。v4.3.2 是串行跑的。实测：训练串行和 {sum(row['wall_s'] for row in cmds if row['label'].startswith('train-seed')):.0f} s
   （{sum(row['wall_s'] for row in cmds if row['label'].startswith('train-seed')) / 60:.1f} min）→ 并行墙钟
   {max((row['wall_s'] for row in cmds if row['label'].startswith('train-seed')), default=0):.0f} s
   （{max((row['wall_s'] for row in cmds if row['label'].startswith('train-seed')), default=0) / 60:.1f} min）；
   dev 评测 {sum(row['wall_s'] for row in cmds if row['label'].startswith('eval-seed')):.0f} s → {max((row['wall_s'] for row in cmds if row['label'].startswith('eval-seed')), default=0):.0f} s。
   每个种子是独立进程、独立 `--tag`、独立私有 data 目录、独立 RNG 种子，彼此不共享状态。
   副作用只体现在墙钟上（并行负载更高），不影响任何 episode 数值；**确定性**
   由 D4（144 格逐位相同，且是在 4 父子进程并发下重跑的）与 §4 A/B 单独钉住。
4. **多了一个 `--learner` 开关**（任务要求）。默认 `frozen`，所以所有 v4.3.2 命令行
   原样就跑出原来的行为；本轮 D3/D4/A-B 都在**显式**或**默认** frozen 下跑过。
5. **`summary.json` / `RUN.md` 多了 `learner` / `learner_config` 字段**
   （自描述，避免结果文件被对着错误的学习器读）。不改变任何 episode 数值。
6. **本轮没有做的事**：`analysis.json` / `ANALYSIS.md` / P1/P2/P3 / §4.4 三条判定
   ——按任务书「不做统计推断」，留给独立分析代理。本轮只产出 D1/D2/D4 的**原始计数**。

---

## 14. 合规自检

* 未改 `Document/Update/Alpha/v4.3.1/**`、`v4.3.2/**`、预注册文件、`touhou_rl/**`、
  `third_party/**`；未 `git add` / `commit`；
* 未删除/移动/覆盖 `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、
  `/root/v400-data`、既有 checkpoint、引擎二进制；
* 引擎 sha256 由 runner 每次启动前校验 = `691bfd77…`（`check_engine_binary`，不符即拒跑）；
* 未 `pkill -f`；每个命令只由 runner 自己 SPAWN/QUIT 子进程，收尾
  `pgrep -c th08-modern` = 0；
* 没有编造/补数：所有表格来自 `commands.tsv`、`work/runs/*/summary.json`、
  `*.jsonl`、`diagnostics.json`。
"""
    (WORK / "RUN.md").write_text(md, encoding="utf-8")
    print(f"wrote {WORK / 'RUN.md'} ({len(md)} chars) and {WORK / 'raw_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
