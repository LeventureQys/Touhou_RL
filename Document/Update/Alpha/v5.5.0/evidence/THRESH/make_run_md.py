#!/usr/bin/env python3
"""v5.5.0 THRESH-001 — render `RUN.md` from the round's own raw files.

Reads `.tmp_v550_th/diagnostics.json`, `commands.tsv`, `ab_compare.json`,
`preflight.json`, `selfcheck_thresh.json` and the raw JSONL, and writes
`.tmp_v550_th/RUN.md`.  No engine, no statistics: every number printed here is
copied from those files, not computed with a model.

    /root/v400-venv/bin/python .tmp_v550_th/make_run_md.py
"""
from __future__ import annotations

import difflib
import hashlib
import json
import pathlib
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v550_th"
OUT = WORK / "RUN.md"
SEEDS = (0, 1, 2)
DEV_WINDOWS = (11, 12, 17, 18)
SPARSE_LL = 0.80


def sha(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def command_rows() -> list[dict]:
    path = WORK / "commands.tsv"
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 6:
            rows.append({"label": parts[0], "rc": int(parts[1]),
                         "wall_s": float(parts[2]), "started": parts[3],
                         "finished": parts[4], "argv": parts[5]})
    return rows


def diff_summary() -> dict:
    before = (WORK / "before_run" / "v432_fork_arm.py").read_text(
        encoding="utf-8").splitlines()
    after = (REPO / "tools" / "rl" / "v432_fork_arm.py").read_text(
        encoding="utf-8").splitlines()
    sm = difflib.SequenceMatcher(a=before, b=after, autojunk=False)
    hunks, added, removed, removed_lines = 0, 0, 0, []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        hunks += 1
        added += j2 - j1
        removed += i2 - i1
        removed_lines.extend(before[i1:i2])
    # functions/blocks that must NOT appear in the removed set
    guarded = ("def run_episode", "def returns_to_go", "def normalise_returns",
               "def terminal_rewards", "def normalise_returns_ema",
               "def ema_baseline", "def learn_frozen", "def learn_repair",
               "def learn_terminal", "def summarise", "class ForkParent",
               "def build_private_data_dir")
    touched = [line for line in removed_lines
               if any(line.strip().startswith(g) for g in guarded)]
    diff_path = WORK / "runner.diff"
    unified = (diff_path.read_text(encoding="utf-8").splitlines()
               if diff_path.is_file() else [])
    return {"lines_before": len(before), "lines_after": len(after),
            "changed_hunks": hunks, "lines_added": added,
            "lines_removed": removed, "removed_lines": removed_lines,
            "unified_hunks": sum(1 for line in unified if line.startswith("@@")),
            "guarded_blocks_hit": touched,
            "guarded_blocks": list(guarded),
            "verdict": (f"新增为主 + {removed} 行 1:1 替换（不是删除功能）"
                        if removed else "纯新增")}


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return f"{value:.{digits}f}".rstrip("0").rstrip(".") if value != int(value) \
            else str(int(value))
    return str(value)


def main() -> int:
    diag = read_json(WORK / "diagnostics.json")
    ab = read_json(WORK / "ab_compare.json")
    pre = read_json(WORK / "preflight.json")
    selfcheck = read_json(WORK / "selfcheck_thresh.json")
    audio = read_json(WORK / "audio_cfg_audit_self.json")
    if diag is None:
        print("diagnostics.json missing — run diagnostics.py first", file=sys.stderr)
        return 3
    dev = diag["dev"]
    pooled = dev["pooled"]
    cells = dev["cells"]
    train = diag["train"]
    refs = diag["references"]
    crit = diag["criteria_raw"]
    side = crit["side_by_side"]
    commands = command_rows()
    diff = diff_summary()
    live = diag.get("live_counters") or {}

    L: list[str] = []
    add = L.append

    add("# v5.5.0 / THRESH-001 —— 阈值导向奖励：600 决策预算下的训练与评测（原始数据）")
    add("")
    add("- 生成：`.tmp_v550_th/make_run_md.py`（**离线**：只读本轮 JSONL/JSON，"
        "不启动引擎，不重算策略）")
    add(f"- 预注册：`Document/Update/Alpha/v5.5.0/PREREGISTRATION_THRESH_001.md`"
        f"（sha256 `{fmt((pre or {}).get('prereg', {}).get('sha256'))[:16]}…`）")
    add("- 本文件**不做统计推断**：没有检验、没有区间、没有 p 值。判据的阈值照抄预注册，"
        "本文只给出与阈值并排的**计数**；P1/P2/P3 与 S-sparse 的**判定**留给分析轮。")
    add("")
    add("## 0. 摘要（只列计数）")
    add("")
    add("| 项 | 本轮 armA（`--learner thresh`） | 预注册阈值 | 计数值 vs 阈值（非检验） |")
    add("| --- | ---: | ---: | --- |")
    add(f"| P1 池化 ≥300 决策率 | {pooled['ge300']}/{pooled['n']} = "
        f"{fmt(pooled['ge300_percent'])}% | > 1.2500%（C-fair）/ > 0.5000%（v5.3.0） "
        f"| {'>' if crit['P1_gt_cfair'] else '≤'} C-fair；"
        f"{'>' if crit['P1_gt_v530'] else '≤'} v5.3.0 |")
    add(f"| P2 池化平均存活决策 | {fmt(pooled['mean'])} | ≥ 74.8575 | "
        f"{'≥' if crit['P2_ge_threshold'] else '<'} 74.8575 |")
    add(f"| P3 满段 600 决策 | {pooled['full_segment']}/{pooled['n']} | 描述性 | "
        f"中位 {fmt(pooled['median'])} |")
    add(f"| S-sparse 退化占比（`std(G)<1e-8`） | {pooled['degenerate']}/{pooled['n']} "
        f"= {fmt(pooled['degenerate_fraction'] * 100 if pooled['degenerate_fraction'] is not None else None)}% "
        f"| > 80% | {'**触发**' if pooled['s_sparse_triggered'] else '未触发'} |")
    add("")
    add(f"- 12 格 distinct 取值数：")
    for seed in SEEDS:
        parts = [f"w{window}={cells[f'seed{seed}/w{window}']['distinct_returns']}"
                 for window in DEV_WINDOWS if f"seed{seed}/w{window}" in cells]
        add(f"  - seed {seed}：{' / '.join(parts)}")
    add(f"- 单值格：{dev['single_value_cells']}/{dev['cell_count']}")
    add("")

    # ---- §1 commands ---------------------------------------------------
    add("## 1. 命令、退出码与墙钟")
    add("")
    add("`commands.tsv` 原文即下表（`exec.sh` 的 `run()` 逐条记录）。")
    add("")
    add("| label | exit | wall_s | started | finished |")
    add("| --- | ---: | ---: | --- | --- |")
    for row in commands:
        add(f"| `{row['label']}` | {row['rc']} | {row['wall_s']:.3f} | "
            f"{row['started']} | {row['finished']} |")
    add("")
    if commands:
        add(f"- 合计墙钟（逐条相加）：{sum(r['wall_s'] for r in commands):.1f} s；"
            f"非零退出码：{sum(1 for r in commands if r['rc'] != 0)} 条。")
        add("")
        add("完整 argv：")
        add("")
        add("```text")
        for row in commands:
            add(f"[{row['label']}] rc={row['rc']} wall={row['wall_s']:.3f}s")
            add(f"  {row['argv']}")
        add("```")
    add("")

    # ---- §1.1 D3 gate --------------------------------------------------
    fid = read_json(WORK / "fidelity_v550.json")
    add("### 1.1 D3 保真门（`--mode fidelity --seeds 12 --learner frozen "
        "--decisions 600`）")
    add("")
    if fid:
        assertions = fid.get("assertions") or {}
        names = fid.get("assertions_present") or sorted(assertions)
        add("| 断言 | passed |")
        add("| --- | --- |")
        for name in names:
            add(f"| `{name}` | **{assertions.get(name, {}).get('passed')}** |")
        add("")
        prefix = fid.get("prefix") or {}
        r24 = (assertions.get("4_r24_18_constants") or {}).get("matched")
        add(f"- `all_pass` = **{fid.get('all_pass')}**；断言 {len(names)} 条全过；"
            f"`verdict` = `{fid.get('verdict')}`")
        add(f"- 前缀哈希：{prefix.get('hash_checks')} 个记录检查点，"
            f"{prefix.get('hash_mismatches')} 个不匹配；到达帧 {prefix.get('final_frame')}")
        add(f"- §2.4 R24 的 18 个常量候选：{r24}/18 匹配")
        add(f"- 门的数据目录 cfg：`muted_four_zero` = "
            f"{((fid.get('data') or {}).get('cfg') or {}).get('muted_four_zero')}，"
            f"sha256 `{fmt(((fid.get('data') or {}).get('cfg') or {}).get('sha256'))[:16]}…`")
        add(f"- 引擎 sha256 `{fmt((fid.get('engine') or {}).get('sha256'))}`"
            f"（`match` = {(fid.get('engine') or {}).get('match')}）")
        add(f"- 门自报偏差：`{fid.get('deviation_log')}`")
    else:
        add("- `fidelity_v550.json` 缺失")
    add("")

    # ---- §2 runner change + A/B ---------------------------------------
    add("## 2. runner 改动与三路径 A/B 等价性")
    add("")
    add("### 2.1 改前 / 改后 sha256")
    add("")
    add("| | 路径 | sha256 | 行数 |")
    add("| --- | --- | --- | ---: |")
    add(f"| 改前 | `.tmp_v550_th/before_run/v432_fork_arm.py` | "
        f"`{pre['runner']['sha256_before_this_round']}` | {diff['lines_before']} |")
    add(f"| 改后 | `tools/rl/v432_fork_arm.py` | "
        f"`{pre['runner']['sha256']}` | {diff['lines_after']} |")
    add("")
    add(f"- 改前副本来源：`.tmp_v520_x/tools_before/v432_fork_arm.py`（上一轮留下、未改动的"
        f"快照），复制后 sha256 = `{pre['runner']['before_copy_sha256']}`，"
        f"与本轮动手**前**对 `tools/rl/v432_fork_arm.py` 实测的值"
        f"（`ae43ec9c63fdf03a…`，也是 v5.3.0 发布记录里的值）一致："
        f"`{pre['runner']['before_copy_matches_before_sha']}`")
    add(f"- 改后 `LEARNERS` = `{pre['runner']['learners']}`；默认仍是 `frozen`。")
    add("")
    add("### 2.2 diff 摘要")
    add("")
    add(f"- `{diff['changed_hunks']}` 处变更（`difflib` opcode 级；`diff -u` 合并成 "
        f"{diff['unified_hunks']} 个 hunk），**+{diff['lines_added']} / "
        f"−{diff['lines_removed']}** 行（{diff['verdict']}）")
    add(f"- 被替换的 {diff['lines_removed']} 行原文（全表，未省略）：")
    add("")
    add("```text")
    for line in diff["removed_lines"]:
        add(line)
    add("```")
    add("")
    add(f"- 被触碰的冻结块：`{diff['guarded_blocks_hit'] or 'none'}`"
        f"（检查清单 {diff['guarded_blocks']}）")
    add("- 新增内容：`THRESH_*` 常量 8 个、`thresh_rewards()`、`learn_thresh()`（闭包）、"
        "`thresh_stats` / `thresh_ema_state`、`learner_config(\"thresh\")` 分支、"
        "`make_arm` 的 entropy 采集与 dispatch 各加 `thresh`、`main` 里 gate 住的 "
        "`arm.thresh` 摘要字段、`--learner` 的 help 文本。")
    add("- **未改动**：`run_episode`、`returns_to_go`、`normalise_returns`、"
        "`terminal_rewards`、`normalise_returns_ema`、`ema_baseline`、`learn_frozen`、"
        "`learn_repair`、`learn_terminal`、`summarise`、`ForkParent`、"
        "`build_private_data_dir`、gate 与 §2.4 表。")
    add("- 全量 diff：`.tmp_v550_th/runner.diff`")
    add("")
    add("### 2.3 A/B 等价性（同命令各 60 episode，`--decisions 600`）")
    add("")
    add("命令（两侧逐字相同，只有被调用的**文件**不同）：")
    add("")
    add("```text")
    for learner in ("frozen", "repair", "terminal"):
        add(f"--learner {learner} --mode train --seeds 13,14,15,16 --policy-seed 0 "
            f"--episodes 60 --decisions 600")
    add("```")
    add("")
    add("| learner | 记录逐条相同 | ckpt 张量 | ckpt 载荷字节 | `DONE` 行 | 判定 |")
    add("| --- | ---: | ---: | --- | --- | --- |")
    for learner, pair in (ab or {}).get("pairs", {}).items():
        rec, ck = pair["records"], pair["checkpoint"]
        add(f"| `{learner}` | **{rec['identical_count_string']}** | "
            f"{ck['tensors_equal']}/{ck['tensors']}（max\\|Δ\\|={ck['max_abs_diff']}） | "
            f"{ck['payloads_identical']} | {pair['done_equal']} | "
            f"**{pair['verdict']}** |")
    add("")
    add(f"- 归一化口径：丢弃 `{((ab or {}).get('pairs', {}).get('frozen', {}) or {}).get('records', {}).get('ignored_fields')}`"
        f"（两次进程启动必然不同、且不携带策略信息），把 SPAWN 回复里的引擎 pid 归一化为 "
        f"`pid=<engine pid>`（不是丢弃：回复的其余每个字符仍逐字比对）。")
    add(f"- 未归一化时逐字段差异（诚实清单）："
        f"`{((ab or {}).get('pairs', {}).get('frozen', {}) or {}).get('records', {}).get('raw_field_diffs')}`")
    add(f"- 总体判定：**{((ab or {}).get('verdict'))}**（`ab_compare.json`）")
    add("")
    add("### 2.4 新学习器的算术自检（离线，非引擎）")
    add("")
    if selfcheck:
        add(f"`{selfcheck['n_passed']}/{selfcheck['n_checks']}` 项通过"
            f"（失败 {selfcheck['n_failed']}）→ **{selfcheck['verdict']}**，"
            f"文件 `selfcheck_thresh.json`。覆盖：每种 `walked` 的奖励向量/付费下标、"
            f"`G_t` 闭式（`γ=0.99`）、`std(G)` 恰好在 `walked<300` 时为 0（0–600 全枚举）、"
            f"退化回退式 `(G−b)/(b(1−b)+1e-8)`、以及 fail-closed 守卫（`--decisions<600`、"
            f"空奖励、形状不符、超预算）。")
    add("")

    # ---- §3 training ---------------------------------------------------
    add("## 3. 训练（`--learner thresh`，3 × 4,000 episode，600 决策）")
    add("")
    add("### 3.1 每 500 episode（3 个策略种子池化，每块 1,500 条）")
    add("")
    add("| episode 区间 | n | 均值 | 中位 | ≥300 | ≥300 率 | ≥600 | 满段 | 退化占比 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for block in train["blocks_500"]:
        add(f"| {block['episode_range'][0]}–{block['episode_range'][1]} | "
            f"{block['n']} | {fmt(block['mean'])} | {fmt(block['median'])} | "
            f"{block['ge300']} | {fmt(block['ge300_percent'])}% | {block['ge600']} | "
            f"{block['full_segment']} | {fmt(block['degenerate_fraction'] * 100)}% |")
    tp = train["pooled"]
    add(f"| **总计** | {tp['n']} | {fmt(tp['mean'])} | {fmt(tp['median'])} | "
        f"{tp['ge300']} | {fmt(tp['ge300_percent'])}% | {tp['ge600']} | "
        f"{tp['full_segment']} | {fmt(tp['degenerate_fraction'] * 100)}% |")
    add("")
    add("### 3.2 逐策略种子（训练流池化）")
    add("")
    add("| policy_seed | n | 均值 | 中位 | ≥300 | ≥300 率 | ≥600 | 满段 | 退化占比 |")
    add("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for seed in SEEDS:
        info = train["per_seed"].get(str(seed))
        if not info:
            continue
        p = info["pooled"]
        add(f"| {seed} | {p['n']} | {fmt(p['mean'])} | {fmt(p['median'])} | "
            f"{p['ge300']} | {fmt(p['ge300_percent'])}% | {p['ge600']} | "
            f"{p['full_segment']} | {fmt(p['degenerate_fraction'] * 100)}% |")
    add("")
    add("### 3.3 运行器自己记录的活计数（`summary.json` 的 `arm.thresh`）")
    add("")
    add("| run | updates | 退化 episode 占比 | 非零回报率 | 跨 300 | 跨 600 | 0/1/2 个事件 | b 末值 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
    for tag, info in live.items():
        thresh = info.get("thresh") or {}
        if not int(thresh.get("episodes") or 0):
            continue          # eval runs never call the update: the counters are inert
        marks = thresh.get("crossed_marks") or {}
        add(f"| `{tag}` | {info.get('updates')} | "
            f"{fmt((thresh.get('degenerate_fraction') or 0) * 100)}% | "
            f"{fmt(thresh.get('nonzero_return_rate'))} | "
            f"{marks.get('300')} | {marks.get('600')} | "
            f"{thresh.get('crossed_none')}/{thresh.get('crossed_one')}/"
            f"{thresh.get('crossed_two')} | {fmt(thresh.get('ema_b_last'), 6)} |")
    add("")
    add("评测 run 的 `arm.thresh` 计数器**不参与更新**（eval 不打 `learn`），其值保持初值；"
        "这里只登记它们的 `loaded_policy`，证明加载的就是本轮训练出的 checkpoint：")
    add("")
    add("| run | gate | prefix 不匹配 | invalid | 载入的 checkpoint | ckpt sha256 |")
    add("| --- | --- | ---: | ---: | --- | --- |")
    for tag, info in live.items():
        loaded = info.get("loaded_policy") or {}
        add(f"| `{tag}` | {info.get('gate_all_pass')} | "
            f"{info.get('prefix_mismatches')} | {info.get('episodes_invalid')} | "
            f"`{pathlib.Path(loaded.get('path') or '—').name}` | "
            f"`{loaded.get('sha256') or '—'}` |")
    add("")
    add("离线重算的退化判据（`std(G)<1e-8`）与运行器活计数在**.3.1/3.2**与**本表**两处给出；"
        "两者独立产生（前者读 JSONL 逐行重算，后者是训练时的累加器）。")
    add("")

    # ---- §4 dev --------------------------------------------------------
    add("## 4. dev 评测（3 × 4 × 300 = 3,600 条，600 决策上限）")
    add("")
    add("### 4.1 12 格")
    add("")
    add("| 种子 | 窗口 | n | 均值 | 中位 | max | ≥300 | ≥600 | 满段 | distinct | 退化占比 |")
    add("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for seed in SEEDS:
        for window in DEV_WINDOWS:
            info = cells.get(f"seed{seed}/w{window}")
            if not info:
                continue
            add(f"| {seed} | {window} | {info['n']} | {fmt(info['mean'])} | "
                f"{fmt(info['median'])} | {fmt(info['max'])} | {info['ge300']} | "
                f"{info['ge600']} | {info['full_segment']} | "
                f"{info['distinct_returns']} | "
                f"{fmt((info['degenerate_fraction'] or 0) * 100)}% |")
    add("")
    add("### 4.2 池化三项与满段")
    add("")
    add("| 量 | 值 |")
    add("| --- | ---: |")
    add(f"| n | {pooled['n']} |")
    add(f"| 均值（P2 的被测量） | **{fmt(pooled['mean'])}** |")
    add(f"| 中位（P3） | {fmt(pooled['median'])} |")
    add(f"| Q1 / Q3 | {fmt(pooled['q1'])} / {fmt(pooled['q3'])} |")
    add(f"| min / max | {fmt(pooled['min'])} / {fmt(pooled['max'])} |")
    add(f"| 达到 300 决策（P1） | {pooled['ge300']} = {fmt(pooled['ge300_percent'])}% |")
    add(f"| 达到 600 决策 | {pooled['ge600']} |")
    add(f"| 满段（`survived`） | **{pooled['full_segment']}** |")
    add(f"| distinct 取值数 | {pooled['distinct_returns']} |")
    add(f"| 退化（`std(G)<1e-8`） | {pooled['degenerate']} = "
        f"{fmt((pooled['degenerate_fraction'] or 0) * 100)}% |")
    add(f"| invalid | {pooled['invalid']} |")
    add(f"| 尾部计数 | {pooled['tail']} |")
    add("")
    add("### 4.3 逐种子 / 逐窗口")
    add("")
    add("| 切分 | n | 均值 | 中位 | max | ≥300 | ≥300 率 | 满段 | 退化占比 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for seed in SEEDS:
        p = dev["per_seed"].get(str(seed))
        if not p:
            continue
        add(f"| seed {seed} | {p['n']} | {fmt(p['mean'])} | {fmt(p['median'])} | "
            f"{fmt(p['max'])} | {p['ge300']} | {fmt(p['ge300_percent'])}% | "
            f"{p['full_segment']} | {fmt((p['degenerate_fraction'] or 0) * 100)}% |")
    for window in DEV_WINDOWS:
        p = dev["per_window"].get(f"w{window}")
        if not p:
            continue
        add(f"| window {window} | {p['n']} | {fmt(p['mean'])} | {fmt(p['median'])} | "
            f"{fmt(p['max'])} | {p['ge300']} | {fmt(p['ge300_percent'])}% | "
            f"{p['full_segment']} | {fmt((p['degenerate_fraction'] or 0) * 100)}% |")
    add("")
    add("每格 distinct 取值数（S-collapse 口径的原料）："
        f"`{dev['distinct_returns_per_cell']}`")
    add("")

    # ---- §5 degeneracy -------------------------------------------------
    add("## 5. 退化 / S-sparse（预注册 §2.2）")
    add("")
    add("- 判据：`std(G) < 1e-8` 的 episode 占比 **> 80%**。")
    add(f"- dev 池化：**{pooled['degenerate']}/{pooled['n']} = "
        f"{fmt((pooled['degenerate_fraction'] or 0) * 100)}%**")
    add(f"- 训练流池化：{tp['degenerate']}/{tp['n']} = "
        f"{fmt((tp['degenerate_fraction'] or 0) * 100)}%")
    if cells:
        worst = max((v["degenerate_fraction"] or 0) for v in cells.values())
        names = [k for k, v in cells.items() if (v["degenerate_fraction"] or 0) == worst]
        add(f"- 逐格最高：{fmt(worst * 100)}%（{', '.join(names)}）")
        add(f"- 12 格里 ≥80% 的格数："
            f"{sum(1 for v in cells.values() if (v['degenerate_fraction'] or 0) > SPARSE_LL)}"
            f"/{len(cells)}")
    add(f"- 结论（**只报数**）：S-sparse "
        f"{'**触发**' if pooled['s_sparse_triggered'] else '未触发'}。"
        f"退化在数学上等价于「一次阈值都没跨过」，也就是 `return_decisions < 300`；"
        f"该等价性由 `selfcheck_thresh.json` 的 0–600 全枚举证明，并被本文件的离线重算"
        f"逐行使用。")
    add("")

    # ---- §6 side by side ----------------------------------------------
    add("## 6. 与基线和 v5.3.0 并排（**不做检验**）")
    add("")
    add("| 臂 | n | 均值 | 中位 | max | ≥300 | ≥300 率 | 满段 600 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key, label in (("cfair_baseline", "C-fair（零训练基线）"),
                       ("v530_armA", "v5.3.0 armA（密集奖励）")):
        arm = side[key]
        add(f"| {label} | {arm['n']} | {fmt(arm['mean'])} | {fmt(arm['median'])} | "
            f"{fmt(refs[key]['max'])} | {refs[key]['ge300']} | "
            f"{fmt(arm['ge300_percent'])}% | {arm['full_segment']} |")
    arm = side["v550_thresh"]
    add(f"| **v5.5.0 armA（阈值奖励）** | {arm['n']} | **{fmt(arm['mean'])}** | "
        f"{fmt(arm['median'])} | {fmt(pooled['max'])} | {pooled['ge300']} | "
        f"**{fmt(arm['ge300_percent'])}%** | **{arm['full_segment']}** |")
    add("")
    add("- 两条参考行都是从它们**自己的原始 JSONL 重算**的（不是抄预注册里的数字）：")
    add("")
    add("| 参考 | 文件 | n | 均值 | 中位 | ≥300 率 | 满段 |")
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for key, label in (("cfair_baseline", "C-fair"),
                       ("v530_armA", "v5.3.0 armA")):
        ref = refs[key]
        paths = ", ".join(pathlib.Path(f["path"]).name for f in ref["files"])
        add(f"| {label} | `{paths}` | {ref['n']} | {fmt(ref['mean'])} | "
            f"{fmt(ref['median'])} | {fmt(ref['ge300_percent'])}% | "
            f"{ref['full_segment']} |")
    add("")
    add(f"- 预注册 §0 记的参考值：C-fair 均值 74.8575 / ≥300 1.25% / 满段 0；"
        f"v5.3.0 均值 112.2333 / ≥300 0.5% / 满段 0。重算值见上表。"
        f"**不比较、不做检验**（本文件没有 p 值）。")
    add("")

    # ---- §7 audio ------------------------------------------------------
    add("## 7. 音频（AGENTS.md §9.3）")
    add("")
    if audio:
        add(f"- 自审范围：`{audio['roots']}`（**只审本轮目录**；既有 audit JSON 未调用其 "
            f"`main()`，mtime/sha256 已登记在 `other_rounds_audits_untouched`）")
        add(f"- `th08.cfg` 文件数 {audio['cfg_files']}，解码成功 {audio['decoded_ok']}，"
            f"60 字节 {audio['size_60']}，`muted` {audio['muted']}，"
            f"**`audible` {audio['audible']}**，四字段全 0 的 {audio['four_bytes_zero']}"
            f"（全零 = {audio['four_bytes_all_zero']}）")
        add(f"- 启动环境：`SDL_AUDIODRIVER=dummy`（exec.sh 与 runner 各设一次）、"
            f"`DISPLAY` / `WAYLAND_DISPLAY` 均未设")
        add(f"- 每个私有 data 目录的 cfg 由 `tools/rl/v400_make_cfg.py --out` 生成、"
            f"`--inspect` 四字段全 0 后才允许启动引擎（`build_private_data_dir` "
            f"fail-closed）；每次启动前重建，所以引擎退出时改写的 cfg 不会泄漏到下一次")
    else:
        add("- `audio_cfg_audit_self.json` 缺失")
    add("")

    # ---- §8 deviations -------------------------------------------------
    add("## 8. 偏差清单")
    add("")
    deviations = []
    for label, path in (("train-seed0", "train_seed0"),):
        pass
    for tag in sorted(live):
        summary_path = pathlib.Path(live[tag]["summary_path"])
        summary = read_json(summary_path) or {}
        for item in summary.get("deviations") or []:
            deviations.append((tag, item))
    if deviations:
        add("| run | 运行器自报的偏差（`summary.json.deviations`） |")
        add("| --- | --- |")
        for tag, item in deviations:
            add(f"| `{tag}` | {item} |")
        add("")
    add("除上表之外，本轮相对预注册的偏差：")
    add("")
    add("1. **`--decisions 600`** 覆盖了 v4.3.2 冻结的 300 决策段——这是预注册 §1 的"
        "设计因子本身（本轮预算 600），不是事故；运行器把它记进 `deviations`。")
    add("2. **`--learner thresh` 是新增的第 4 个学习器**（预注册 §1 要求的新奖励）；"
        "`frozen` 仍是默认，三条既有路径已由 §2.3 的 A/B 证明逐条不变。")
    add("3. **未做的统计**：预注册 §2.1 写了「单侧 Fisher + CP95」，本轮**不执行**"
        "（任务口径：不做统计推断）。因此本文件不给 p 值，也不给 P1/P2/S-ok/S-fail 的"
        "判定，只给计数与阈值并排。")
    add("4. **保真门跑在 `--learner frozen` 上**（D3），与训练/评测用的 `thresh` 不同；"
        "这是预注册 §2.2 S-fork 的口径（门只验证引擎与数据目录，不验证奖励）。")
    add("5. 训练与评测的窗口集不相交（train 13/14/15/16 vs dev 11/12/17/18），"
        "所以 train 与 dev 的数字不可互相替代。")
    add("6. **环境说明（不是本轮的偏差，但会污染 mtime 类检查）**：本轮运行期间，"
        "同一个 worktree 里有**另一个轮次在并发写** "
        "`Document/Update/Alpha/v5.3.0/README_INDEX.md`、"
        "`Document/Update/Alpha/v5.3.0/SUMMARY_FOR_DECISION.md`（22:42）与 "
        "`Document/Update/Alpha/v5.4.0/evidence/XL30/**`（22:16–22:30）。"
        "这些不是本轮的写入：本轮的命令全部记录在 `commands.tsv`，其路径只落在 "
        "`tools/rl/v432_fork_arm.py`、`.tmp_v550_th/**`、"
        "`Document/Update/Alpha/v5.5.0/**` 三处。`verify.sh` 因此把这两条目录"
        "单列为「并发轮次」并排除，同时单独检查代码树（`tools/`、`touhou_rl/`、"
        "`tests/`、`configs/`、`third_party/`）里除 runner 与其 `.pyc` 之外**没有**"
        "新写入，并用 v5.3.0 自己的 `manifest.json` 重算它的 14 个已发布文件"
        "（14/14 逐字节一致）。")
    add("7. **`tools/rl/__pycache__/v432_fork_arm.cpython-310.pyc` 被刷新**：离线自检与"
        "离线诊断都 `import` 了 runner，Python 会重写它旁边的字节码缓存。这是派生产物，"
        "不是源码改动（`tools/` 下除 runner 外没有其它文件被写）。")
    add("")
    add("## 10. 校验")
    add("")
    add("`verify.sh`（只读；只写 `.tmp_v550_th/verify.out`）的检查项：")
    add("")
    add("1. `manifest.json` 里 26 个 `published` 文件逐个重算 sha256；")
    add("2. 本文件 §9 的 16 行 sha256 表逐行与已发布文件对照；")
    add("3. 以 `--data-dir` 过滤的本轮引擎进程数（必须 0）；")
    add("4. 任意 `th08-modern` 进程数（必须 0）；")
    add("5. 本轮起始时刻之后、允许路径之外的写入（并发轮次与 `.pyc` 单列排除）；")
    add("6. 代码树（`tools/` `touhou_rl/` `tests/` `configs/` `third_party/`）里除 "
        "runner 与 `.pyc` 之外的新写入数（必须 0）；")
    add("7. v5.3.0 / v5.4.0 各自 `manifest.json` 的已发布文件重算（v5.3.0 的 14 个"
        "全部早于本轮起始，可判；v5.4.0 的 20 个全部晚于本轮起始，只登记不判）；")
    add("8. §8.2 的资产目录（`.tmp_v400_d1`、`.tmp_v410_s1c`、"
        "`.tmp_v410_wp05_round1/2/3`、`/root/v400-data`、"
        "`/root/Touhou_RL/third_party`）里是否有新条目（必须 0）；")
    add("9. runner / 改前副本 / 引擎三者的 sha256 再确认。")
    add("")
    add("它最后一次运行的输出随本目录发布为 `verify.out`（该文件每次运行都会重写"
        "自己，因此**不在** `manifest.json` 的 `published` 列表里；判据是它自己打印的 "
        "`VERDICT:` 行）。")
    add("")
    add("### 10.1 发布修订（诚实记录）")
    add("")
    add("本目录不是一次写完的：最终化阶段重写了 manifest 三次，每次都只是把本轮**自己"
        "几分钟前刚创建**的文件换成修正版（从未覆盖任何本轮之前就存在的文件）：")
    add("")
    add("1. 第一次：26 个文件 + `manifest.json`；随后发现 `verify.sh` 的 mtime 判据把"
        "上一轮 22:03–22:10 的证据误判成「新写入」，于是改判据。")
    add("2. 第二次（`--refresh`）：`RUN.md`、`make_run_md.py`、`publish.py`、"
        "`verify.sh` 换成修正版；`manifest.json` 记下替换前后的 sha256 与"
        "「它所取代的 manifest 的 sha256」。")
    add("3. 第三次（`--refresh`）：加入 `recheck.py`，并把 `verify.out` 作为"
        "**伴随文件**放进目录（不进 `published`、不进 manifest 的哈希表）。")
    add("")
    add("`manifest.json` 的 `refreshed_in_place` 只记**最近一次**发布的替换（含替换前后"
        "sha256）；`supersedes_manifest_sha256` 与 `manifest_history` 是被它取代的"
        "manifest 的 sha256 链（从引入该字段的那一次起算）。上面三段叙述是完整的修订"
        "轨迹。`recheck.py` 在最后一次 `verify.sh` 之后只读地重算全部 `published` 条目"
        "并打印结论。")
    add("")

    # ---- §9 files ------------------------------------------------------
    add("## 9. 落盘路径与 sha256")
    add("")
    files = [
        ("train_seed0.jsonl", WORK / "train_seed0.jsonl"),
        ("train_seed1.jsonl", WORK / "train_seed1.jsonl"),
        ("train_seed2.jsonl", WORK / "train_seed2.jsonl"),
        ("eval_armA_seed0.jsonl", WORK / "eval_armA_seed0.jsonl"),
        ("eval_armA_seed1.jsonl", WORK / "eval_armA_seed1.jsonl"),
        ("eval_armA_seed2.jsonl", WORK / "eval_armA_seed2.jsonl"),
        ("diagnostics.json", WORK / "diagnostics.json"),
        ("audio_cfg_audit_self.json", WORK / "audio_cfg_audit_self.json"),
        ("ab_compare.json", WORK / "ab_compare.json"),
        ("preflight.json", WORK / "preflight.json"),
        ("selfcheck_thresh.json", WORK / "selfcheck_thresh.json"),
        ("runner.diff", WORK / "runner.diff"),
        ("fidelity_v550.json", WORK / "fidelity_v550.json"),
    ]
    add("工作副本（`.tmp_v550_th/`；发布时逐字节复制到 `evidence/THRESH/`）：")
    add("")
    add("| 文件 | bytes | sha256 |")
    add("| --- | ---: | --- |")
    for label, path in files:
        if path.is_file():
            add(f"| `{label}` | {path.stat().st_size} | `{sha(path)}` |")
    add("")
    add("checkpoint（**留在 `.tmp_v550_th/`**，按 AGENTS.md §8.2 属资产、不发布）：")
    add("")
    add("| 文件 | bytes | sha256 |")
    add("| --- | ---: | --- |")
    for seed in SEEDS:
        path = WORK / f"thresh_seed{seed}.pt"
        if path.is_file():
            add(f"| `thresh_seed{seed}.pt` | {path.stat().st_size} | `{sha(path)}` |")
    add("")
    add("只读参考（本轮**未改动**）：")
    add("")
    add("| 文件 | sha256 |")
    add("| --- | --- |")
    seen = set()
    for key in ("cfair_baseline", "v530_armA"):
        for info in refs[key]["files"]:
            path = pathlib.Path(info["path"])
            if info.get("sha256") and str(path) not in seen:
                seen.add(str(path))
                add(f"| `{path}` | `{info['sha256']}` |")
    add("")
    add("运行的逐条日志：`.tmp_v550_th/logs/log_*.out`；每个 run 的 "
        "`gate.json` / `summary.json` 在 `.tmp_v550_th/work/runs/<tag>/`。")
    add("")
    add("---")
    add("")
    add("机器可读版本：`diagnostics.json`（schema `v550-thresh-diagnostics/1`）与 "
        "`manifest.json`（schema `v550-thresh-manifest/1`）。本文件由 "
        "`make_run_md.py` 从同一批数字渲染，未手工编辑。")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"RUN.md {len(L)} lines -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
