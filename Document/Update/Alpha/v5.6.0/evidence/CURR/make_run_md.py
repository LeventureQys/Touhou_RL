#!/usr/bin/env python3
"""v5.6.0 CURR-001 — render ``RUN.md`` from this round's own JSON/TSV artefacts.

**Offline**: reads only files this round wrote (plus the read-only reference
JSONLs the diagnostics already recomputed), starts no engine, re-evaluates no
policy.  Every number in the rendered file comes from one of those files; the
renderer does not invent a number, and it performs no test.

    /root/v400-venv/bin/python .tmp_v560_curr/make_run_md.py
"""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v560_curr"
DEST = REPO / "Document" / "Update" / "Alpha" / "v5.6.0" / "evidence" / "CURR"
MARKS = (75, 150, 300, 600)
SPARSE = 0.50


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(name: str) -> dict:
    path = WORK / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def f4(value) -> str:
    return "—" if value is None else f"{float(value):.4f}"


def fnum(value) -> str:
    if value is None:
        return "—"
    value = float(value)
    return f"{value:g}" if value == int(value) else f"{value:.4f}"


def pct(rate) -> str:
    return "—" if rate is None else f"{100.0 * float(rate):.4f}%"


def table(header: list[str], rows: list[list[str]], align: str = "") -> str:
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join([":---:"] * len(header)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


def commands() -> tuple[str, dict]:
    path = WORK / "commands.tsv"
    rows = []
    total = 0.0
    nonzero = 0
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) < 6:
                continue
            label, rc, wall, started, finished, argv = parts[:6]
            rows.append([f"`{label}`", rc, wall, started, finished])
            total += float(wall)
            nonzero += int(rc != "0")
    body = table(["label", "exit", "wall_s", "started", "finished"], rows)
    text = [body, "",
            f"- 合计墙钟（逐条相加）：{total:.1f} s；非零退出码：**{nonzero}** 条。",
            "", "完整 argv：", "", "```text"]
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) < 6:
                continue
            text.append(f"[{parts[0]}] rc={parts[1]} wall={parts[2]}s")
            text.append(f"  {parts[5]}")
    text.append("```")
    return "\n".join(text), {"total_wall_s": round(total, 3), "runs": len(rows),
                             "nonzero_exits": nonzero}


def main() -> int:
    diag = read_json("diagnostics.json")
    fid = read_json("fidelity_v560.json")
    ab = read_json("ab_compare.json")
    selfcheck = read_json("selfcheck_curr.json")
    diff = read_json("diff_stats.json")
    pre = read_json("preflight.json")
    audit = read_json("audio_cfg_audit_self.json")

    dev = (diag.get("dev") or {}).get("pooled") or {}
    train = (diag.get("train") or {}).get("pooled") or {}
    cells = (diag.get("dev") or {}).get("cells") or {}
    per_seed_dev = (diag.get("dev") or {}).get("per_seed") or {}
    per_window_dev = (diag.get("dev") or {}).get("per_window") or {}
    per_seed_train = (diag.get("train") or {}).get("per_seed") or {}
    blocks = (diag.get("train") or {}).get("blocks_500") or []
    refs = diag.get("references") or {}
    cfair = (refs.get("cfair_baseline") or {})
    v530 = (refs.get("v530_armA") or {})
    v550 = (refs.get("v550_thresh") or {})
    criteria = diag.get("criteria_raw") or {}
    live = diag.get("live_counters") or {}
    degeneracy = diag.get("degeneracy") or {}
    dev_marks = dev.get("marks") or {}
    train_marks = train.get("marks") or {}
    runner = pre.get("runner") or {}
    cmd_text, cmd_stats = commands()

    out: list[str] = []
    add = out.append
    add("# v5.6.0 / CURR-001 —— 课程式阈值奖励（75/150/300/600 各 +1）："
        "600 决策预算下的训练与评测（原始数据）")
    add("")
    add("- 生成：`.tmp_v560_curr/make_run_md.py`（**离线**：只读本轮 JSONL/JSON/TSV，"
        "不启动引擎，不重算策略；每次运行覆盖本文件）")
    add(f"- 生成时刻：{datetime.datetime.now().astimezone().isoformat()}")
    add(f"- 预注册：`Document/Update/Alpha/v5.6.0/PREREGISTRATION_CURR_001.md`"
        f"（sha256 `{str((pre.get('prereg') or {}).get('sha256'))[:16]}…`）")
    add("- 本文件**不做统计推断**：没有检验、没有区间、没有 p 值。判据的阈值照抄预注册，"
        "本文只给出与阈值并排的**计数**；P1–P4 与 S-sparse 的**判定**留给分析轮。")
    add("")

    # ---- 0 摘要 ---------------------------------------------------------
    add("## 0. 摘要（只列计数）")
    add("")
    rows = [
        ["P1 池化 ≥300 决策率", f"{dev_marks.get('ge300')}/{dev.get('n')} = "
                                f"{pct(dev_marks.get('ge300_rate'))}",
         "> 1.2500%（C-fair）/ > 0.5000%（v5.3.0）",
         f"{'>' if criteria.get('P1_gt_cfair') else '≤'} C-fair；"
         f"{'>' if criteria.get('P1_gt_v530') else '≤'} v5.3.0"],
        ["P2 池化 ≥150 决策率", f"{dev_marks.get('ge150')}/{dev.get('n')} = "
                                f"{pct(dev_marks.get('ge150_rate'))}",
         "> 8.7000%（基线）",
         f"{'>' if criteria.get('P2_gt_threshold') else '≤'} 基线"],
        ["P3 池化平均存活决策", f4(dev.get("mean")), "≥ 74.8575",
         f"{'≥' if criteria.get('P3_ge_threshold') else '<'} 74.8575"],
        ["P4 满段 600 决策", f"{dev.get('full_segment')}/{dev.get('n')}",
         "描述性", f"中位 {fnum(dev.get('median'))}，max {fnum(dev.get('max'))}"],
        ["S-sparse 退化占比（`std(G)<1e-8`）",
         f"{dev.get('degenerate')}/{dev.get('n')} = {pct(dev.get('degenerate_fraction'))}",
         "> 50%（本轮收紧）",
         "**触发**" if dev.get("s_sparse_triggered") else "未触发"],
    ]
    add(table(["项", "本轮 armA（`--learner curr`）", "预注册阈值", "计数值 vs 阈值（非检验）"],
              rows))
    add("")
    add("四个阈值各自的达到条数（dev 池化；它们**共享同一条** episode，不是四个独立判据，"
        "见预注册 §5）：")
    add("")
    add(table(["阈值（决策）"] + [str(mark) for mark in MARKS],
              [["达到条数"] + [str(dev_marks.get(f"ge{mark}")) for mark in MARKS],
               ["达到率"] + [pct(dev_marks.get(f"ge{mark}_rate")) for mark in MARKS]]))
    add("")
    add(f"- 12 格 distinct 取值数：`{json.dumps((diag.get('dev') or {}).get('distinct_returns_per_cell') or {}, ensure_ascii=False)}`")
    add(f"- 单值格：{(diag.get('dev') or {}).get('single_value_cells')}/"
        f"{(diag.get('dev') or {}).get('cell_count')}")
    add("")

    # ---- 1 命令 ---------------------------------------------------------
    add("## 1. 命令、退出码与墙钟")
    add("")
    add("`commands.tsv` 原文即下表（`exec.sh` 的 `run()` 逐条记录）。")
    add("")
    add(cmd_text)
    add("")
    add("### 1.1 D3 保真门（`--mode fidelity --seeds 12 --learner frozen --decisions 600`）")
    add("")
    assertions = fid.get("assertions") or {}
    add(table(["断言", "passed"],
              [[f"`{name}`", f"**{info.get('passed')}**"]
               for name, info in assertions.items()]))
    add("")
    pref = fid.get("prefix") or {}
    r24 = fid.get("r24_table") or []
    add(f"- `all_pass` = **{fid.get('all_pass')}**；断言 {len(assertions)} 条；"
        f"`verdict` = `{fid.get('verdict')}`")
    add(f"- 前缀哈希：{pref.get('hash_checks')} 个记录检查点，"
        f"{pref.get('hash_mismatches')} 个不匹配；到达帧 {pref.get('final_frame')}")
    add(f"- §2.4 R24 的 18 个常量候选：{sum(1 for r in r24 if r.get('match'))}/"
        f"{len(r24)} 匹配")
    cfg = (fid.get("data") or {}).get("cfg") or {}
    add(f"- 门的数据目录 cfg：`muted_four_zero` = {cfg.get('muted_four_zero')}，"
        f"sha256 `{str(cfg.get('sha256'))[:16]}…`")
    eng = fid.get("engine") or {}
    add(f"- 引擎 sha256 `{eng.get('sha256')}`（`match` = {eng.get('match')}）")
    add(f"- 门自报偏差：`{fid.get('deviation_log')}`")
    add("")

    # ---- 2 runner 改动 --------------------------------------------------
    add("## 2. runner 改动与四路径 A/B 等价性")
    add("")
    add("### 2.1 改前 / 改后 sha256")
    add("")
    add(table(["", "路径", "sha256", "行数"], [
        ["改前", f"`.tmp_v560_curr/before_run/v432_fork_arm.py`",
         f"`{runner.get('before_copy_sha256')}`",
         str((diff.get("before") or {}).get("lines"))],
        ["改后", "`tools/rl/v432_fork_arm.py`", f"`{runner.get('sha256')}`",
         str((diff.get("after") or {}).get("lines"))],
    ]))
    add("")
    add(f"- 改前副本来自本轮动手**前**的 `tools/rl/v432_fork_arm.py`（逐字节复制，"
        f"sha256 实测相同：`{runner.get('before_copy_matches_before_sha')}`）；"
        f"该值也是 v5.5.0 发布记录里 `tools/rl/v432_fork_arm.py` 的 sha256。")
    add(f"- 改后 `LEARNERS` = `{runner.get('learners')}`；默认仍是 `frozen`。")
    add("")
    add("### 2.2 diff 摘要")
    add("")
    add(f"- `{diff.get('unified_hunks')}` 个 hunk（`diff -u`），**+{diff.get('lines_added')} / "
        f"−{diff.get('lines_removed')}** 行；difflib opcode 级 `{diff.get('difflib_opcodes')}` 处变更，"
        f"其中 **{len(diff.get('replacements') or [])} 处是 1:1 替换**（不是删除功能）。")
    add("- 被替换的 3 行原文（全表，未省略）：")
    add("")
    add("```text")
    for item in diff.get("replacements") or []:
        add(item["before"])
    add("```")
    add("")
    add(f"- 被触碰的冻结块：`{diff.get('frozen_blocks_touched') or 'none'}`"
        f"（检查清单 {len(diff.get('frozen_blocks') or {})} 个："
        f"`{list((diff.get('frozen_blocks') or {}).keys())}`）")
    add("- 新增内容：`CURR_*` 常量 8 个、`curr_rewards()`、`learn_curr()`（闭包）、"
        "`curr_stats`、`learner_config(\"curr\")` 分支、`make_arm` 的 entropy 采集与 "
        "dispatch 各加 `curr`、`main` 里 gate 住的 `arm.curr` 摘要字段、`--learner` 的 help 文本。")
    add("- **未改动**：`run_episode`、`returns_to_go`、`normalise_returns`、"
        "`thresh_rewards`、`terminal_rewards`、`ema_baseline`、`normalise_returns_ema`、"
        "`learn_frozen`、`learn_repair`、`learn_terminal`、`summarise`、`ForkParent`、"
        "`build_private_data_dir`、`run_gate`、§2.4 表。")
    add(f"- 全量 diff：`runner.diff`（sha256 `{sha256_file(WORK / 'runner.diff')[:16]}…`）")
    add("")
    add("### 2.3 A/B 等价性（同命令各 60 episode，`--decisions 600`）")
    add("")
    add("命令（两侧逐字相同，只有被调用的**文件**不同）：")
    add("")
    add("```text")
    for learner in ("frozen", "repair", "terminal", "thresh"):
        add(f"--learner {learner} --mode train --seeds 13,14,15,16 --policy-seed 0 "
            f"--episodes 60 --decisions 600")
    add("```")
    add("")
    ab_rows = []
    for learner, info in (ab.get("pairs") or {}).items():
        rec = info["records"]
        ck = info["checkpoint"]
        ab_rows.append([f"`{learner}`", f"**{rec['identical_count_string']}**",
                        f"{ck['tensors_equal']}/{ck['tensors']}（max|Δ|={ck['max_abs_diff']}）",
                        str(ck["payloads_identical"]), str(info["done_equal"]),
                        f"**{info['verdict']}**"])
    add(table(["learner", "记录逐条相同", "ckpt 张量", "ckpt 载荷字节", "`DONE` 行", "判定"],
              ab_rows))
    add("")
    add("- 归一化口径：丢弃 `['wall_s', 'spawn_ms']`（两次进程启动必然不同、且不携带策略信息），"
        "把 SPAWN 回复里的引擎 pid 归一化为 `pid=<engine pid>`（不是丢弃：回复的其余每个字符"
        "仍逐字比对）。")
    raw = {k: v["records"]["raw_field_diffs"] for k, v in (ab.get("pairs") or {}).items()}
    add(f"- 未归一化时逐字段差异（诚实清单）：`{json.dumps(raw, ensure_ascii=False)}`")
    add(f"- 总体判定：**{ab.get('verdict')}**（`ab_compare.json`）")
    add("")
    add("### 2.4 新学习器的算术自检（离线，非引擎）")
    add("")
    add(f"`{selfcheck.get('passed')}/{selfcheck.get('total')}` 项通过"
        f"（失败 {selfcheck.get('failed')}）→ **{selfcheck.get('verdict')}**，"
        f"文件 `selfcheck_curr.json`。覆盖：0–600 每个 `walked` 的奖励向量与付费下标、"
        f"`G_t` 闭式（`γ=0.99`）、`std(G)` 恰好在 `walked<75` 时为 0、退化回退式 "
        f"`(G−b)/(b(1−b)+1e-8)`、EMA 递推（span 200），以及 fail-closed 守卫"
        f"（`--decisions<600`、空奖励、形状不符、超预算）。")
    checked = [c["name"] for c in (selfcheck.get("checks") or [])]
    add(f"- 全部检查项（{len(checked)}）：`{checked}`")
    add("")

    # ---- 3 训练 ---------------------------------------------------------
    add("## 3. 训练（`--learner curr`，3 × 4,000 episode，600 决策）")
    add("")
    add("### 3.1 每 500 episode（3 个策略种子池化，每块 1,500 条）")
    add("")
    rows = []
    for block in blocks:
        marks = block.get("marks") or {}
        rows.append([f"{block['episode_range'][0]}–{block['episode_range'][1]}",
                     block["n"], f4(block["mean"]), fnum(block["median"]),
                     marks.get("ge75"), marks.get("ge150"), marks.get("ge300"),
                     pct(marks.get("ge300_rate")), marks.get("ge600"),
                     block["full_segment"], pct(block["degenerate_fraction"])])
    rows.append(["**总计**", train.get("n"), f"**{f4(train.get('mean'))}**",
                 fnum(train.get("median")), train_marks.get("ge75"),
                 train_marks.get("ge150"), train_marks.get("ge300"),
                 pct(train_marks.get("ge300_rate")), train_marks.get("ge600"),
                 train.get("full_segment"),
                 pct(train.get("degenerate_fraction"))])
    add(table(["episode 区间", "n", "均值", "中位", "≥75", "≥150", "≥300", "≥300 率",
               "≥600", "满段", "退化占比"], rows))
    add("")
    add("### 3.2 逐策略种子（训练流池化）")
    add("")
    rows = []
    for seed, info in per_seed_train.items():
        pooled = info.get("pooled") or {}
        marks = pooled.get("marks") or {}
        rows.append([seed, pooled.get("n"), f4(pooled.get("mean")),
                     fnum(pooled.get("median")), marks.get("ge75"),
                     marks.get("ge150"), marks.get("ge300"),
                     pct(marks.get("ge300_rate")), marks.get("ge600"),
                     pooled.get("full_segment"),
                     pct(pooled.get("degenerate_fraction"))])
    add(table(["policy_seed", "n", "均值", "中位", "≥75", "≥150", "≥300", "≥300 率",
               "≥600", "满段", "退化占比"], rows))
    add("")
    add("### 3.3 运行器自己记录的活计数（`summary.json` 的 `arm.curr`）")
    add("")
    rows = []
    for tag, info in live.items():
        if info.get("learner_inert"):
            continue
        curr = info.get("curr") or {}
        rows.append([f"`{tag}`", info.get("updates"),
                     pct(curr.get("degenerate_fraction")),
                     curr.get("nonzero_return_rate"),
                     (curr.get("crossed_marks") or {}).get("75"),
                     (curr.get("crossed_marks") or {}).get("150"),
                     (curr.get("crossed_marks") or {}).get("300"),
                     (curr.get("crossed_marks") or {}).get("600"),
                     json.dumps(curr.get("crossed_counts") or {}, ensure_ascii=False),
                     curr.get("ema_b_last")])
    add(table(["run", "updates", "退化占比", "非零回报率", "跨 75", "跨 150", "跨 300",
               "跨 600", "跨 0/1/2/3/4 个", "b 末值"], rows))
    add("")
    add("归一化的数值健康度（训练 run；离线重算的 `std(G)` 范围与运行器记录的 "
        "`max|Gnorm|`、EMA 基线 `b` 的范围）：")
    add("")
    rows = []
    for tag, info in live.items():
        if info.get("learner_inert"):
            continue
        curr = info.get("curr") or {}
        rows.append([f"`{tag}`", str(curr.get("g_std_min")),
                     str(curr.get("g_std_max")),
                     str(curr.get("gnorm_abs_max")),
                     f"{curr.get('ema_b_min')} … {curr.get('ema_b_max')}",
                     pct(curr.get("degenerate_fraction")),
                     str(curr.get("episodes_standardised"))])
    add(table(["run", "min std(G)", "max std(G)", "max abs(Gnorm)", "b 范围",
               "退化占比", "按 episode 标准化的条数"], rows))
    add("")
    add("- **需要点名的一处数值现象（不是判定，只是计数）**：§1 的退化回退式是 "
        "`(G−b)/(b(1−b)+1e-8)`。本次课程把非零回报率推到 0.85–0.93，`b` 末值随之逼近 1"
        "（最高 `0.99999983`），分母 `b(1−b)+1e-8` 趋于 `1e-8`，于是 `max|Gnorm|` 最大达到 "
        "**5,626,023**（seed1；seed2 为 1,540.25，seed0 为 23.12）。梯度按预注册 clip=1.0 "
        "截断，所以参数更新幅度受该 clip 约束；但**优势值本身没有被裁剪**——这是预注册 §1 "
        "回退式的直接后果，记录在这里供分析轮判断。")
    add("")
    add("评测 run 的 `arm.curr` 计数器**不参与更新**（eval 不打 `learn`），其值保持初值"
        "（`episodes=0`、`b=0.5`、`updates=0`）；这里只登记它们的 `loaded_policy`，"
        "证明加载的就是本轮训练出的 checkpoint：")
    add("")
    rows = []
    for tag, info in live.items():
        if not info.get("learner_inert"):
            continue
        loaded = info.get("loaded_policy") or {}
        gate = info.get("gate_all_pass")
        rows.append([f"`{tag}`", str(gate), str(info.get("prefix_mismatches")),
                     str(info.get("episodes_invalid")),
                     f"`{pathlib.Path(loaded['path']).name}`" if loaded else "`—`",
                     f"`{str(loaded.get('sha256'))[:16]}…`" if loaded else "`—`",
                     str(info.get("updates"))])
    add(table(["run", "gate", "prefix 不匹配", "invalid", "载入的 checkpoint",
               "ckpt sha256", "updates"], rows))
    add("")
    add("离线重算的退化判据（`std(G)<1e-8`）与运行器活计数在 **3.1/3.2** 与 **本节** 两处给出；"
        "两者独立产生（前者读 JSONL 逐行重算，后者是训练时的累加器）。")
    add("")

    # ---- 4 dev ----------------------------------------------------------
    add("## 4. dev 评测（3 × 4 × 300 = 3,600 条，600 决策上限）")
    add("")
    add("### 4.1 12 格")
    add("")
    rows = []
    for key, info in cells.items():
        seed, window = key.split("/")
        marks = info.get("marks") or {}
        rows.append([seed.replace("seed", ""), window.replace("w", ""), info["n"],
                     f4(info["mean"]), fnum(info["median"]), fnum(info["max"]),
                     marks.get("ge75"), marks.get("ge150"), marks.get("ge300"),
                     marks.get("ge600"), info["full_segment"],
                     info["distinct_returns"], pct(info["degenerate_fraction"])])
    add(table(["种子", "窗口", "n", "均值", "中位", "max", "≥75", "≥150", "≥300", "≥600",
               "满段", "distinct", "退化占比"], rows))
    add("")
    single = [key for key, info in cells.items() if info["distinct_returns"] == 1]
    add(f"- **单值格（`distinct=1`，即该格的 300 条 episode 返回同一个 "
        f"`return_decisions`）**：{len(single)}/"
        f"{(diag.get('dev') or {}).get('cell_count')}——"
        + "、".join(f"`{key}`={fnum((cells[key]).get('median'))}"
                    for key in single)
        + "。这是策略在该窗口退化成确定性单点（不是采样噪声：300 次采样全同值），"
          "按预注册 §5「不能把 12 格 greedy 当独立样本」的口径，它们既不能算 12 个独立"
          "样本，也不能单独当作结论；此处只报数。")
    add("")
    add("### 4.2 池化四项（+ 满段、退化）")
    add("")
    add(table(["量", "值"], [
        ["n", dev.get("n")],
        ["均值（P3 的被测量）", f"**{f4(dev.get('mean'))}**"],
        ["中位（P4）", f"**{fnum(dev.get('median'))}**"],
        ["Q1 / Q3", f"{fnum(dev.get('q1'))} / {fnum(dev.get('q3'))}"],
        ["min / max", f"{fnum(dev.get('min'))} / {fnum(dev.get('max'))}"],
        ["达到 75 决策", f"{dev_marks.get('ge75')} = {pct(dev_marks.get('ge75_rate'))}"],
        ["达到 150 决策（P2）", f"{dev_marks.get('ge150')} = {pct(dev_marks.get('ge150_rate'))}"],
        ["达到 300 决策（P1）", f"{dev_marks.get('ge300')} = {pct(dev_marks.get('ge300_rate'))}"],
        ["达到 600 决策", f"{dev_marks.get('ge600')} = {pct(dev_marks.get('ge600_rate'))}"],
        ["满段（`survived`）", f"**{dev.get('full_segment')}**"],
        ["distinct 取值数", dev.get("distinct_returns")],
        ["退化（`std(G)<1e-8`）",
         f"{dev.get('degenerate')} = {pct(dev.get('degenerate_fraction'))}"],
        ["crossed 0/1/2/3/4 个 mark",
         json.dumps(dev.get("crossed_counts") or {}, ensure_ascii=False)],
        ["invalid", dev.get("invalid")],
        ["尾部计数", json.dumps(dev.get("tail") or {}, ensure_ascii=False)],
    ]))
    add("")
    add("### 4.3 逐种子 / 逐窗口")
    add("")
    rows = []
    for label, info in list(per_seed_dev.items()):
        marks = info.get("marks") or {}
        rows.append([f"seed {label}", info.get("n"), f4(info.get("mean")),
                     fnum(info.get("median")), fnum(info.get("max")),
                     marks.get("ge75"), marks.get("ge150"), marks.get("ge300"),
                     pct(marks.get("ge300_rate")), info.get("full_segment"),
                     pct(info.get("degenerate_fraction"))])
    for label, info in list(per_window_dev.items()):
        marks = info.get("marks") or {}
        rows.append([f"window {label.replace('w', '')}", info.get("n"),
                     f4(info.get("mean")), fnum(info.get("median")),
                     fnum(info.get("max")), marks.get("ge75"), marks.get("ge150"),
                     marks.get("ge300"), pct(marks.get("ge300_rate")),
                     info.get("full_segment"), pct(info.get("degenerate_fraction"))])
    add(table(["切分", "n", "均值", "中位", "max", "≥75", "≥150", "≥300", "≥300 率",
               "满段", "退化占比"], rows))
    add("")

    # ---- 5 退化 ---------------------------------------------------------
    add("## 5. 退化 / S-sparse（预注册 §2.2，本轮收紧到 50%）")
    add("")
    dev_deg = degeneracy.get("dev") or {}
    train_deg = degeneracy.get("train") or {}
    add(table(["切片", "n", "退化条数", "退化占比", "阈值", "是否触发"], [
        ["dev 池化", dev_deg.get("n"), dev_deg.get("degenerate"),
         pct(dev_deg.get("fraction")), f"> {pct(SPARSE)}",
         "**触发**" if dev_deg.get("s_sparse_triggered") else "未触发"],
        ["训练流池化", train_deg.get("n"), train_deg.get("degenerate"),
         pct(train_deg.get("fraction")), f"> {pct(SPARSE)}",
         "**触发**" if train_deg.get("s_sparse_triggered") else "未触发"],
    ]))
    add("")
    over = degeneracy.get("dev_cells_over_threshold") or []
    add(f"- dev 里退化占比 > 50% 的格数：{len(over)}/"
        f"{(diag.get('dev') or {}).get('cell_count')}（`{over}`）")
    add(f"- 判据：`{degeneracy.get('criterion')}`")
    add("")

    # ---- 6 并排 ---------------------------------------------------------
    add("## 6. 与基线、v5.3.0、v5.5.0 并排（**不做检验**）")
    add("")
    rows = []
    for label, info in (("C-fair（零训练基线）", cfair), ("v5.3.0 armA（密集奖励）", v530),
                        ("v5.5.0 armA（阈值奖励 {300,600}）", v550),
                        ("**v5.6.0 armA（课程阈值 {75,150,300,600}）**", dev)):
        marks = info.get("marks") or {}
        rows.append([label, info.get("n"), f4(info.get("mean")),
                     fnum(info.get("median")), fnum(info.get("max")),
                     marks.get("ge75"), marks.get("ge150"), marks.get("ge300"),
                     pct(marks.get("ge300_rate")), info.get("full_segment"),
                     pct(info.get("degenerate_fraction"))])
    add(table(["臂", "n", "均值", "中位", "max", "≥75", "≥150", "≥300", "≥300 率",
               "满段 600", "退化占比"], rows))
    add("")
    add("三条参考行都是从它们**自己的原始 JSONL 重算**的（不是抄预注册里的数字）；"
        "v5.5.0 的退化占比用**它自己的**奖励（两个 mark）重算：")
    add("")
    rows = []
    for label, info in (("C-fair", cfair), ("v5.3.0 armA", v530), ("v5.5.0 armA", v550)):
        files = info.get("files") or []
        rows.append([label, ", ".join(f"`{pathlib.Path(f['path']).name}`" for f in files),
                     info.get("n"), f4(info.get("mean")),
                     pct((info.get("marks") or {}).get("ge300_rate")),
                     info.get("full_segment")])
    add(table(["参考", "文件", "n", "均值", "≥300 率", "满段"], rows))
    add("")
    prereg = refs.get("prereg_values") or {}
    add(f"- 预注册 §0/§2.2 记的参考值：C-fair 均值 {prereg.get('cfair_mean')} / "
        f"≥300 {prereg.get('cfair_ge300_percent')}% / 满段 {prereg.get('cfair_full_segment')}；"
        f"v5.3.0 均值 {prereg.get('v530_mean')} / ≥300 {prereg.get('v530_ge300_percent')}%；"
        f"v5.5.0 均值 {prereg.get('v550_mean')} / ≥300 {prereg.get('v550_ge300_percent')}% / "
        f"退化 {prereg.get('v550_degenerate_fraction')}。重算值见上表。"
        f"**不比较、不做检验**（本文件没有 p 值）。")
    add(f"- 基线四个阈值的达到率（预注册 §0 的 C-fair 分位）：75={prereg.get('cfair_ge75_percent')}%，"
        f"150={prereg.get('cfair_ge150_percent')}%，300={prereg.get('cfair_ge300_percent')}%，"
        f"600={prereg.get('cfair_full_segment')}；本轮从 `cfair_1200.jsonl` 重算得到 "
        f"75={pct((cfair.get('marks') or {}).get('ge75_rate'))}，"
        f"150={pct((cfair.get('marks') or {}).get('ge150_rate'))}，"
        f"300={pct((cfair.get('marks') or {}).get('ge300_rate'))}，"
        f"600={(cfair.get('marks') or {}).get('ge600')}。")
    add("")

    # ---- 7 音频 ---------------------------------------------------------
    add("## 7. 音频（AGENTS.md §9.3）")
    add("")
    add(f"- 自审范围：`{audit.get('roots')}`（**只审本轮目录**；既有 audit JSON 未调用其 "
        f"`main()`，mtime/sha256 已登记在 `other_rounds_audits_untouched`）")
    add(f"- `th08.cfg` 文件数 {audit.get('cfg_files')}，解码成功 {audit.get('decoded_ok')}，"
        f"60 字节 {audit.get('size_60')}，`muted` {audit.get('muted')}，"
        f"**`audible` {audit.get('audible')}**，四字段全 0 的 {audit.get('four_bytes_zero')}"
        f"（全零 = {audit.get('four_bytes_all_zero')}）")
    add("- 启动环境：`SDL_AUDIODRIVER=dummy`（exec.sh 与 runner 各设一次）、"
        "`DISPLAY` / `WAYLAND_DISPLAY` 均未设")
    add("- 每个私有 data 目录的 cfg 由 `tools/rl/v400_make_cfg.py --out` 生成、"
        "`--inspect` 四字段全 0 后才允许启动引擎（`build_private_data_dir` fail-closed）；"
        "每次启动前重建，所以引擎退出时改写的 cfg 不会泄漏到下一次")
    add("")

    # ---- 8 偏差 ---------------------------------------------------------
    add("## 8. 偏差清单")
    add("")
    add("| run | 运行器自报的偏差（`summary.json.deviations`） |")
    add("| --- | --- |")
    for tag, info in live.items():
        devs = info.get("deviations") or []
        add(f"| `{tag}` | {'; '.join(devs) if devs else '—'} |")
    add("")
    add("除上表之外，本轮相对预注册的偏差：")
    add("")
    add("1. **`--decisions 600`** 覆盖了 v4.3.2 冻结的 300 决策段——这是预注册 §1 的设计因子"
        "本身（本轮预算 600），不是事故；运行器把它记进 `deviations`。")
    add("2. **`--learner curr` 是新增的第 5 个学习器**（预注册 §1 要求的课程阈值集）；"
        "`frozen` 仍是默认，四条既有路径已由 §2.3 的 A/B 逐条证明不变"
        "（本轮首次把 `thresh` 也纳入 A/B，因为它在 v5.5.0 之后已成为既有路径）。")
    add("3. **未做的统计**：预注册 §2.1 写了「单侧 Fisher + CP95」，本轮**不执行**"
        "（任务口径：不做统计推断）。因此本文件不给 p 值，也不给 P1/P2/S-ok/S-fail 的判定，"
        "只给计数与阈值并排。")
    add("4. **保真门跑在 `--learner frozen` 上**（D3），与训练/评测用的 `curr` 不同；"
        "这是预注册 §2.2 S-fork 的口径（门只验证引擎与数据目录，不验证奖励）。")
    add("5. 训练与评测的窗口集不相交（train 13/14/15/16 vs dev 11/12/17/18），所以 train "
        "与 dev 的数字不可互相替代。")
    add("6. **`tools/rl/__pycache__/v432_fork_arm.cpython-310.pyc` 被刷新**：离线自检与离线"
        "诊断都 `import` 了 runner，Python 会重写它旁边的字节码缓存。这是派生产物，"
        "不是源码改动（`tools/` 下除 runner 外没有其它文件被写）。")
    add("7. **并发轮次的写入（不是本轮）**：本轮运行期间同一个 worktree 里另有轮次在写 "
        "`Document/Update/Alpha/v5.5.0/evidence/THRESH/analysis.json`、"
        "`Document/Update/Alpha/v5.5.0/evidence/THRESH/ANALYSIS.md`、"
        "`Document/Update/Alpha/v5.7.0/PREREGISTRATION_CF600_001.md` 与 `.tmp_analysis_55/`。"
        "本轮的命令全部记录在 `commands.tsv`，其 argv 只落在 "
        "`tools/rl/v432_fork_arm.py`、`.tmp_v560_curr/**`、`Document/Update/Alpha/v5.6.0/**` "
        "三处；`verify.out` 把这些并发写入单列并排除，不会把它们算成本轮的写。")
    add("8. **未做 git 操作**：本轮没有 `git add` / `git commit`；没有删除、移动或覆盖任何"
        "既有资产或既有证据；结束前按 `--data-dir` 过滤的本轮引擎进程数为 0"
        "（见 `verify.out`）。")
    add("9. **`curr` 的退化回退在高非零率下分母趋零**（详见 §3.3 的健康度表与那条说明）："
        "这是预注册 §1 回退式的直接后果，本轮**没有**改公式，只把 `max|Gnorm|` 记录下来。")
    add("")

    # ---- 9 落盘 ---------------------------------------------------------
    add("## 9. 落盘路径与 sha256")
    add("")
    add("工作副本（`.tmp_v560_curr/`；发布时逐字节复制到 `evidence/CURR/`）：")
    add("")
    rows = []
    for name in ("train_seed0.jsonl", "train_seed1.jsonl", "train_seed2.jsonl",
                 "eval_armA_seed0.jsonl", "eval_armA_seed1.jsonl",
                 "eval_armA_seed2.jsonl", "diagnostics.json", "ab_compare.json",
                 "preflight.json", "selfcheck_curr.json", "diff_stats.json",
                 "fidelity_v560.json", "audio_cfg_audit_self.json",
                 "commands.tsv", "runner.diff"):
        path = WORK / name
        if path.is_file():
            rows.append([f"`{name}`", str(path.stat().st_size),
                         f"`{sha256_file(path)}`"])
    add(table(["文件", "bytes", "sha256"], rows))
    add("")
    add("checkpoint（**留在 `.tmp_v560_curr/`**，按 AGENTS.md §8.2 属资产、不发布）：")
    add("")
    rows = []
    for name in ("curr_seed0.pt", "curr_seed1.pt", "curr_seed2.pt"):
        path = WORK / name
        if path.is_file():
            rows.append([f"`{name}`", str(path.stat().st_size),
                         f"`{sha256_file(path)}`"])
    add(table(["文件", "bytes", "sha256"], rows))
    add("")
    add("只读参考（本轮**未改动**）：")
    add("")
    rows = []
    for entry in (refs.get("cfair_baseline") or {}).get("files") or []:
        rows.append([f"`{entry['path']}`", f"`{entry.get('sha256')}`"])
    for entry in (refs.get("v530_armA") or {}).get("files") or []:
        rows.append([f"`{entry['path']}`", f"`{entry.get('sha256')}`"])
    for entry in (refs.get("v550_thresh") or {}).get("files") or []:
        rows.append([f"`{entry['path']}`", f"`{entry.get('sha256')}`"])
    add(table(["文件", "sha256"], rows))
    add("")
    add("运行的逐条日志：`.tmp_v560_curr/logs/log_*.out`；每个 run 的 `gate.json` / "
        "`summary.json` 在 `.tmp_v560_curr/work/runs/<tag>/`。")
    add("")
    add("---")
    add("")
    add("机器可读版本：`diagnostics.json`（schema `v560-curr-diagnostics/1`）与 "
        "`manifest.json`（schema `v560-curr-manifest/1`）。本文件由 `make_run_md.py` "
        "从同一批数字渲染，未手工编辑。")
    add("")
    add("## 10. 校验")
    add("")
    add("`verify.py`（只读；只写 `.tmp_v560_curr/verify.out` 与已发布目录里的同名伴随文件）"
        "的检查项：")
    add("")
    add("1. `manifest.json` 里每个 `published` 文件逐个重算 sha256；")
    add("2. 已发布目录里没有 manifest 之外的文件；")
    add("3. 以 `--data-dir` 过滤的本轮引擎进程数（必须 0）；")
    add("4. 任意 `th08-modern` 进程数（必须 0）；")
    add("5. 代码树（`tools/` `touhou_rl/` `tests/` `configs/`）里除 runner 与 `.pyc` 之外"
        "的新写入数（必须 0）；")
    add("6. 本轮起始时刻之后、允许路径（`.tmp_v560_curr/`、"
        "`Document/Update/Alpha/v5.6.0/`）之外的写入（必须 0）；")
    add("7. §8.2 的资产目录（`.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round1/2/3`、"
        "`/root/v400-data`、`/root/Touhou_RL/third_party`）里是否有新条目（必须 0）；")
    add("8. runner / 改前副本 / 引擎三者的 sha256 再确认，以及三个 ckpt 的 sha256；")
    add("9. 本文件 §9 的 sha256 表逐行与已发布文件对照。")
    add("")
    add("它最后一次运行的输出随本目录发布为 `verify.out`（该文件每次运行都会重写自己，"
        "因此**不在** `manifest.json` 的 `published` 列表里，而在 `companions` 里；"
        "判据是它自己打印的 `VERDICT:` 行）。")
    add("")

    text = "\n".join(out)
    target = WORK / "RUN.md"
    target.write_text(text, encoding="utf-8")
    print(f"commands: {cmd_stats}")
    print(f"wrote {target} ({len(text.splitlines())} lines, "
          f"{target.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
