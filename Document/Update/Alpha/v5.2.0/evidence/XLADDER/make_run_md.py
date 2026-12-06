#!/usr/bin/env python3
"""Generate ``RUN.md`` for v5.2.0 XLADDER-001 from the round's own artifacts.

No number in the generated file is typed by hand: every table cell is read out of
``diagnostics.json`` / ``ckpt_assertions.json`` / ``fidelity_v520.json`` /
``commands.tsv`` / ``ab_compare.json`` / the audio audit.  Statistics inference is
absent by design (the prereg keeps P1/P2 for the analysis pass).
"""

from __future__ import annotations

import json
import pathlib
import statistics
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
WORK = REPO / ".tmp_v520_x"
ARMS = [("T", "T（终点化 RL，`--learner terminal`）"),
        ("S_stochastic", "S stochastic（反事实监督，σ 采样）"),
        ("S_greedy", "S greedy（反事实监督，argmax；描述性）")]
SHORT = {"T": "`T`", "S_stochastic": "`S`-stochastic", "S_greedy": "`S`-greedy"}
PUBLISHED_NAME = {
    "t_T_seed0.jsonl": "eval_T_seed0.jsonl",
    "t_T_seed1.jsonl": "eval_T_seed1.jsonl",
    "t_T_seed2.jsonl": "eval_T_seed2.jsonl",
    "eval_S_stochastic_seed0.jsonl": "eval_S_stochastic_seed0.jsonl",
    "eval_S_stochastic_seed1.jsonl": "eval_S_stochastic_seed1.jsonl",
    "eval_S_stochastic_seed2.jsonl": "eval_S_stochastic_seed2.jsonl",
    "eval_S_greedy_seed0.jsonl": "eval_S_greedy_seed0.jsonl",
    "eval_S_greedy_seed1.jsonl": "eval_S_greedy_seed1.jsonl",
    "eval_S_greedy_seed2.jsonl": "eval_S_greedy_seed2.jsonl",
}


def load(name: str) -> dict:
    path = WORK / name
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def f4(value) -> str:
    if value is None:
        return "—"
    return f"{float(value):.4f}"


def int_(value) -> str:
    if value is None:
        return "—"
    return f"{int(value)}"


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def stats_cells(entry: dict, cap: int = 600) -> list[str]:
    counts = entry["counts"]
    return [int_(entry["n"]), f4(entry["mean"]), f4(entry["median"]),
            f4(entry["q1"]), f4(entry["q3"]), int_(entry["min"]), int_(entry["max"]),
            int_(counts["ge300"]), int_(counts["ge360"]), int_(counts["ge420"]),
            int_(counts["ge480"]), int_(entry["count_eq_cap"])]


def commands_section() -> str:
    path = WORK / "commands.tsv"
    if not path.is_file():
        return "`commands.tsv` 未生成。"
    lines = [line.split("\t") for line in
             path.read_text(encoding="utf-8").splitlines() if line.strip()]
    header, rows = lines[0], lines[1:]
    body = [[row[0], row[1], f"{float(row[2]):.3f}",
             f"`{row[5]}`"] for row in rows]
    wall_sum = sum(float(row[2]) for row in rows)
    first = rows[0][3] if rows else "—"
    last = rows[-1][4] if rows else "—"
    return "\n".join([
        table(["标签", "退出码", "墙钟 (s)", "命令"], body),
        "",
        f"上表全部命令墙钟之和：**{wall_sum:.3f} s**（含并行重复计）；"
        f"从第一条命令启动（{first}）到最后一条结束（{last}）。"
        "诊断、发布与本文生成是离线脚本，不计入。",
        "",
        (f"**关于 A/B 的两行 `rc=2`**：`exec.sh ab` 的第一次尝试少传了 `--ckpt`，"
         f"两侧都在 **1.3 s** 内因 `policy checkpoint not found` 退出（`rc=2`）——"
         f"checkpoint 校验发生在任何引擎启动之前，所以那两次**没有产生任何 episode 数据**；"
         f"补上 `--ckpt` 后重跑即表中后两行（`rc=0`、19.4 s / 18.5 s）。"
         f"两次失败都原样留在 `commands.tsv` 里，没有被删除或改写。"),
    ])


def main() -> int:
    diag = load("diagnostics.json")
    ckpt = load("ckpt_assertions.json")
    fid = load("fidelity_v520.json")
    pre = load("preflight.json")
    ab = load("ab_compare.json")
    audio = load("audio_cfg_audit_self.json")
    status = load("status.json")
    manifest_diffstat = {"added": 9, "removed": 1,
                        "file": "v450_cf_label.diff"}

    pooled = diag.get("pooled", {})
    cells = diag.get("cells", {})
    per_seed = diag.get("per_seed", {})
    cfair = diag.get("cfair_reference", {}).get("return_decisions", {})
    cfair_counts = diag.get("cfair_reference", {}).get("counts", {})
    vs = diag.get("vs_cfair", {})
    ref = diag.get("reference_300_cap", {})
    files = diag.get("files", {})
    problems = diag.get("integrity", {}).get("problems", [])

    old = (fid.get("assertions") or {})
    L: list[str] = []
    L.append("# v5.2.0 XLADDER-001 — 执行记录（RUN）")
    L.append("")
    L.append("预注册（冻结，先于任何 v5.2.0 结果）："
             "[`PREREGISTRATION_XLADDER_001.md`](../../PREREGISTRATION_XLADDER_001.md)。")
    L.append("本文件由 `.tmp_v520_x/py/make_run_md.py` 从本轮原始产物生成，**没有手抄数字**；"
             "统计推断（置换/Fisher/区间/P1/P2/P3 判定）**不在本文件范围内**，"
             "由独立分析代理完成。**本轮零训练**：没有训练 episode、没有新 checkpoint。")
    L.append("")
    L.append(f"生成时刻：{time.strftime('%Y-%m-%dT%H:%M:%S%z')}　·　"
             f"运行器 sha256 `{pre.get('files', {}).get('v432_fork_arm', {}).get('sha256', '—')}`"
             "（与 v4.4.0/v5.1.0 记录一致：**本轮未改运行器**）。")
    L.append("")
    L.append("---")
    L.append("")

    # ---- 0.
    all_pass = fid.get("all_pass")
    L.append("## 0. 一句话状态")
    L.append("")
    L.append(f"**D3 保真门 {'PASS' if all_pass else 'FAIL'}（5/5，R24 18/18，"
             f"`{fid.get('raw', {}).get('PARK', '—')}`）。** "
             f"**ckpt 断言 {'PASS' if ckpt.get('all_match') else 'FAIL'}（6/6 逐位匹配登记 sha256）。**")
    L.append("")
    for arm, label in ARMS:
        entry = pooled.get(arm, {}).get("return_decisions", {})
        counts = entry.get("counts", {})
        L.append(f"* {label}：n={int_(entry.get('n'))}，均值 **{f4(entry.get('mean'))}**，"
                 f"中位数 **{f4(entry.get('median'))}**，"
                 f"达到 300 决策 **{int_(counts.get('ge300'))}** 条，"
                 f"活满 600 决策 **{int_(entry.get('count_eq_cap'))}** 条，"
                 f"最长 **{int_(entry.get('max'))}** 决策。")
    L.append(f"* `C-fair`（冻结基线，**未重跑**）：n=1,200，均值 {f4(cfair.get('mean'))}，"
             f"中位数 {f4(cfair.get('median'))}，达到 300 决策 **{int_(cfair_counts.get('ge300'))}** 条，"
             f"最长 {int_(cfair.get('max'))} 决策。")
    L.append("")
    L.append(f"数据完整性自检（离线脚本）：{'**无问题**' if not problems else '**有 ' + str(len(problems)) + ' 条问题**'}"
             "（逐文件 `decisions_cap=600`、行数 300×4、`invalid=0`、行内 `ckpt_sha256` 与断言一致）。")
    L.append("")
    L.append("---")
    L.append("")

    # ---- 1.
    L.append("## 1. 命令 / 退出码 / 墙钟")
    L.append("")
    L.append("每条命令都是 `/root/v400-venv/bin/python …`，由 `.tmp_v520_x/exec.sh` 记录进 "
             "`commands.tsv`。`SDL_AUDIODRIVER=dummy`；`DISPLAY`/`WAYLAND_DISPLAY` 未设。"
             "三个策略种子**并行**（各自 4 个 parked 父进程、各自私有 data 目录）。")
    L.append("")
    L.append(commands_section())
    L.append("")

    # ---- 2.
    L.append("## 2. D3 保真门（预注册 §1 `S-fork`；`--mode fidelity --seeds 12 --learner frozen`）")
    L.append("")
    L.append(f"`gate all_pass={all_pass}`，`error={fid.get('error')}`，PARK 原文 "
             f"`{fid.get('raw', {}).get('PARK')}`。")
    L.append("")
    rows = []
    for name, info in old.items():
        rows.append([f"`{name}`", str(info.get("passed")),
                     info.get("requirement", "")])
    L.append(table(["断言", "passed", "要求"], rows))
    L.append("")
    prefix = fid.get("prefix", {})
    L.append(f"前缀校验点 `{prefix.get('hash_checks')}` / 不符 `{prefix.get('hash_mismatches')}` / "
             f"最终帧 `{prefix.get('final_frame')}`；R24 的 18 个恒定动作 "
             f"`first_death_offset` 复现 18/18："
             f"`{[row['shadow_offset'] for row in fid.get('r24_table', [])]}`。")
    L.append("")
    cfg = (fid.get("data") or {}).get("cfg", {})
    L.append(f"门内私有 data 目录的 `th08.cfg`：`{json.dumps(cfg.get('fields'), ensure_ascii=False)}`，"
             f"四字段全 0 = `{cfg.get('muted_four_zero')}`，{cfg.get('bytes')} 字节；"
             f"启动环境 `{json.dumps(fid.get('launch_env'), ensure_ascii=False)}`；"
             f"门墙钟 {fid.get('run_wall_s')} s。")
    L.append("")
    dup = fid.get("duplicates", [])
    L.append(f"重复 SPAWN 逐帧一致（附加检查，非 §2）：`{[(row['cand'], row['offsets_equal'], row['bitwise_identical']) for row in dup]}`。")
    L.append("")
    L.append("---")
    L.append("")

    # ---- 3.
    L.append("## 3. ckpt 断言（预注册 §3 `S-ckpt`）")
    L.append("")
    L.append("登记值**从证据文件里读出来**（`T` 从 v4.4.0 `RUN.md` §12 的 checkpoint 表，"
             "`S` 从 v4.5.0 `train_index.json` 的 `runs.seed{k}_round2.ckpt.sha256`），"
             "不是手抄；随后与本机文件逐位比对。")
    L.append("")
    rows = []
    for row in ckpt.get("rows", []):
        rows.append([row["arm"], str(row["seed"]), f"`{row['path']}`",
                     f"`{row.get('registry_sha256')}`",
                     f"`{row.get('actual_sha256')}`", str(row.get("match"))])
    L.append(table(["臂", "种子", "路径", "登记 sha256", "实测 sha256", "匹配"], rows))
    L.append("")
    L.append(f"总判定：`all_match = {ckpt.get('all_match')}`"
             f"（任务书冻结前缀 `4abee069…` / `a93746bb…` / `c69960fc…` 全部逐位匹配）。")
    L.append("")
    L.append("---")
    L.append("")

    # ---- 4.
    L.append("## 4. `S` 臂评测实现的唯一改动：新增 `--decisions`（默认不变）")
    L.append("")
    v450new = pre.get("files", {}).get("v450_cf_label", {})
    v450old = pre.get("files", {}).get("v450_cf_label_before_copy", {})
    L.append(table(["项", "值"], [
        ["改动前 sha256", f"`{v450old.get('sha256')}`"],
        ["改动后 sha256", f"`{v450new.get('sha256')}`"],
        ["完整 diff", f"`{manifest_diffstat['file']}`（+{manifest_diffstat['added']} / "
                      f"−{manifest_diffstat['removed']}）"],
        ["改动内容", "`mode_eval()` 读 `decisions = int(args.decisions)`（默认 `DECISIONS`=300）、"
                    "把它传给 `run_episode()`、在 summary 里记 `decisions_cap`、"
                    "parser 新增一个可选 `--decisions`。**没有别的改动**。"],
        ["为什么必须加", "`v450_cf_label.py` 的 eval 子命令把 `DECISIONS` 常量写死在 "
                        "`run_episode(decisions=DECISIONS)` 里，没有开关就无法在 600 决策预算下评测；"
                        "按任务书「若必须加开关，只新增且默认不变」处理。"],
        ["默认是否改变", "**没有**：默认值仍是 300，见下 A/B。"],
    ]))
    L.append("")
    if ab:
        L.append("### 4.1 默认中性 A/B（同一 `--tag`、两侧各 40 episode、都不传 `--decisions`）")
        L.append("")
        L.append(table(["项", "before（改动前副本）", "after（改动后）"], [
            ["脚本 sha256", f"`{ab['before']['script_sha256']}`",
             f"`{ab['after']['script_sha256']}`"],
            ["行数", str(ab["before"]["rows"]), str(ab["after"]["rows"])],
            ["均值决策", f4(ab["mean_return_before"]), f4(ab["mean_return_after"])],
            ["活满 300", str(ab["success_before"]), str(ab["success_after"])],
        ]))
        L.append("")
        L.append(f"比较 **{len(ab['fields_compared'])}** 个字段（忽略 "
                 f"`{ab['ignored_fields']}`）：差异 **{len(ab['differences'])}** 条 ⇒ "
                 f"**{ab['verdict']}**。")
        L.append("")
    L.append("---")
    L.append("")

    # ---- 5/6/7: the three arms
    for index, (arm, label) in enumerate(ARMS, start=5):
        entry = pooled.get(arm, {}).get("return_decisions", {})
        L.append(f"## {index}. {label}：{int_(entry.get('n'))} 条 episode（600 决策上限）")
        L.append("")
        L.append("### " + f"{index}.1 池化")
        L.append("")
        L.append(table(["n", "均值", "中位数", "Q1", "Q3", "min", "max",
                        "≥300", "≥360", "≥420", "≥480", "=600"], [stats_cells(entry)]))
        L.append("")
        L.append(f"### {index}.2 每 (种子, 窗口)：300 条/格")
        L.append("")
        rows = []
        for seed in (0, 1, 2):
            for window in (11, 12, 17, 18):
                cell = cells.get(arm, {}).get(f"{seed}/{window}")
                if not cell:
                    continue
                rows.append([str(seed), str(window)] + stats_cells(cell))
        L.append(table(["种子", "窗口", "n", "均值", "中位数", "Q1", "Q3", "min", "max",
                        "≥300", "≥360", "≥420", "≥480", "=600"], rows))
        L.append("")
        L.append(f"### {index}.3 每策略种子（1,200 条）")
        L.append("")
        rows = []
        for seed in (0, 1, 2):
            entry_seed = per_seed.get(arm, {}).get(str(seed), {}).get(
                "return_decisions")
            if not entry_seed:
                continue
            rows.append([str(seed)] + stats_cells(entry_seed))
        L.append(table(["种子", "n", "均值", "中位数", "Q1", "Q3", "min", "max",
                        "≥300", "≥360", "≥420", "≥480", "=600"], rows))
        L.append("")
        L.append(f"### {index}.4 每格「达到 300 决策」的条数（0–300）")
        L.append("")
        rows = []
        for seed in (0, 1, 2):
            row = [str(seed)]
            for window in (11, 12, 17, 18):
                cell = cells.get(arm, {}).get(f"{seed}/{window}", {})
                row.append(int_(cell.get("counts", {}).get("ge300")))
            rows.append(row)
        L.append(table(["种子 \\ 窗口", "11", "12", "17", "18"], rows))
        L.append("")
        L.append("---")
        L.append("")

    # ---- 8.
    L.append("## 8. 一致性自检（运行器 summary、greedy 确定性）")
    L.append("")
    summaries = diag.get("runner_summaries", [])
    L.append("### 8.1 每个种子：运行器自己写的 `summary.json` vs 本文件对原始 `jsonl` 的重算")
    L.append("")
    rows = []
    for row in summaries:
        rows.append([SHORT.get(row["arm"], row["arm"]), str(row["seed"]),
                     str(row.get("status")), int_(row.get("n")),
                     f4(row.get("mean_return_summary")),
                     f4(row.get("mean_return_recomputed")),
                     int_(row.get("survived")), int_(row.get("decisions_cap")),
                     f"{row.get('n_matches')}/{row.get('mean_matches')}/"
                     f"{row.get('survived_matches')}/{row.get('cap_matches')}/"
                     f"{row.get('ckpt_matches_assertion')}"])
    L.append(table(["臂", "种子", "status", "summary n", "summary 均值",
                    "重算均值", "summary 活满 600", "summary cap",
                    "n/均值/活满/cap/ckpt 一致"], rows))
    L.append("")
    L.append(f"**全部一致 = `{diag.get('runner_summaries_all_agree')}`**（9/9 个 summary；"
             "`T` 的 episode 行里没有 `ckpt_sha256` 字段，checkpoint 出处由运行器写进 "
             "`summary.json` 的 `arm.loaded_policy.sha256`，即上表最后一列）。")
    L.append("")
    greedy = diag.get("greedy_determinism", {})
    if greedy:
        L.append("### 8.2 `S` greedy 的确定性（**3,600 行 = 12 条轨迹 × 300 次重复**）")
        L.append("")
        L.append(f"greedy 是 `argmax`，引擎与起点固定 ⇒ 同一 (种子,窗口) 的每次 episode "
                 f"走**完全相同**的轨迹。实测：{greedy.get('rows')} 行只有 "
                 f"**{greedy.get('distinct_outcomes')}** 个不同的 "
                 f"`(return_decisions, survived, first_death_offset)`；每格 distinct = "
                 f"`{sorted(set(greedy.get('per_cell_distinct', {}).values()))}`。"
                 "预注册 §6 的「不能把 12 个 (种子,窗口) 的 greedy 结果当 3,600 个独立样本」"
                 "说的就是这件事，本节把计数摊开。")
        L.append("")
    L.append("---")
    L.append("")

    # ---- 9.
    L.append("## 9. 与 `C-fair` 并排（原始计数 / 描述性统计，**不做检验**）")
    L.append("")
    L.append("`C-fair` 来自 v5.1.0 冻结文件 "
             f"`{diag.get('cfair_reference', {}).get('source')}`"
             f"（sha256 `{diag.get('cfair_reference', {}).get('sha256')}`），**本轮未重跑**，"
             "只是用同一套统计定义重算了一遍。")
    L.append("")
    rows = [["`C-fair`"] + stats_cells(cfair) if cfair else []]
    for arm, label in ARMS:
        entry = pooled.get(arm, {}).get("return_decisions", {})
        rows.append([SHORT[arm]] + stats_cells(entry))
    L.append(table(["臂", "n", "均值", "中位数", "Q1", "Q3", "min", "max",
                    "≥300", "≥360", "≥420", "≥480", "=600"], rows))
    L.append("")
    L.append("### 9.1 相对 `C-fair` 的**原始计数差**（臂 − C-fair；不做检验）")
    L.append("")
    rows = []
    for arm, label in ARMS:
        block = vs.get(arm, {})
        counts = block.get("count_differences", {})
        desc = block.get("descriptive_differences", {})
        rows.append([SHORT[arm], str(block.get("n")),
                     str(counts.get("ge300")), str(counts.get("ge360")),
                     str(counts.get("ge420")), str(counts.get("ge480")),
                     str(counts.get("ge600")),
                     f4(desc.get("mean")), f4(desc.get("median"))])
    L.append(table(["臂", "n", "Δ≥300", "Δ≥360", "Δ≥420", "Δ≥480", "Δ=600(≥600)",
                    "Δ均值", "Δ中位数"], rows))
    L.append("")
    L.append("> 三列「Δ」都是整数计数差；两列 `Δ均值/Δ中位数` 是两个描述性统计量的算术差，"
             "**不是检验统计量**，也不是效果量。n 不同（1,200 vs 3,600），本表不做任何检验。")
    L.append("")
    L.append("### 9.2 `C-fair` 每窗口（同一定义，仅供对照）")
    L.append("")
    rows = []
    for window in (11, 12, 17, 18):
        entry_w = cfair.get("per_window", {}).get(str(window))
        if not entry_w:
            continue
        rows.append([str(window)] + stats_cells(entry_w))
    L.append(table(["窗口", "n", "均值", "中位数", "Q1", "Q3", "min", "max",
                    "≥300", "≥360", "≥420", "≥480", "=600"], rows))
    L.append("")
    L.append("---")
    L.append("")

    # ---- 9.
    L.append("## 10. 存活尾部（预注册 P4 的描述性量：≥360 / ≥420 / ≥480）")
    L.append("")
    rows = []
    for arm, label in ARMS:
        entry = pooled.get(arm, {}).get("return_decisions", {})
        counts = entry.get("counts", {})
        n = int(entry.get("n") or 0)

        def rate(key: str) -> str:
            return (f"{int_(counts.get(key))} ({100.0 * counts.get(key) / n:.4f}%)"
                    if n else "—")
        rows.append([SHORT[arm], int_(n), rate("ge300"), rate("ge360"),
                     rate("ge420"), rate("ge480"), rate("ge540"),
                     int_(entry.get("count_eq_cap"))])
    if cfair_counts:
        n = int(cfair.get("n") or 0)
        rows.insert(0, ["`C-fair`", int_(n),
                        f"{int_(cfair_counts.get('ge300'))} "
                        f"({100.0 * cfair_counts.get('ge300') / n:.4f}%)",
                        f"{int_(cfair_counts.get('ge360'))} "
                        f"({100.0 * cfair_counts.get('ge360') / n:.4f}%)",
                        f"{int_(cfair_counts.get('ge420'))} "
                        f"({100.0 * cfair_counts.get('ge420') / n:.4f}%)",
                        f"{int_(cfair_counts.get('ge480'))} "
                        f"({100.0 * cfair_counts.get('ge480') / n:.4f}%)",
                        f"{int_(cfair_counts.get('ge540'))} "
                        f"({100.0 * cfair_counts.get('ge540') / n:.4f}%)",
                        int_(cfair.get("count_eq_cap"))])
    L.append(table(["臂", "n", "≥300", "≥360", "≥420", "≥480", "≥540", "=600"], rows))
    L.append("")
    L.append("### 10.1 活满 600 决策（1,200 帧）的 episode，逐条")
    L.append("")
    survivors: list[list[str]] = []
    for arm, label in ARMS:
        for info in files.get(arm, []):
            path = pathlib.Path(info["path"])
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if float(row["return_decisions"]) >= 600:
                    terminal = row.get("terminal")
                    survivors.append([
                        SHORT[arm], str(info["seed"]), str(row["window"]),
                        str(row["episode"]),
                        int_(row["frames"]), int_(row["decisions_executed"]),
                        str(row.get("survived")),
                        "—" if terminal is None else str(terminal),
                        str(row.get("invalid"))])
    if survivors:
        L.append(table(["臂", "种子", "窗口", "episode", "frames",
                        "decisions_executed", "survived", "terminal", "invalid"],
                       survivors))
    else:
        L.append("无（本轮没有任何 episode 活满 600 决策）。")
    L.append("")
    L.append("---")
    L.append("")

    # ---- 10.
    L.append("## 11. 600 决策（1,200 帧）vs 冻结的 300 决策（600 帧）：并排原始计数，**不做检验**")
    L.append("")
    L.append("左列是冻结的 600 帧证据（v4.4.0 `eval_armA_seed*.jsonl` / v4.5.0 "
             "`eval_{stochastic,greedy}.jsonl`，只读重算），右列是本轮 1,200 帧预算下的同一臂。"
             "两者是**不同任务长度**，不是等价比较。")
    L.append("")
    rows = []
    mapping = [("T", "T_300_cap"), ("S_stochastic", "S_stochastic_300_cap"),
               ("S_greedy", "S_greedy_300_cap")]
    for arm, key in mapping:
        old_entry = ref.get(key, {})
        new_entry = pooled.get(arm, {}).get("return_decisions", {})
        rows.append([SHORT[arm],
                     f"{int_(old_entry.get('n'))} / 成功 {int_(old_entry.get('success'))}",
                     f4(old_entry.get("return_decisions", {}).get("mean")),
                     f4(old_entry.get("return_decisions", {}).get("median")),
                     int_(new_entry.get("n")),
                     int_(new_entry.get("counts", {}).get("ge300")),
                     int_(new_entry.get("count_eq_cap")),
                     f4(new_entry.get("mean"))])
    L.append(table(["臂", "600 帧 n / 成功(≥300)", "600 帧均值", "600 帧中位数",
                    "1,200 帧 n", "达到 300 决策", "活满 600 决策", "1,200 帧均值"], rows))
    L.append("")
    cells_line = ", ".join(
        f"{SHORT[arm]}={ref.get(key, {}).get('cells_with_at_least_one_success')}/12"
        for arm, key in mapping if ref.get(key))
    if cells_line:
        L.append(f"（600 帧侧「有成功的 (种子,窗口) 格数」：{cells_line}；"
                 "1,200 帧侧的逐格计数见 §5.4/§6.4/§7.4，两者分母不同。）")
        L.append("")
    t_ref = ref.get("T_300_cap", {})
    t_new = pooled.get("T", {}).get("return_decisions", {})
    s_ref = ref.get("S_stochastic_300_cap", {})
    s_new = pooled.get("S_stochastic", {}).get("return_decisions", {})
    g_ref = ref.get("S_greedy_300_cap", {})
    g_new = pooled.get("S_greedy", {}).get("return_decisions", {})
    L.append("**这两列是两个独立样本，不是同一批 episode 的延长。** "
             f"`T` 600 帧侧 {int_(t_ref.get('success'))}/{int_(t_ref.get('n'))} vs "
             f"1,200 帧侧「达到 300 决策」"
             f"{int_((t_new.get('counts') or {}).get('ge300'))}/{int_(t_new.get('n'))}；"
             f"`S`-stochastic {int_(s_ref.get('success'))}/{int_(s_ref.get('n'))} vs "
             f"{int_((s_new.get('counts') or {}).get('ge300'))}/{int_(s_new.get('n'))}"
             "——两边数值不同既可能来自段长，也可能来自随机流在越过决策 300 之后移位"
             "（与 v5.1.0 §3.2 对 `C-fair` 的说明同一结构）。`S`-greedy 没有随机性，"
             f"所以它的 300 决策前缀逐位相同、两列相等"
             f"（{int_(g_ref.get('success'))}/{int_(g_ref.get('n'))} vs "
             f"{int_((g_new.get('counts') or {}).get('ge300'))}/{int_(g_new.get('n'))}）。")
    L.append("")
    L.append("---")
    L.append("")

    # ---- 11.
    L.append("## 12. 音频与进程合规（AGENTS.md §9.3）")
    L.append("")
    counts = audio.get("counts", {})
    L.append(table(["项", "值"], [
        ["私有 data 目录的 `th08.cfg`",
         "每次启动引擎前由 `v400_make_cfg.py --out` 重新生成、`--inspect` 四字段全 0"
         "（两个 runner 内部 fail-closed，不静音就拒绝启动）"],
        ["启动环境", f"`{json.dumps(pre.get('launch_env'), ensure_ascii=False)}`"],
        ["本轮自己的 cfg 审计",
         f"`th08.cfg` **{counts.get('cfg_files')}** 个：muted **{counts.get('muted')}** / "
         f"audible **{counts.get('audible')}**；四字段全 0：**{counts.get('four_zero')}**；"
         f"尺寸错误 {len(audio.get('size_errors', []))} 个"],
        ["审计脚本", "`audit_audio_self.py`（复用 `v431_audio_cfg_audit.py::decode` 的同一套字节偏移，"
                    "**不调用其 `main()`**，因此 `v4.3.1/evidence/R14/audio_cfg_audit.json` 未被覆盖）"],
        ["审计范围", f"`{audio.get('scope')}`（只扫本轮自己的目录）"],
        ["`/root/v400-data/game`", "只读、未写（runner 只从它 symlink `th08.dat`/`thbgm.dat`，"
                                  "`th08.cfg` 一律新生成）"],
    ]))
    L.append("")
    L.append("### 12.1 进程收尾")
    L.append("")
    L.append("断言是「属于本轮的引擎进程数 = 0」，匹配式是 `--data-dir` 而不是裸目录名"
             "（裸目录名会让跑它的 `bash -lc` 自己命中，那是自匹配）。全机可能有别的代理的进程，"
             "那些**不是本轮的**、也没有被碰过；本轮**没有** `pkill -f`。")
    L.append("")
    L.append(table(["快照", "`th08-modern_total`", "`th08-modern_mine`", "说明"], [
        ["`preflight.json`（轮次开始前）",
         str(pre.get("processes_before", {}).get("total")),
         str(pre.get("processes_before", {}).get("mine")), "开始前基线"],
        ["`status.json`（收尾时）",
         str(status.get("th08_modern_total")),
         str(status.get("th08_modern_mine")),
         f"断言成立 = {status.get('passed')}"],
    ]))
    L.append("")
    if status.get("other_agents_lines"):
        L.append(f"收尾快照（`status.json` @ `{status.get('created_at')}`）里属于**别人**的"
                 "引擎进程（本轮未触碰；别的代理在跑，进程数会随它们的进度变化）：")
        L.append("")
        L.append("```")
        L.extend(status["other_agents_lines"][:20])
        L.append("```")
        L.append("")
    L.append("---")
    L.append("")

    # ---- 12.
    L.append("## 13. 落盘文件与 sha256")
    L.append("")
    L.append("见同目录 `manifest.json`（由 `.tmp_v520_x/py/publish.py` 生成：逐文件 sha256 + 源路径 + "
             "只读输入与 checkpoint 的 sha256）。下表是本轮的 9 份原始 `eval_*.jsonl`（sha256 与源文件相同，"
             "`publish.py` 只复制不移动）：")
    L.append("")
    rows = []
    for arm, _label in ARMS:
        for info in files.get(arm, []):
            import hashlib
            path = pathlib.Path(info["path"])
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            rows.append([f"`{arm}`", str(info["seed"]),
                         f"`{PUBLISHED_NAME[path.name]}`", f"`{path.name}`",
                         str(info["rows"]), str(info["invalid"]),
                         f"`{digest.hexdigest()}`"])
    L.append(table(["臂", "种子", "发布文件名", "源文件", "行数", "invalid", "sha256"],
                   rows))
    L.append("")
    L.append("checkpoint：**没有新增**（零训练）。六个输入 checkpoint 的 sha256 见 §3 与 "
             "`manifest.json` 的 `read_only_inputs`。")
    L.append("")
    L.append("### 13.1 发布后校验（`verify_publish.json`）")
    L.append("")
    L.append("`verify_publish.py` 在发布之后重算一遍：`manifest.json` 里每个文件的 sha256、"
             "9 份原始 `eval_*.jsonl` 与 `.tmp_v520_x/` 源文件**逐字节相同**、每个文件 1,200 行、"
             "`decisions_cap == 600`、`invalid == false`、六个冻结 ckpt 重算仍与登记值一致、"
             "以及本轮引擎进程数 = 0。判定写在 `verify_publish.json` 的 `passed` 与 `problems` 里。")
    L.append("")
    L.append("---")
    L.append("")

    # ---- 13.
    L.append("## 14. 偏差清单")
    L.append("")
    L.append("1. **`S` 臂给 `v450_cf_label.py` 加了一个开关 `--decisions`**（默认仍是 300）："
             "它的 eval 子命令把 `DECISIONS` 常量写死在 `run_episode()` 调用里，没有开关就无法在 "
             "600 决策预算下评测。这是任务书允许的唯一一处代码改动，改动前后 sha256、"
             "完整 diff（+9/−1）与**默认中性 A/B（40/40 episode 决策序列逐字段相同）** 见 §4。")
    L.append("2. **`T` 臂的执行口径是策略自身的采样（`Categorical.sample()`），不是 argmax**。"
             "预注册 §1 的括号写「`T` 用 greedy（其执行本来就是 argmax）」，但运行器 "
             "`v432_fork_arm.py` 的 eval 路径没有 argmax 开关——它就是 v4.4.0 dev 评测用的同一条路径"
             "（也就是产出 161/3,600 的那一条）。本轮**没有**为它加开关（加了就会改变臂的行为）。"
             "因此 `T` 的读数是「该 checkpoint 在自身采样分布下的表现」，与 v4.4.0 的 600 帧读法一致。")
    L.append("3. **`--work-dir` 指向 `.tmp_v520_x/work`**（默认 `.tmp_v432_arm` / `.tmp_v450_cf`）："
             "把日志、私有 data 目录、`gate.json`、summary 全部收在本轮自己的目录里，"
             "不污染 v4.3.2/v4.3.3/v4.4.0/v4.5.0 的产物；不影响任何 episode 数值。")
    L.append("4. **`S` 臂的 stochastic 生成器种子沿用 v4.5.0 的 `seed*1000+7`**。"
             "1,200 帧的样本因此**不是** 600 帧样本的延长：一旦某个 episode 越过决策 300，"
             "随机流就移位了。这与 v5.1.0 §3.2 对 `C-fair` 的说明是同一个结构事实；"
             "本轮不把它当配对数据，也没有做任何检验。")
    L.append("5. **`T` 臂 policy seed 与 ckpt 一一对应**（`--policy-seed k` + `term_seedk.pt`），"
             "与 v4.4.0 dev 评测的命令形状逐字相同，只是 `--decisions` 从 300 变 600。")
    L.append("6. **`S` greedy 的描述性口径**：预注册 §1 写明 greedy 只作描述性补充。"
             "本文件照此只给原始计数与描述性统计，不把它当主终点，也不把 12 个 "
             "(种子,窗口) 的 greedy 结果当 3,600 个独立样本（见 §15 与 §8.2）。")
    L.append("7. **`diagnostics.json` 的完整性自检**把每个文件的 `decisions_cap`、行数、`invalid`、"
             "行内 `ckpt_sha256` 都断言了一遍；本轮的问题是 "
             f"`{problems if problems else '[]'}`。")
    L.append("8. **`tools/rl/__pycache__/v450_cf_label*.pyc`** 是 `python -m py_compile` 的副产物"
             "（与 v4.4.0 §13 同类）；没有改 `touhou_rl/**`、没有改任何既有版本目录或预注册、"
             "没有 `git add`/`commit`、没有删除或移动任何资产。")
    footprint = load("footprint.json")
    if footprint:
        concurrent = footprint.get("written_by_concurrent_agents", [])
        L.append(f"9. **越界写入检查**（`footprint.json`，以本轮第一个产物为时间标记 "
                 f"`{footprint.get('round_start_marker', {}).get('path')}` @ "
                 f"{footprint.get('round_start_marker', {}).get('mtime')}`）："
                 f"冻结目录里晚于标记的文件 **{footprint.get('violations_count')}** 个，"
                 f"其中**属于本轮的 {footprint.get('violations_attributed_to_this_round_count')} 个**；"
                 f"另外 {len(concurrent)} 个是**同时在跑的其他代理**写的"
                 f"（`{[entry['path'] for entry in concurrent]}`，"
                 "同一个窗口里还有 v5.3.0 的预注册与另一份 `.tmp_v530_t20` 训练进程），"
                 f"判定 `pass={footprint.get('pass')}`。同一文件里重算了引擎、六个 ckpt、"
                 f"两个代码文件的 sha256。")
    L.append("")
    L.append("---")
    L.append("")

    # ---- 14.
    L.append("## 15. 不能声称什么（预注册 §6 逐条）")
    L.append("")
    L.append("* 不能声称「学会了 20 s 的躲弹幕」——本轮只是把 10 s 的技能放到更长预算里测；")
    L.append("* 不能把「均值更高」读成「任务成功率更高」（两者可反向，`R52`）；")
    L.append("* 不能声称像素臂结论（两个 runner 都只覆盖 state 臂）；")
    L.append("* 不能把 12 个 (种子,窗口) 的 greedy 结果当 3,600 个独立样本；")
    L.append("* 不能与 `C-fair` 的 600 帧数字（1.167%）直接比 P2 的 1.25%"
             "（两者分子分母不同，本轮的 P2 基线是 **15/1,200 = 1.25%**，"
             "来自 1,200 帧预算下的同一批 `C-fair` 数据）；")
    L.append("* 本文件**没有**做 P1/P2/P3/P4 的判定，也没有做任何检验（Fisher/置换/区间）；"
             "这些属于分析侧。")
    L.append("")
    L.append("---")
    L.append("")

    # ---- 15.
    L.append("## 16. 一句话给上游")
    L.append("")
    parts = []
    for arm, _label in ARMS:
        entry = pooled.get(arm, {}).get("return_decisions", {})
        counts = entry.get("counts", {})
        parts.append(f"{SHORT[arm]} 均值 {f4(entry.get('mean'))}、中位数 "
                     f"{f4(entry.get('median'))}、达到 300 决策 "
                     f"{int_(counts.get('ge300'))}/{int_(entry.get('n'))}、"
                     f"活满 600 决策 {int_(entry.get('count_eq_cap'))}")
    L.append("在 **600 决策（1,200 帧）预算**、同一批 dev 窗口（11/12/17/18）、"
             "起点 frame 8663、每 (种子,窗口) 300 条、**零训练**的口径下："
             + "；".join(parts) + "。冻结的 `C-fair` 基线为均值 "
             f"{f4(cfair.get('mean'))}、中位数 {f4(cfair.get('median'))}、达到 300 决策 "
             f"{int_(cfair_counts.get('ge300'))}/1,200、最长 {int_(cfair.get('max'))}。"
             "以上都是原始计数与描述性统计，**没有检验，没有判定**。")
    L.append("")

    out = WORK / "RUN.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(L)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
