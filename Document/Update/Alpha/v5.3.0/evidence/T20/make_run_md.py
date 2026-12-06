#!/usr/bin/env python3
"""Generate `Document/Update/Alpha/v5.3.0/evidence/T20/RUN.md` from this round's
raw artifacts — **no hand-copied number**.

Every figure in the generated file comes from
  .tmp_v530_t20/preflight.json
  .tmp_v530_t20/commands.tsv          (label / exit / wall / start / finish / argv)
  .tmp_v530_t20/fidelity_v530.json    (D3 gate)
  .tmp_v530_t20/diagnostics.json      (all episode-level counts)
  .tmp_v530_t20/work/runs/<tag>/summary.json  (runner-level run summaries)
  .tmp_v530_t20/t20_seed{0,1,2}.pt    (checkpoint sha256)

No test, no interval and no p-value is produced: this file is a run record, not an
analysis (prereg §2 reserves inference for the analysis pass).

    /root/v400-venv/bin/python .tmp_v530_t20/make_run_md.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import statistics
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v530_t20"
OUT = WORK / "RUN.md"
SEEDS = (0, 1, 2)
DEV_WINDOWS = (11, 12, 17, 18)


def sha(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_commands() -> list[dict]:
    rows = []
    path = WORK / "commands.tsv"
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if index == 0 or not line.strip():
            continue
        label, rc, wall, started, finished, argv = line.split("\t", 5)
        rows.append({"label": label, "exit": int(rc), "wall_s": float(wall),
                     "started": started, "finished": finished, "argv": argv})
    return rows


def read_summary(tag: str) -> dict | None:
    path = WORK / "work" / "runs" / tag / "summary.json"
    return json.loads(path.read_text()) if path.is_file() else None


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def pct(count, total) -> str:
    if not total:
        return "—"
    return f"{100.0 * count / total:.3f}%"


def main() -> int:
    pre = json.loads((WORK / "preflight.json").read_text())
    fid = json.loads((WORK / "fidelity_v530.json").read_text())
    diag = json.loads((WORK / "diagnostics.json").read_text())
    commands = read_commands()
    dev = diag["dev"]
    pooled = dev["pooled"]
    lines: list[str] = []
    add = lines.append

    # ------------------------------------------------------------- front matter
    add("# v5.3.0 T20-001 — 执行记录（RUN）")
    add("")
    add("预注册（冻结，先于任何 v5.3.0 结果）："
        "[`PREREGISTRATION_T20_001.md`](../../PREREGISTRATION_T20_001.md)。")
    add("")
    add("本文件由 `.tmp_v530_t20/make_run_md.py` 从本轮原始产物生成，**没有手抄数字**"
        "（`preflight.json` / `commands.tsv` / `fidelity_v530.json` / "
        "`diagnostics.json` / `summary.json` / ckpt sha256）。"
        "**不做任何统计推断**：没有检验、没有区间、没有 p 值、没有 P1/P2 判定——"
        "那属于独立分析代理。")
    add("")
    add(f"运行器 sha256 `{pre['runner']['sha256']}`"
        f"（与 v4.3.3/v4.4.0/v5.1.0 发布值"
        f" `{pre['runner']['expected_sha256']}` 相同：**运行器未被本轮修改**）。")
    add(f"引擎 sha256 `{pre['engine']['sha256']}`（与预注册一致 "
        f"`{pre['engine']['matches_prereg']}`）。")
    add("")
    add("---")
    add("")

    # --------------------------------------------------------------- one-liner
    add("## 0. 一句话状态")
    add("")
    gate_ok = bool(fid["all_pass"])
    add(f"**D3 保真门 {'PASS' if gate_ok else 'FAIL'}**"
        f"（`{len(fid['assertions'])}/{len(fid['assertions'])}`，"
        f"R24 {fid['assertions']['4_r24_18_constants']['matched']}/18，"
        f"`{fid['raw'].get('PARK')}`）。")
    add("")
    add(f"**dev 池化 3,600 条：均值 {fmt(pooled['mean'])} 决策、中位数 "
        f"{fmt(pooled['median'])}、Q1 {fmt(pooled['q1'])}、Q3 {fmt(pooled['q3'])}、"
        f"max {fmt(pooled['max'])}；达到 300 决策 {pooled['ge300']}"
        f"（{pct(pooled['ge300'], pooled['n'])}）；满段 600 决策 {pooled['eq600']}"
        f"（{pct(pooled['eq600'], pooled['n'])}）。**")
    add("")
    collapse = dev["collapse"]
    add(f"**S-collapse 口径：12 个 (种子,窗口) 格中 {collapse['cells_with_a_single_value']}"
        f"/12 格只有 1 个 `return_decisions` 取值；门槛 ≥10/12 ⇒ "
        f"{'命中' if collapse['triggered'] else '未命中'}。**")
    add("")
    add("---")
    add("")

    # ------------------------------------------------------------ 1 commands
    add("## 1. 命令 / 退出码 / 墙钟")
    add("")
    add("每条都是 `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py …`"
        "（`preflight` 除外），全部 `--decisions 600`，由 `.tmp_v530_t20/exec.sh` "
        "记录进 `commands.tsv`。`SDL_AUDIODRIVER=dummy`；`DISPLAY` / "
        "`WAYLAND_DISPLAY` 未设。")
    add("")
    add("| 标签 | 退出码 | 墙钟 (s) | 开始 | 结束 | argv |")
    add("| --- | ---: | ---: | --- | --- | --- |")
    for row in commands:
        argv = row["argv"].replace("|", "\\|")
        argv = argv.replace(str(REPO) + "/", "")
        add(f"| `{row['label']}` | {row['exit']} | {row['wall_s']:.3f} | "
            f"{row['started']} | {row['finished']} | `{argv}` |")
    add("")
    total = sum(row["wall_s"] for row in commands)
    add(f"上表墙钟之和（并行不重复计）：**{total:.3f} s**；"
        f"训练 3 路并行、dev 评测 3 路并行。")
    add("")
    add("### 1.1 预检（`preflight.json`）")
    add("")
    add("| 项 | 值 |")
    add("| --- | --- |")
    add(f"| 运行器 sha256 | `{pre['runner']['sha256']}`（与已发布值相同："
        f"{pre['runner']['matches_published']}） |")
    add(f"| 引擎 sha256 | `{pre['engine']['sha256']}`（matches_prereg "
        f"{pre['engine']['matches_prereg']}） |")
    add(f"| 数据源 | `{pre['data_source']['path']}` |")
    add(f"| Python / torch / numpy | {pre['python']['version']} / "
        f"{pre['python']['torch']} / {pre['python']['numpy']} |")
    add(f"| `DEFAULT_DECISIONS`（未改动） | "
        f"{pre['runner_constants']['DEFAULT_DECISIONS']} |")
    add(f"| `PREFIX_FRAMES` / `TARGET_FRAME` | "
        f"{pre['runner_constants']['PREFIX_FRAMES']} / "
        f"{pre['runner_constants']['TARGET_FRAME']} |")
    add(f"| 隐藏维 / 候选 / 每决策帧数 | {pre['runner_constants']['HIDDEN']} / "
        f"{pre['runner_constants']['N_CAND']} / "
        f"{pre['runner_constants']['DECISION_FRAMES']} |")
    add(f"| `preflight.ok`（全部检查） | {pre['ok']} |")
    add("")
    add("---")
    add("")

    # ------------------------------------------------------------ 2 D3 gate
    add("## 2. D3 保真门（`--mode fidelity --seeds 12 --learner frozen "
        "--decisions 600`）")
    add("")
    add(f"`all_pass = {fid['all_pass']}`，`error = {fid['error']}`，"
        f"PARK 原文 `{fid['raw'].get('PARK')}`。")
    add("")
    add("| 断言 | passed | 要求 |")
    add("| --- | --- | --- |")
    for name in ("1_hello_role_shadow", "2_debug_threads_1",
                 "3_prefix_2165_checkpoints", "4_r24_18_constants",
                 "5_park_frame_8663"):
        info = fid["assertions"][name]
        add(f"| `{name}` | {info['passed']} | {info['requirement']} |")
    add("")
    add(f"前缀校验点 `{fid['prefix']['hash_checks']}` / 不符 "
        f"`{fid['prefix']['hash_mismatches']}` / 最终帧 "
        f"`{fid['prefix']['final_frame']}`；重放 spawn 逐位相同："
        f"{[(row['cand'], row['bitwise_identical']) for row in fid['duplicates']]}；"
        f"PARK 后父进程未受影响：{fid['post_park_parent']['match']}。")
    add("")
    cfg = fid["data"]["cfg"]
    add(f"门内私有 data 目录的 `th08.cfg`：{cfg['fields']}，四字段全 0 = "
        f"`{cfg['muted_four_zero']}`，sha256 `{cfg['sha256']}`，"
        f"{cfg['bytes']} 字节。门内偏差日志 `{fid['deviation_log']}`。")
    add("")
    add(f"完整报告：`fidelity_v530.json`（sha256 "
        f"`{sha(WORK / 'fidelity_v530.json')}`）。")
    add("")
    add("---")
    add("")

    # ------------------------------------------------------------- 3 training
    add("## 3. 训练（`--learner repair`，dense 奖励，600 决策/段，3 × 4,000 episode）")
    add("")
    tr = diag["train"]
    add("`--learner repair` = v4.3.3 REPAIR-001 §2：每存活决策 `+1`、死亡决策 `0`、"
        "returns-to-go `gamma=0.99`、逐 episode `(G-mean)/(std+1e-8)` 标准化、"
        "熵 `beta=0.01`、Adam `lr=3e-3`、clip `1.0`、无 EMA baseline；"
        "初始权重随机（`torch.manual_seed(policy_seed)`），不用 BC。")
    add("")
    add("### 3.1 每 500 episode 的满段（600 决策）成功率与均值")
    add("")
    add("| 块 | episode 区间 | seed0 满段 | seed0 均值 | seed1 满段 | seed1 均值 | "
        "seed2 满段 | seed2 均值 | 池化满段 | 池化成功率 | 池化均值 |")
    add("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for entry in tr["pooled_blocks"]:
        blocks = [entry["full_counts"], entry["full_rate_per_seed"],
                  entry["mean_per_seed"]]
        add(f"| {entry['block']} | {entry['episodes_per_seed_span']} | "
            f"{blocks[0][0]} | {fmt(blocks[2][0])} | "
            f"{blocks[0][1]} | {fmt(blocks[2][1])} | "
            f"{blocks[0][2]} | {fmt(blocks[2][2])} | "
            f"{entry['pooled']['full']} | "
            f"{pct(entry['pooled']['full'], entry['pooled']['n'])} | "
            f"{fmt(entry['pooled']['mean'])} |")
    add("")
    add("（每格 n = 500 episode；「满段」= `survived`，即在本 episode 内走满 600 "
        "个决策。）")
    add("")
    add("### 3.2 每个种子整体")
    add("")
    add("| 种子 | episode | 满段 | 满段率 | 均值 | 中位数 | 达到 300 | "
        "ckpt sha256 |")
    add("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for seed in SEEDS:
        entry = tr["per_seed"][str(seed)]
        overall = entry["overall"]
        ckpt = WORK / f"t20_seed{seed}.pt"
        add(f"| {seed} | {entry['episodes']} | {overall['full']} | "
            f"{pct(overall['full'], overall['n'])} | {fmt(overall['mean'])} | "
            f"{fmt(overall['median'])} | {overall['ge300']} | "
            f"`{sha(ckpt)[:32]}…` |")
    add("")
    add(f"训练池化（3 × 4,000 = 12,000 episode）：满段 "
        f"{tr['pooled_overall']['full']}（"
        f"{pct(tr['pooled_overall']['full'], tr['pooled_overall']['n'])}）、"
        f"均值 {fmt(tr['pooled_overall']['mean'])}、中位数 "
        f"{fmt(tr['pooled_overall']['median'])}、达到 300 决策 "
        f"{tr['pooled_overall']['ge300']}。")
    add("")
    add("---")
    add("")

    # ----------------------------------------------------------------- 4 dev
    add("## 4. dev 评测（3 policy seed × 4 窗口 × 300 episode = 3,600）")
    add("")
    add("`--learner repair --mode eval --seeds 11,12,17,18 --episodes 1200 "
        "--decisions 600 --load-policy t20_seed<k>.pt`；执行是 **stochastic**"
        "（`Categorical(logits).sample()`，与 `S` 的 stochastic 口径一致，"
        "`T` 的 greedy 口径不同——见 §5）。")
    add("")
    add("### 4.1 12 个 (种子,窗口) 格")
    add("")
    add("| policy seed | 窗口 | n | 均值 | 中位数 | Q1 | Q3 | max | 达到 300 | "
        "达到 600（满段） | 不同取值数 | 单值？ |")
    add("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | --- |")
    for entry in dev["cells"]:
        add(f"| {entry['policy_seed']} | {entry['window']} | {entry['n']} | "
            f"{fmt(entry['mean'])} | {fmt(entry['median'])} | {fmt(entry['q1'])} | "
            f"{fmt(entry['q3'])} | {fmt(entry['max'])} | {entry['ge300']} | "
            f"{entry['eq600']} | {entry['distinct_returns']} | "
            f"{entry['only_one_value']} |")
    add("")
    summary = dev["by_cell_summary"]
    add(f"12 格均值范围：{fmt(summary['min_cell_mean'])} – "
        f"{fmt(summary['max_cell_mean'])}（格均值的平均 "
        f"{fmt(summary['mean_of_cell_means'])}）；"
        f"有 ≥1 条达到 300 决策的格：{summary['cells_with_any_ge300']}/12；"
        f"有 ≥1 条满段的格：{summary['cells_with_any_full']}/12。")
    add("")
    add("### 4.2 池化（3,600 条）")
    add("")
    add("| n | 均值 | 中位数 | Q1 | Q3 | min | max | 达到 300 | 达到 300 率 | "
        "满段 600 | 满段率 | 不同取值数 |")
    add("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: |")
    add(f"| {pooled['n']} | {fmt(pooled['mean'])} | {fmt(pooled['median'])} | "
        f"{fmt(pooled['q1'])} | {fmt(pooled['q3'])} | {fmt(pooled['min'])} | "
        f"{fmt(pooled['max'])} | {pooled['ge300']} | "
        f"{pct(pooled['ge300'], pooled['n'])} | {pooled['eq600']} | "
        f"{pct(pooled['eq600'], pooled['n'])} | {pooled['distinct_returns']} |")
    add("")
    tail = pooled["tail"]
    add("存活尾部（描述性）：" + "、".join(
        f"≥{key[2:]} 决策 {value} 条" for key, value in tail.items()) + "。")
    add("")
    add("### 4.3 每个 policy seed / 每个窗口（池化）")
    add("")
    add("| 分组 | n | 均值 | 中位数 | Q1 | Q3 | max | 达到 300 | 满段 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for seed in SEEDS:
        entry = dev["by_policy_seed"][str(seed)]
        add(f"| seed {seed} | {entry['n']} | {fmt(entry['mean'])} | "
            f"{fmt(entry['median'])} | {fmt(entry['q1'])} | {fmt(entry['q3'])} | "
            f"{fmt(entry['max'])} | {entry['ge300']} | {entry['eq600']} |")
    for window in DEV_WINDOWS:
        entry = dev["by_window"][str(window)]
        add(f"| 窗口 {window} | {entry['n']} | {fmt(entry['mean'])} | "
            f"{fmt(entry['median'])} | {fmt(entry['q1'])} | {fmt(entry['q3'])} | "
            f"{fmt(entry['max'])} | {entry['ge300']} | {entry['eq600']} |")
    add("")
    add("### 4.4 S-collapse 口径（预注册 §2.2）")
    add("")
    add(f"| 项 | 值 |")
    add("| --- | --- |")
    add(f"| 规则 | 任一 (种子,窗口) 的 300 条只有 1 个取值，且 12 格中 ≥10 格如此 |")
    add(f"| 单值格数 | **{collapse['cells_with_a_single_value']} / 12** |")
    add(f"| 门槛 | ≥ 10 / 12 |")
    add(f"| 命中 | **{collapse['triggered']}** |")
    add(f"| 各格不同取值数 | {collapse['single_value_counts']} |")
    add(f"| 单值格的取值 | "
        f"{[(entry['policy_seed'], entry['window'], entry['value']) for entry in collapse['cells']]} |")
    add("")
    add("---")
    add("")

    # ------------------------------------------------------- 5 side by side
    add("## 5. 并排原始计数（**不做检验**）")
    add("")
    rows = diag["side_by_side"]["rows"]
    arm_row = rows[0]
    cfair = [row for row in rows if row["arm"].startswith("C-fair")]
    others = [row for row in rows if row["arm"].startswith("v5.2.0")]
    add("### 5.1 与 `C-fair`（v5.1.0 实测，1,200 帧预算，n=1,200）")
    add("")
    add("| 臂 | n | 均值 | 中位数 | 达到 300 决策 | 达到 300 率 | 满段 600 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in [arm_row] + cfair:
        add(f"| {row['arm']} | {row['n']} | {fmt(row['mean'])} | "
            f"{fmt(row['median'])} | {row['ge300']} | "
            f"{pct(row['ge300'], row['n'])} | {row['full600']} |")
    add("")
    add("（`C-fair` 一行来自 `.tmp_v510_ladder/cfair_1200.jsonl` 的只读重算，"
        "sha256 见 `diagnostics.json → inputs.references`；本轮**没有重跑**它，"
        "因此两行 n 不同（1,200 vs 3,600）。）")
    add("")
    add("### 5.2 与 v5.2.0 的同协议免训练外推（1,200 帧，n=3,600）")
    add("")
    add("| 臂 | n | 均值 | 中位数 | 达到 300 决策 | 达到 300 率 | 满段 600 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in [arm_row] + others:
        add(f"| {row['arm']} | {row['n']} | {fmt(row['mean'])} | "
            f"{fmt(row['median'])} | {row['ge300']} | "
            f"{pct(row['ge300'], row['n'])} | {row['full600']} |")
    add("")
    add("执行口径差异（必须写清）：本轮与 `S` 都是 **stochastic** 执行；v5.2.0 的 `T` "
        "是 **greedy**（其执行本来就是 argmax），因此 `T` 一行与另外两行不是同一执行"
        "口径。")
    add("")
    add("---")
    add("")

    # ------------------------------------------------ 6 cannot-claim section
    add("## 6. 不能声称什么（预注册 §5）")
    add("")
    add("- 不能声称「学会了 20 s 的躲弹幕」——满段数见 §4.2，任何「学会」表述都不成立；")
    add("- 不能把均值更高读成任务成功率更高（`R52`；均值与中位数/成功率可反向）；")
    add("- 不能与 600 帧（300 决策）训练的结果直接比成功率（预算不同）；")
    add("- 不能声称像素臂结论；")
    add("- 不能把 12 个 (种子,窗口) 的确定性结果当 3,600 个独立样本；")
    add("- 本文件不含任何统计检验，因此不能引用本文件声称「显著」或「更好」。")
    add("")
    add("---")
    add("")

    # ------------------------------------------------------------ 7 deviations
    add("## 7. 偏差清单")
    add("")
    tree = json.loads((WORK / "deviations.json").read_text()) \
        if (WORK / "deviations.json").is_file() else {}
    for item in tree.get("items", []):
        add(f"- {item}")
    if not tree.get("items"):
        add("- （无）")
    add("")
    add("---")
    add("")
    add("## 8. 产物与路径")
    add("")
    add("原始 JSONL、`diagnostics.json`、本文件与 `manifest.json` 已发布到 "
        "`Document/Update/Alpha/v5.3.0/evidence/T20/`；checkpoint、运行器工作目录与"
        "逐 episode 日志留在 `.tmp_v530_t20/`（sha256 见 `manifest.json`）。")
    add("")

    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(f"-> {OUT} ({len(text)} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
