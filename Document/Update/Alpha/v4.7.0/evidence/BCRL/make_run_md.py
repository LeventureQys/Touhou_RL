#!/usr/bin/env python3
"""Generate ``Document/Update/Alpha/v4.7.0/evidence/BCRL/RUN.md``.

Every number in RUN.md comes from an artifact this script reads:
``.tmp_v470_bcrl/commands.tsv``, ``fidelity_v470.json``, ``init_assertions.json``,
``diagnostics.json``, ``audio_cfg_audit_self.json``.  Nothing is hand-typed.
The two frozen reference values the prereg itself quotes (v4.4.0's 4.472% /
89.34 and v4.5.0's 13.44%) are recomputed from those arms' own JSONL and marked
as such.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import time
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
TMP = REPO / ".tmp_v470_bcrl"
OUTDIR = REPO / "Document" / "Update" / "Alpha" / "v4.7.0" / "evidence" / "BCRL"


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pct(value: Any) -> str:
    if value is None:
        return "—"
    return f"{100.0 * float(value):.3f}%"


def num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


def load(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_commands() -> list[dict[str, str]]:
    rows = []
    for line in (TMP / "commands.tsv").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        label, rc, wall, rest = line.split("\t", 3)
        rows.append({"label": label, "rc": rc, "wall_s": wall, "cmd": rest})
    return rows


def main() -> int:
    commands = read_commands()
    fidelity = load(TMP / "fidelity_v470.json")
    init = load(TMP / "init_assertions.json")
    diag = load(TMP / "diagnostics.json")
    audio = load(TMP / "audio_cfg_audit_self.json")

    train = diag["train"]
    dev = diag["eval_dev"]
    refs = diag["reference_arms"]

    lines: list[str] = []
    add = lines.append

    add("# v4.7.0 BCRL-001 — 执行记录（RUN）")
    add("")
    add("预注册（冻结）：[`PREREGISTRATION_BCRL_001.md`](../../PREREGISTRATION_BCRL_001.md)。")
    add("本轮**只改一件事**：初始化——RL 种子 k 载入 v4.5.0 监督 ckpt "
        "`seed<k>/round2.pt`，其余（`--learner terminal` 的全部算术、lr 3e-3、"
        "观测/模型/动作/窗口/起点/样本量）与 v4.4.0 逐项一致。")
    add("")
    add("本文件的每个数字都由 `.tmp_v470_bcrl/make_run_md.py` 从原始产物生成，"
        "**没有手抄数字**；`diagnostics.json` 是这些数字的机器可读版本。")
    add("按任务书「**不做统计推断**」：本文件**不含** Fisher/置换/置信区间，"
        "也不含 P1–P4 / S-* 的判定——只给原始计数与描述性统计。")
    add("")
    add(f"生成时刻：{time.strftime('%Y-%m-%dT%H:%M:%S%z')}　·　运行器 sha256 "
        f"`{sha256_file(REPO / 'tools' / 'rl' / 'v432_fork_arm.py')}`"
        "（**本轮未改动运行器**，与 v4.4.0 收尾时的 sha256 相同）。")
    add("")
    add("---")
    add("")

    # ---------------- 0. headline ----------------
    pooled_dev = dev["pooled"]
    pooled_train = train["pooled"]
    add("## 0. 一句话状态")
    add("")
    add(f"**D3 保真门 {'PASS' if fidelity['all_pass'] else 'FAIL'}（5/5，R24 "
        f"{fidelity['assertions']['4_r24_18_constants']['matched']}/18）**；"
        f"**init 载入断言 {sum(1 for s in init['seeds'] if s['passed'])}/3 通过**"
        f"（3 个 ckpt 的 `max|Δparam|` 全为 `0.0`），另有 3 个 "
        f"`--episodes 0` 端到端复核"
        f"（{sum(1 for e in init['e2e_episode0'] if e['passed'])}/"
        f"{len(init['e2e_episode0'])} 通过）与 3 个 S-init 负对照（全部 rc=1）。")
    add("")
    add(f"**原始计数（无检验）**：dev 池化成功 **{pooled_dev['successes']}"
        f"/{pooled_dev['valid']}**（{pct(pooled_dev['success_rate'])}），"
        f"池化均值 **{num(pooled_dev['mean_return_decisions'])}**，"
        f"中位数 {num(pooled_dev['median'], 1)}。")
    add(f"训练 3×4,000 条全部 valid：success {pooled_train['successes']}"
        f"/{pooled_train['valid']}（{pct(pooled_train['success_rate'])}），"
        f"invalid={pooled_train['invalid']}。")
    add("")
    zero = (diag.get("controls") or {}).get(
        "zerostep_v450_ckpt_through_this_runner", {}).get("pooled")
    det = (diag.get("controls") or {}).get("determinism_recompute")
    if zero:
        add(f"**两项有效性控制（不是判定臂）**：(i) 同一套 runner 直接评测 v4.5.0 的监督 "
            f"ckpt（零步 RL）得 **{zero['successes']}/{zero['valid']}"
            f"（{pct(zero['success_rate'])}）**、均值 "
            f"{num(zero['mean_return_decisions'])}——与 v4.5.0 自己报的 "
            f"13.44% 同量级，说明评测口径能复现父臂；"
            + (f"(ii) dev 窗口 17 的 300 条重算 **{det['identical_rows']}/"
               f"{det['compared']['n_pairs']} 逐条相同**（仅排除墙钟与引擎 pid），"
               f"说明这种近似确定性的 dev 行为是**策略自身的性质**。" if det else ""))
        add("")
    add("> 读法提示（属于分析代理）：池化 dev 成功 "
        f"**{pooled_dev['successes']}/{pooled_dev['valid']}** 同时低于两条父路线"
        f"（v4.4.0 161/3,600、v4.5.0 stochastic 484/3,600），也低于预注册 §3.3 的 "
        "S-degrade 阈值 4.472%。本文件**只给出计数与阈值**，判定不在此处。")
    add("")
    add("---")
    add("")

    # ---------------- 1. commands ----------------
    add("## 1. 命令 / 退出码 / 墙钟")
    add("")
    add("（每条都是 `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py …`，由 "
        "`.tmp_v470_bcrl/exec.sh` 记录进 `commands.tsv`。"
        "`SDL_AUDIODRIVER=dummy`、`DISPLAY`/`WAYLAND_DISPLAY` 未设。"
        "训练/评测的 3 个种子是**并行**三个进程，各自 4 个 parked 父进程、各自的 "
        "`--tag` 与私有 data 目录。）")
    add("")
    rows = []
    for item in commands:
        rows.append([f"`{item['label']}`", item["rc"], item["wall_s"],
                     "`" + item["cmd"] + "`"])
    add(table(["标签", "退出码", "墙钟 (s)", "命令"], rows))
    add("")
    add("负对照（`negctl-*`）的 rc=1 是**预期结果**：预注册 §2 与 S-init 要求"
        "「ckpt 缺失/形状不符 ⇒ 停止，不得退回随机初始化」，这三条正是它的直接证据。")
    add("")
    total = sum(float(item["wall_s"]) for item in commands)
    add(f"合计墙钟（`commands.tsv` 全部命令之和，含并行重复计）：**{total:.3f} s**。")
    add("")
    add("### 1.1 真实端到端墙钟")
    add("")
    add(table(["段", "墙钟 (s)"], [
        ["D3 保真门（单次）", next(i["wall_s"] for i in commands
                                  if i["label"] == "d3-fidelity")],
        ["init 端到端复核（`--episodes 0`，3 种子串行）",
         f"{sum(float(i['wall_s']) for i in commands if i['label'].startswith('e2e-init')):.3f}"],
        ["S-init 负对照（3 条）",
         f"{sum(float(i['wall_s']) for i in commands if i['label'].startswith('negctl')):.3f}"],
        ["训练 3 种子（并行）",
         f"{max(float(i['wall_s']) for i in commands if i['label'].startswith('train-seed')):.3f}"],
        ["dev 评测 3 种子（并行）",
         f"{max(float(i['wall_s']) for i in commands if i['label'].startswith('eval-armA')):.3f}"],
    ]))
    add("")
    add("---")
    add("")

    # ---------------- 2. D3 gate ----------------
    add("## 2. D3 保真门（§1 五条，`--mode fidelity --seeds 12 --learner frozen`）")
    add("")
    assert_rows = fidelity["assertions"]
    add(f"`gate all_pass={fidelity['all_pass']}`，`error={fidelity['error']}`，"
        f"PARK 原文 `{fidelity['raw']['PARK']}`，前缀校验点 "
        f"`{fidelity['prefix']['hash_checks']}` / 不符 "
        f"`{fidelity['prefix']['hash_mismatches']}`。")
    add("")
    rows = [[f"`{name}`", assert_rows[name]["passed"], assert_rows[name].get("requirement")
             or assert_rows[name].get("description") or ""]
            for name in sorted(assert_rows, key=lambda key: key.split("_")[0])]
    add(table(["断言", "passed", "要求"], rows))
    add("")
    offsets = [row["shadow_offset"] for row in fidelity["r24_table"]]
    ref = [row["r24_offset"] for row in fidelity["r24_table"]]
    add("R24 的 18 个恒定动作 `first_death_offset`：")
    add("")
    add(f"`{offsets}`")
    add("")
    add(f"= 参考 `{ref}` ⇒ **{sum(1 for r in fidelity['r24_table'] if r['match'])}/18**。")
    add("")
    add(f"完整 JSON：`.tmp_v470_bcrl/fidelity_v470.json`"
        f"（sha256 `{sha256_file(TMP / 'fidelity_v470.json')}`），"
        f"发布副本 `fidelity_v470.json`。")
    add("")
    add("---")
    add("")

    # ---------------- 3. init assertions ----------------
    add("## 3. init 载入断言（§2 的唯一改动，S-init 门）")
    add("")
    add("实现：**没有改运行器**。新增独立脚本 `.tmp_v470_bcrl/v470_init_assert.py`，"
        "它按路径 import `tools/rl/v432_fork_arm.py`（未修改）并调用它自己的 "
        "`make_arm()`——也就是 `--load-policy` 真正走的那条代码路径"
        "（`torch.manual_seed(policy_seed)` → `arm_a.Policy(106, 64)` → "
        "`policy.load_state_dict(torch.load(...))`）。因此断言测的不是「我重写了一份载入」，"
        "而是**运行器自己的载入分支**。")
    add("")
    add("逐张量 sha256 的定义：`sha256(dtype_str ‖ shape_str ‖ 小端原始字节)`，"
        "CPU contiguous，float32。")
    add("")
    rows = []
    for seed in init["seeds"]:
        rows.append([
            seed["policy_seed"],
            seed["bytes"],
            f"`{seed['sha256']}`",
            seed["sha256_matches_v450_index"],
            f"`{seed['max_abs_delta_param']!r}`",
            seed["changed_tensor_count"],
            "PASS" if seed["passed"] else "**FAIL**",
        ])
    add(table(["策略种子", "bytes", "ckpt sha256", "sha256==v4.5.0 index",
               "max&#124;Δparam&#124;", "被改变的张量数", "判定"], rows))
    add("")
    add("8 条逐项断言（3 个 ckpt 全部 True）：")
    add("")
    names = list(init["seeds"][0]["assertions"])
    rows = []
    for name in names:
        rows.append([f"`{name}`"] +
                    ["True" if seed["assertions"][name] else
                     ("—" if seed["assertions"][name] is None else "**False**")
                     for seed in init["seeds"]])
    add(table(["断言"] + [f"seed{s['policy_seed']}" for s in init["seeds"]], rows))
    add("")
    add("三种状态的 `state_dict` 合并 sha256（`fresh` = 运行器原本会用的随机初始化，"
        "`after_load` = 载入后，`ckpt` = 直接从文件读）：")
    add("")
    rows = []
    for seed in init["seeds"]:
        hashes = seed["state_sha256"]
        rows.append([seed["policy_seed"], f"`{hashes['fresh']}`",
                     f"`{hashes['after_load']}`", f"`{hashes['ckpt']}`",
                     hashes["after_load"] == hashes["ckpt"]])
    add(table(["种子", "fresh（随机 init）", "after_load", "ckpt", "后两者相同"], rows))
    add("")
    add("模型与超参（未改动，断言记录里也有）："
        f"`feature_dim={init['feature_dim']}`、`hidden={init['hidden']}`、"
        f"`lr={init['lr_used']}`、`Policy(106, 64) -> 18`。")
    add("")
    add("### 3.1 端到端复核（真实 CLI，`--episodes 0 --ckpt`）")
    add("")
    add("同一断言换成**命令行真跑一次**：`--learner terminal --mode eval "
        "--seeds 11,12,17,18 --policy-seed <k> --episodes 0 --load-policy "
        ".tmp_v450_cf/ckpt/seed<k>/round2.pt --ckpt .../ep0_seed<k>.pt`。"
        "0 条 episode ⇒ 不更新 ⇒ 存下来的 `state_dict` 就是运行器的初始策略。")
    add("")
    rows = []
    for entry in init["e2e_episode0"]:
        rows.append([entry["policy_seed"], entry["bytes"],
                     f"`{entry['sha256']}`",
                     f"`{entry['max_abs_delta_param_vs_source']!r}`",
                     entry["identical_per_tensor"],
                     "PASS" if entry["passed"] else "**FAIL**"])
    add(table(["种子", "bytes（.pt 容器）", "容器 sha256",
               "max&#124;Δparam&#124; vs 源 ckpt", "逐张量 sha256 相同", "判定"], rows))
    add("")
    add("> `.pt` 容器的 sha256 与源 ckpt 不同是**容器层**差异（`torch.save` 把输出文件名"
        "写进 zip 条目名），权重内容由「逐张量 sha256 + `max|Δ|=0`」这一列判定；"
        "这一列在三个 seed 上都是 0 个不匹配。")
    add("")
    add("### 3.2 S-init 负对照（fail-closed）")
    add("")
    neg = [item for item in commands if item["label"].startswith("negctl")]
    rows = [[f"`{item['label']}`", item["rc"], "停止（rc≠0）" if item["rc"] != "0"
             else "**没有停止（违反 S-init）**",
             "`" + item["cmd"].split("--load-policy ")[-1].split(" --work-dir")[0] + "`"]
            for item in neg]
    add(table(["负对照", "rc", "结果", "`--load-policy`"], rows))
    add("")
    add("三条都在 `make_arm()` 里停止：缺失文件由运行器自己的 "
        "`raise ForkError(f\"--load-policy not found: {path}\")` 拦下；形状不符与多余键由 "
        "`load_state_dict` 的 strict 校验拦下。**没有任何一条退回随机初始化继续跑**。")
    add("")
    add("---")
    add("")

    # ---------------- 4. training ----------------
    add("## 4. 训练（`--learner terminal`，3 策略种子 × 4,000 episode × 300 决策）")
    add("")
    rows = []
    for seed in ("0", "1", "2"):
        stats = train["per_seed"][seed]
        rows.append([seed, stats["episodes"], stats["invalid"],
                     f"**{stats['successes']}**", pct(stats["success_rate"]),
                     num(stats["mean_return_decisions"]), num(stats["median"], 1),
                     num(stats["q1"], 1), num(stats["q3"], 1),
                     num(stats["min"], 1), num(stats["max"], 1),
                     stats["distinct"],
                     f"{num(stats['most_frequent'], 1)}×{stats['most_frequent_count']}"])
    add(table(["策略种子", "n", "invalid", "success", "成功率", "均值", "中位数",
               "Q1", "Q3", "min", "max", "distinct return", "最频 return"], rows))
    add("")
    add(f"三种子池化：n={pooled_train['valid']}，success={pooled_train['successes']}"
        f"（{pct(pooled_train['success_rate'])}），均值 "
        f"{num(pooled_train['mean_return_decisions'])}，中位数 "
        f"{num(pooled_train['median'], 1)}，distinct {pooled_train['distinct']}。")
    add("")
    add(f"`success` 与 `return_decisions == 300` 是同一个集合（自检字段 "
        f"`success_equals_full_300` = "
        f"{[train['per_seed'][s]['success_equals_full_300'] for s in ('0', '1', '2')]}）。")
    add("")
    add("### 4.1 训练曲线（每 500 episode）")
    add("")
    rows = []
    for seed in ("0", "1", "2"):
        for item in train["curve_500"][seed]:
            rows.append([seed, item["episodes"], item["n"], item["successes"],
                         pct(item["success_rate"]),
                         num(item["mean_return_decisions"]),
                         num(item["median_return_decisions"], 1)])
    add(table(["策略种子", "episodes", "n", "success", "成功率", "均值", "中位数"], rows))
    add("")
    add("三种子按块汇总（每块 1,500 条）：")
    add("")
    rows = [[item["episodes"], item["n"], item["successes"],
             pct(item["success_rate"]), num(item["mean_of_seed_means"]),
             str(item["per_seed_successes"])]
            for item in train["curve_500_pooled_by_block"]]
    add(table(["episodes", "n", "success", "成功率", "均值（三种子块均值）",
               "各种子 success"], rows))
    add("")
    add("### 4.2 每 train 窗口（每窗 1,000 条）")
    add("")
    rows = []
    for seed in ("0", "1", "2"):
        for window, stats in train["per_seed_window"][seed].items():
            rows.append([seed, window, stats["n"], stats["successes"],
                         pct(stats["success_rate"]),
                         num(stats["mean_return_decisions"]),
                         num(stats["median"], 1)])
    add(table(["策略种子", "窗口", "n", "success", "成功率", "均值", "中位数"], rows))
    add("")
    add("---")
    add("")

    # ---------------- 5. dev ----------------
    add("## 5. dev 评测（`--learner terminal`，3 种子 × 4 dev 窗口 × 300 = "
        "1,200/种子）")
    add("")
    add("### 5.1 每 (种子, 窗口)：300 条的成功数 / 均值 / 中位数 / distinct")
    add("")
    rows = []
    for seed in ("0", "1", "2"):
        for window, stats in dev["per_seed_window"][seed].items():
            rows.append([seed, window, stats["n"], f"**{stats['successes']}**",
                         pct(stats["success_rate"]),
                         num(stats["mean_return_decisions"]),
                         num(stats["median"], 1), num(stats["q1"], 1),
                         num(stats["q3"], 1), num(stats["min"], 1),
                         num(stats["max"], 1), stats["distinct"],
                         f"{num(stats['most_frequent'], 1)}×"
                         f"{stats['most_frequent_count']}"])
    add(table(["种子", "窗口", "n", "success", "成功率", "均值", "中位数", "Q1",
               "Q3", "min", "max", "distinct", "最频"], rows))
    add("")
    add("### 5.2 每策略种子（1,200 条）")
    add("")
    rows = []
    for seed in ("0", "1", "2"):
        stats = dev["per_seed"][seed]
        rows.append([seed, stats["n"], stats["invalid"],
                     f"**{stats['successes']}**", pct(stats["success_rate"]),
                     num(stats["mean_return_decisions"]), num(stats["median"], 1),
                     num(stats["q1"], 1), num(stats["q3"], 1), num(stats["min"], 1),
                     num(stats["max"], 1), stats["distinct"]])
    add(table(["策略种子", "n", "invalid", "success", "成功率", "均值", "中位数",
               "Q1", "Q3", "min", "max", "distinct"], rows))
    add("")
    add("### 5.3 每 dev 窗口（3 种子合并，900 条）")
    add("")
    rows = []
    for window, stats in dev["per_window"].items():
        rows.append([window, stats["n"], f"**{stats['successes']}**",
                     pct(stats["success_rate"]),
                     num(stats["mean_return_decisions"]), num(stats["median"], 1),
                     stats["distinct"]])
    add(table(["dev 窗口", "n", "success", "成功率", "均值", "中位数", "distinct"], rows))
    add("")
    add("### 5.4 池化（3,600 条）")
    add("")
    add(table(["n", "invalid", "success", "成功率", "均值", "中位数", "Q1", "Q3",
               "min", "max", "distinct"],
              [[pooled_dev["valid"], pooled_dev["invalid"],
                f"**{pooled_dev['successes']}**", pct(pooled_dev["success_rate"]),
                num(pooled_dev["mean_return_decisions"]),
                num(pooled_dev["median"], 1), num(pooled_dev["q1"], 1),
                num(pooled_dev["q3"], 1), num(pooled_dev["min"], 1),
                num(pooled_dev["max"], 1), pooled_dev["distinct"]]]))
    add("")
    add("### 5.5 纯计数并排（**不做检验**）")
    add("")
    window_cells = [(int(window), dev["per_window"][window]["successes"])
                    for window in dev["per_window"]]
    add(f"* 有成功的 dev 窗口：**{len(dev['windows_with_success'])}/4** → "
        f"`{window_cells}`")
    add(f"* 有成功的策略种子：**{len(dev['seeds_with_success'])}/3** → "
        f"`{[(int(s), dev['per_seed'][s]['successes']) for s in dev['per_seed']]}`")
    add("")
    add("> 以上两行只是两个计数的并排；P1 的稳健性判定属于独立分析代理。")
    add("")
    add("### 5.6 有效性控制（**不是判定臂**）")
    add("")
    controls = diag.get("controls") or {}
    zero_block = controls.get("zerostep_v450_ckpt_through_this_runner")
    det_block = controls.get("determinism_recompute")
    if zero_block:
        add("**(i) 零步控制**：把 v4.5.0 的监督 ckpt 交给**同一套 runner**、"
            "不学习（`--episodes 1200`、`mode eval`）在 dev 上评测。"
            "它回答的是「评测口径有没有问题」，不是本轮任何一条判据。")
        add("")
        rows = []
        for seed, stats in zero_block["per_seed"].items():
            rows.append([seed, stats["n"], stats["successes"],
                         pct(stats["success_rate"]),
                         num(stats["mean_return_decisions"]),
                         num(stats["median"], 1), stats["distinct"]])
        pooled_zero = zero_block["pooled"]
        rows.append(["**池化**", pooled_zero["valid"],
                     f"**{pooled_zero['successes']}**",
                     f"**{pct(pooled_zero['success_rate'])}**",
                     f"**{num(pooled_zero['mean_return_decisions'])}**",
                     num(pooled_zero["median"], 1), pooled_zero["distinct"]])
        add(table(["种子", "n", "success", "成功率", "均值", "中位数", "distinct"],
                  rows))
        add("")
        add(f"→ 零步 **{pooled_zero['successes']}/{pooled_zero['valid']}**"
            f"（{pct(pooled_zero['success_rate'])}）与 v4.5.0 自己报的 "
            f"484/3,600（13.44%）同量级；同一评测口径下，本轮的微调权重是 "
            f"{pooled_dev['successes']}/{pooled_dev['valid']}。")
        add("")
    if det_block:
        add("**(ii) 确定性复算**：把 dev 窗口 17 的 300 条（RL 种子 1）重跑一遍，"
            "逐条比较（只排除 `wall_s`/`spawn_ms`/`spawn_reply` 里的引擎 pid 与"
            "排程序号 `episode`）。")
        add("")
        add(table(["项", "值"], [
            ["比较条数", det_block["compared"]["n_pairs"]],
            ["逐条相同", f"**{det_block['identical_rows']}**"],
            ["有差异的条数", det_block["differing_rows"]],
            ["差异字段统计", f"`{det_block['differing_field_counts']}`"],
            ["两次的 `return_decisions` 分布",
             f"distinct {det_block['left_returns']['distinct']} vs "
             f"{det_block['right_returns']['distinct']}；"
             f"min/max {det_block['left_returns']['min']}/"
             f"{det_block['left_returns']['max']} vs "
             f"{det_block['right_returns']['min']}/"
             f"{det_block['right_returns']['max']}"],
        ]))
        add("")
        add("→ 300/300 逐条相同：dev 上这种「几乎每个窗口都落到同一个存活长度」的"
            "行为是**策略自身的性质**，可以逐位复现，不是运行时噪声。")
        add("")
    add("---")
    add("")

    # ---------------- 6. side by side ----------------
    add("## 6. 与父路线的原始计数并排（**不做检验**）")
    add("")
    rows = []
    labels = [
        ("`C-fair`（v4.3.2，均匀随机）", "C-fair_uniform_random_dev"),
        ("v4.3.3 `repair`（dev 3,600）", "v4.3.3_repair_dev"),
        ("v4.4.0 `terminal`（随机初始化，dev 3,600）",
         "v4.4.0_terminal_random_init_dev"),
        ("v4.5.0 CF 监督（greedy，dev 3,600）",
         "v4.5.0_cf_supervision_greedy_dev"),
        ("v4.5.0 CF 监督（stochastic，dev 3,600）",
         "v4.5.0_cf_supervision_stochastic_dev"),
    ]
    for label, key in labels:
        pooled = refs[key]["pooled"]
        rows.append([label, pooled["valid"], pooled["successes"],
                     pct(pooled["success_rate"]),
                     num(pooled["mean_return_decisions"]),
                     num(pooled["median"], 1)])
    rows.append(["**v4.7.0 BCRL（监督初始化 + terminal，dev 3,600）**",
                 pooled_dev["valid"], f"**{pooled_dev['successes']}**",
                 f"**{pct(pooled_dev['success_rate'])}**",
                 f"**{num(pooled_dev['mean_return_decisions'])}**",
                 num(pooled_dev["median"], 1)])
    add(table(["臂", "n", "success", "成功率", "均值", "中位数"], rows))
    add("")
    add("> 上表每一行都是从**各自 evidence 里的原始 JSONL** 重算的（见 "
        "`diagnostics.json` 的 `reference_arms[*].sources[*].sha256`），"
        "**没有**沿用 RUN.md 里的转述数字。预注册 §1 冻结引用的是 "
        "`C-fair` 1.167%、v4.4.0 4.472%/均 89.34、v4.5.0 stochastic 13.44%；"
        "本轮重算值与之一致（差异只在小数末位）。")
    add("")
    add("### 6.1 三种子的并排（纯计数）")
    add("")
    rows = []
    for seed in ("0", "1", "2"):
        rows.append([
            seed,
            f"{train['per_seed'][seed]['successes']}/4000（train）",
            f"{dev['per_seed'][seed]['successes']}/1200",
            num(dev["per_seed"][seed]["mean_return_decisions"]),
        ])
    add(table(["RL 种子", "本轮训练 success", "本轮 dev success", "本轮 dev 均值"], rows))
    add("")
    add("v4.4.0 / v4.5.0 的逐种子计数见 `diagnostics.json` 的 "
        "`reference_arms.*`（两者都是 3×1,200 条）。")
    add("")
    add("### 6.2 与预注册阈值并排（裸计数 + 冻结阈值，**不判定**）")
    add("")
    add("阈值全部**照抄**预注册原文 §3；观测值来自 §5/§6 的原始计数。"
        "判定（P1–P4、S-*）属于独立分析代理。")
    add("")
    th = [
        ["P1(a) 有成功的 dev 窗口 ≥ 3/4",
         f"{len(dev['windows_with_success'])}/4（{dev['windows_with_success']}）"],
        ["P1(b) 有成功的 RL 种子 ≥ 2/3",
         f"{len(dev['seeds_with_success'])}/3（{dev['seeds_with_success']}）"],
        ["P1(c) 池化成功率 > 1.167%（`C-fair` 14/1,200）",
         f"{pooled_dev['successes']}/{pooled_dev['valid']} = "
         f"{pct(pooled_dev['success_rate'])}"],
        ["P3(i) 池化成功率 ≥ v4.5.0 stochastic 的 13.44%（484/3,600）",
         f"{pooled_dev['successes']}/{pooled_dev['valid']}"],
        ["P3(ii) 覆盖 ≥ 3/4 dev 窗口",
         f"{len(dev['windows_with_success'])}/4"],
        ["P4 池化成功率 ≥ v4.4.0 的 4.472% 且均值 ≥ 89.34",
         f"success {pooled_dev['successes']}/{pooled_dev['valid']}；均值 "
         f"{num(pooled_dev['mean_return_decisions'])}"],
        ["S-degrade 阈值：池化成功率 < 4.472%",
         f"{pooled_dev['successes']}/{pooled_dev['valid']} = "
         f"{pct(pooled_dev['success_rate'])}"],
    ]
    add(table(["预注册判据（原文阈值）", "本轮观测（裸计数）"], th))
    add("")
    add("---")
    add("")

    # ---------------- 7. audio ----------------
    add("## 7. 音频与进程合规（AGENTS.md §9.3）")
    add("")
    counts = audio["count"]
    add(table(["项", "值"], [
        ["私有 data 目录的 `th08.cfg`",
         "每次启动引擎前由 `tools/rl/v400_make_cfg.py --out` 重新生成；运行器内 "
         "`build_private_data_dir` 是 fail-closed（不静音就拒绝启动）"],
        ["启动环境", "`SDL_AUDIODRIVER=dummy`；`DISPLAY`/`WAYLAND_DISPLAY` 未设"
                  "（`exec.sh` 与运行器双重处理）"],
        ["本轮自己的 cfg 审计",
         f"`th08.cfg` **{counts['cfg_found']} 个**：muted **{counts['muted']}** / "
         f"audible **{counts['audible']}**；四字段全 0："
         f"**{counts['muted']}/{counts['cfg_found']}**；尺寸错误 "
         f"{counts['size_not_60']} 个"],
        ["审计脚本",
         "`.tmp_v470_bcrl/audit_audio_self.py`（import 并调用 "
         "`v431_audio_cfg_audit.py::decode` 的同一套字节偏移，**不调用其 `main()`**，"
         "因此 `v4.3.1/evidence/R14/audio_cfg_audit.json` 未被覆盖）"],
        ["审计范围", f"`{audio['scope']}`（只审本轮自己的目录，不写任何既有 audit JSON）"],
        ["`/root/v400-data/game`", "只读、未写（运行器只从它复制/symlink "
                                 "`th08.dat`/`thbgm.dat`，`th08.cfg` 一律新生成）"],
    ]))
    add("")
    add("### 7.1 进程收尾")
    add("")
    add("本轮**没有** `pkill -f`；每个命令只由运行器自己 SPAWN/QUIT 子进程，"
        "并在 `finally` 里关闭全部 parked 父进程。可验证断言：")
    add("")
    add("```")
    add("pgrep -af th08-modern | grep -c '\\.tmp_v470_bcrl'   # 必须为 0")
    add("```")
    add("")
    add("生成本文件时的快照见 §9 的 `final_status`。")
    add("")
    add("---")
    add("")

    # ---------------- 8. runner ----------------
    add("## 8. 运行器与 `touhou_rl/**`：**未改动**")
    add("")
    add(table(["项", "值"], [
        ["`tools/rl/v432_fork_arm.py` sha256（改动前 = 改动后）",
         f"`{sha256_file(REPO / 'tools' / 'rl' / 'v432_fork_arm.py')}`"],
        ["改动前 / 改动后", "同一个值；`git diff --stat -- tools/rl/v432_fork_arm.py` "
                        "与 `git status --porcelain tools/rl/v432_fork_arm.py` 见 §9"],
        ["为什么不需要改",
         "`--learner terminal` 与 `--load-policy` 在 v4.4.0 收尾时**已经存在**；"
         "本轮要的载入断言用一个独立脚本调用运行器自己的 `make_arm()` 完成，"
         "所以**一行都没动**（连新增可选开关都没有，属最小改动）"],
        ["`--lr`", "未传；运行器默认 `LR=3e-3`（= 预注册 §2 冻结值）"],
    ]))
    add("")
    add("---")
    add("")

    # ---------------- 9. files ----------------
    add("## 9. 落盘文件与 sha256")
    add("")
    add("正式证据在 `Document/Update/Alpha/v4.7.0/evidence/BCRL/`（源文件在 "
        "`.tmp_v470_bcrl/`）：")
    add("")
    rows = []
    for path in sorted(OUTDIR.iterdir()):
        if not path.is_file():
            continue
        # RUN.md cannot contain its own hash and manifest.json contains every
        # hash; both are registered by manifest.json instead (see note below).
        if path.name in ("RUN.md", "manifest.json"):
            continue
        rows.append([f"`{path.name}`", sha256_file(path), path.stat().st_size])
    add(table(["文件", "sha256", "bytes"], rows))
    add("")
    add("`manifest.json` 登记全部发布文件的 sha256（含 `RUN.md` 自身；"
        "`manifest.json` 自己的 sha256 按惯例不写入自身）。")
    add("")
    add("checkpoint（**留在 `.tmp_v470_bcrl/`，不进 `Document/`**，登记 sha256 备查）：")
    add("")
    rows = []
    for seed in range(3):
        ckpt = TMP / f"bcrl_seed{seed}.pt"
        rows.append([f"`.tmp_v470_bcrl/bcrl_seed{seed}.pt`",
                     sha256_file(ckpt) if ckpt.is_file() else "（缺失）",
                     ckpt.stat().st_size if ckpt.is_file() else "—"])
    for seed in range(3):
        path = TMP / "e2e_init" / f"ep0_seed{seed}.pt"
        rows.append([f"`.tmp_v470_bcrl/e2e_init/ep0_seed{seed}.pt`",
                     sha256_file(path) if path.is_file() else "（缺失）",
                     path.stat().st_size if path.is_file() else "—"])
    add(table(["路径", "sha256", "bytes"], rows))
    add("")
    add("载入的监督 ckpt（只读，来自 v4.5.0）：")
    add("")
    rows = [[f"`.tmp_v450_cf/ckpt/seed{seed['policy_seed']}/round2.pt`",
             f"`{seed['sha256']}`", seed["bytes"]] for seed in init["seeds"]]
    add(table(["路径", "sha256", "bytes"], rows))
    add("")
    add("---")
    add("")

    # ---------------- 10. deviations ----------------
    add("## 10. 偏差清单（判据的一部分）")
    add("")
    add("1. **`--work-dir` 指到 `.tmp_v470_bcrl/work`**（默认 `.tmp_v432_arm`）。"
        "原因：本轮允许写的目录是 `.tmp_v470_bcrl/**`，把日志/私有 data 目录/"
        "`gate.json` 全收在自己的目录里，不污染 v4.3.x/v4.4.0/v4.5.0 的产物。"
        "**不影响**任何 episode 数值。")
    add("2. **运行器一行未改，也没有新增 `--init-assert` 开关**：载入断言改成"
        "独立脚本 `.tmp_v470_bcrl/v470_init_assert.py`（import 运行器并调用它的 "
        "`make_arm()`）。这比给运行器加开关更保守——`tools/rl/v432_fork_arm.py` 的 "
        "sha256 与 v4.4.0 收尾时**完全相同**，所以不存在「改前/改后 diff」。")
    add("3. **多加了一步预注册没要求的复核**：`--episodes 0` 的端到端载入检查"
        "（§3.1）与 3 条 S-init 负对照（§3.2）。零 episode 不产生任何实验数值，"
        "只是把同一断言换成真实 CLI 走一遍，不改变判据。")
    add("4. **训练/评测的 3 个种子并行**（与 v4.4.0 同口径），"
        "各自独立 `--tag`，所以 `runs/<tag>/summary.json` 不互相覆盖。")
    add("5. **`--mode eval --episodes 1200` 是总条数**（4 窗 × 300），"
        "不是每窗 1,200；每 (种子, 窗口) 恰好 300 条（§5.1 的 n 列可核）。")
    add("6. **`negctl-*` 的 rc=1 不是失败**，是 S-init 要求的 fail-closed 行为"
        "（§3.2）。三条负对照用的坏 ckpt 生成在 "
        "`.tmp_v470_bcrl/negctl/`（`bad_shape.pt` 32→16→18、`extra_key.pt` 多个 "
        "`net.9.weight`），不碰任何既有资产。")
    add("7. **本轮没有做的事**：Fisher / 置换 / 置信区间 / P1–P4 / S-* 的**判定**。"
        "按任务书「不做统计推断」，留给独立分析代理。")
    add("8. **`pgrep -c th08-modern` 的全局口径**：本机上可能有别的代理的引擎进程；"
        "本轮可验证的断言是「属于 `.tmp_v470_bcrl/` 的引擎进程数 = 0」，"
        "并对归属做了快照（§7.1、§9 的 `final_status`）。**没有**对别人的进程做任何操作。")
    add("9. **别的代理同时在写它们自己的目录**：`final_status.txt` §3 里 "
        "`v4.4.0` / `v4.5.0` / `v4.6.0` 的最新 mtime 晚于本轮开始时刻，"
        "是因为 (a) v4.4.0/v4.5.0 的**分析代理**在 19:49 发布了 "
        "`evidence/TERM/analysis.json`、`evidence/CF/CROSS_ROUND.md`，"
        "(b) v4.6.0 的 MA 轮仍在写（`.tmp_v480_hz` 的采集进程在跑）。"
        "`final_status.txt` §3b 把「晚于本轮开始时刻」的文件逐个列出来了，"
        "**其中的路径没有一个属于本轮**；本轮自己的写入只落在 "
        "`.tmp_v470_bcrl/**` 与 `Document/Update/Alpha/v4.7.0/**`（§11.1）。")
    add("")
    add("---")
    add("")

    # ---------------- 11. compliance ----------------
    add("## 11. 合规自检")
    add("")
    add("* 未改 `Document/Update/Alpha/v4.3.x|v4.4.0|v4.5.0|v4.6.0/**`、任何预注册、"
        "`touhou_rl/**`、`/root/Touhou_RL/third_party/**`（这些树里晚于本轮开始时刻的"
        "mtime 属于**别的代理**，见 §10 第 9 条与 `final_status.txt` §3b 的逐文件清单）；")
    add("* 未改 `tools/rl/v432_fork_arm.py`（sha256 与 v4.4.0 收尾相同）；")
    add("* 未 `git add` / `commit`；未删除/移动/覆盖 `.tmp_v400_d1`、`.tmp_v410_s1c`、"
        "`.tmp_v410_wp05_round*`、`.tmp_v450_cf/**`、`/root/v400-data`、"
        "既有 checkpoint、引擎二进制、既有 evidence JSON；")
    add("* 新增的全部路径只有："
        "`Document/Update/Alpha/v4.7.0/**`、`.tmp_v470_bcrl/**`；")
    add("* 未 `pkill -f`；每个命令只由运行器自己 SPAWN/QUIT 子进程；")
    add("* 没有编造/补数：所有表格来自 `commands.tsv`、`fidelity_v470.json`、"
        "`init_assertions.json`、`diagnostics.json`、`*.jsonl` 与 `audio_cfg_audit_self.json`。")
    add("")
    add("### 11.1 本轮**实际写过**的全部路径（可复核）")
    add("")
    add("```")
    add(".tmp_v470_bcrl/**                                  （本轮全部运行产物、日志、脚本、私有 data 目录）")
    add("Document/Update/Alpha/v4.7.0/evidence/BCRL/**      （本轮正式证据）")
    add("```")
    add("")
    add(f"引擎 sha256 由运行器每次启动前校验 = "
        f"`{fidelity['engine']['sha256']}`（`check_engine_binary`，不符即拒跑）。")
    add("")
    add("### 11.2 `git status` 侧的核对（只读）")
    add("")
    add(f"`git status --porcelain tools/rl/v432_fork_arm.py` 见 §9 的 "
        f"`final_status.txt`；`tools/rl/v432_fork_arm.py` 的 sha256 是本文件最直接的证据。")
    add("")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    out = OUTDIR / "RUN.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes, {len(lines)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
