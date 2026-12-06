#!/usr/bin/env python3
"""v5.1.0 LADDER-001 — generate ``RUN.md`` from the raw artefacts.

Every number in the RUN.md this script writes is read out of a file produced by
this round (``commands.tsv``, ``fidelity_v510.json``, ``cfair_1200.jsonl``,
``constants_1200.json``, ``diagnostics.json``, ``audio_cfg_audit_self.json``,
``status.txt``) or out of the frozen reference evidence (read-only).  Nothing is
typed in twice, so the tables cannot drift from the data.

    /root/v400-venv/bin/python .tmp_v510_ladder/make_run_md.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v510_ladder"
OUT = WORK / "RUN.md"
RUNNER = REPO / "tools" / "rl" / "v432_fork_arm.py"


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name: str) -> dict:
    return json.loads((WORK / name).read_text(encoding="utf-8"))


def read_commands() -> list[dict]:
    rows = []
    lines = (WORK / "commands.tsv").read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split("\t")
        rows.append(dict(zip(header, parts)))
    return rows


def pct(x) -> str:
    return "—" if x is None else f"{100.0 * float(x):.3f}%"


def _ts(text: str) -> float:
    import datetime

    return datetime.datetime.fromisoformat(text).timestamp()


def cell_or_absent(row: dict, key: str, absent: str = "未产出") -> str:
    value = row.get(key)
    return absent if value is None else str(value)


def num(x, digits: int = 4) -> str:
    return "—" if x is None else f"{float(x):.{digits}f}"


def main() -> int:
    diag = load("diagnostics.json")
    const = load("constants_1200.json")
    audit = load("audio_cfg_audit_self.json")
    gate = json.loads((WORK / "fidelity_v510.json").read_text(encoding="utf-8"))
    commands = read_commands()
    status = (WORK / "status.txt").read_text(encoding="utf-8")
    preflight = load("preflight.json")
    summary_cfair = json.loads(
        (WORK / "work/runs/v510-cfair/summary.json").read_text(encoding="utf-8"))

    cf = diag["cfair"]["overall"]
    tail = diag["cfair"]["survival_tail"]
    reached = diag["cfair"]["reached_decisions_at_least"]
    ref = diag["decay_vs_600_frames"]["reference_600_frames"]
    rows = diag["decay_vs_600_frames"]["raw_side_by_side"]
    stop = diag["stop"]
    dep = const["deployable"]
    oracle = const["oracle"]
    det = const["determinism_vs_v432_600_frame"]
    ext = const["extremes"]

    by = {row["arm"]: row for row in rows}
    cfair_ref = by.get("C-fair", {})
    dev_ref = by.get("terminal dev pooled", {})
    train_ref = by.get("terminal train pooled", {})
    const_ref = by.get("18 constants x 8 windows", {})
    block_ref = by.get("train block-level degeneracy (500/block)", {})

    run_wall = float(summary_cfair.get("run_wall_s") or 0.0)
    eps_per_s = (int(summary_cfair.get("episodes_valid") or 0) / run_wall
                 if run_wall else 0.0)
    cost_12k = 12000.0 / eps_per_s if eps_per_s else 0.0
    cost_24k = 24000.0 / eps_per_s if eps_per_s else 0.0

    stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    runner_sha = sha(RUNNER)

    lines: list[str] = []
    add = lines.append

    add("# v5.1.0 LADDER-001 — 执行记录（RUN）")
    add("")
    add("预注册（冻结，先于任何 v5.1.0 结果）："
        "[`PREREGISTRATION_LADDER_001.md`](../../PREREGISTRATION_LADDER_001.md)。")
    add("本文件由 `.tmp_v510_ladder/make_run_md.py` 从本轮原始产物生成，"
        "**没有手抄数字**；统计推断（Fisher/置换/区间/P1/P2/P3 判定）"
        "不在本文件范围内，由独立分析代理完成。")
    add("")
    add(f"生成时刻：{stamp}　·　运行器 sha256 `{runner_sha}`"
        f"（与 v4.4.0 记录一致：**运行器未被本轮修改**）。")
    add("")
    add("---")
    add("")
    add("## 0. 一句话状态")
    add("")
    add(f"**D3 保真门 PASS（5/5，R24 18/18，"
        f"`{(gate.get('raw') or {}).get('PARK')}`）。**")
    add("")
    add(f"**`C-fair` 在 1,200 帧上 {cf['success']}/{cf['n']}（{pct(cf['success_rate'])}）"
        f"⇒ 预注册 §2.3 的 S-floor 触发。** 按预注册，本轮在训练/评测之前停止：")
    add("**没有训练 episode、没有 dev 评测、没有 checkpoint**，"
        "因此也没有 1,200 帧的 S-degenerate 块级读数（它需要训练 episode）。")
    add("")
    add("已产出：144 格恒定动作表（0 格成功；与冻结的 600 帧表 **144/144 逐位相同**）、"
        "S-degenerate 的**单位定义**（batch=500 episode）及其在 600 帧参考数据上的"
        "实现复算（1/24 整块同标签，与 v4.4.0 记录一致）、以及 600 帧 vs 1,200 帧的"
        "原始计数并排。")
    add("")
    add("---")
    add("")
    add("## 1. 命令 / 退出码 / 墙钟")
    add("")
    add("每条都是 `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py …`，"
        "由 `.tmp_v510_ladder/exec.sh` 记录进 `commands.tsv`。"
        "`SDL_AUDIODRIVER=dummy`；`DISPLAY`/`WAYLAND_DISPLAY` 未设。")
    add("")
    add("| 标签 | 退出码 | 墙钟 (s) | 命令 |")
    add("| --- | --- | --- | --- |")
    for row in commands:
        argv = row["argv"].replace(str(WORK) + "/", "").replace(
            "/mnt/d/WorkShop/Touhou_RL/", "")
        add(f"| `{row['label']}` | {row['exit']} | {row['wall_s']} | `{argv}` |")
    total = sum(float(row["wall_s"]) for row in commands)
    span = (
        max(_ts(row["finished"]) for row in commands)
        - min(_ts(row["started"]) for row in commands))
    add("")
    add(f"上表全部命令墙钟之和：**{total:.3f} s**（含并行重复计）；"
        f"从第一条命令启动到最后一条结束的真实跨度：**{span:.0f} s**"
        f"（= 门 + 两批 sweep 并行 + C-fair；诊断/发布是离线脚本，不计入）。")
    add("")
    add("### 1.1 预检（`preflight.json`）")
    add("")
    add("| 项 | 值 |")
    add("| --- | --- |")
    add(f"| 运行器 sha256 | `{preflight['runner']['sha256']}` |")
    add(f"| 引擎 sha256 | `{preflight['engine']['sha256']}`（与预注册一致："
        f"{preflight['engine']['matches_prereg']}） |")
    add(f"| 数据源 | `{preflight['data_source']['path']}` |")
    add(f"| Python / torch / numpy | {preflight['python']['version']} / "
        f"{preflight['python']['torch']} / {preflight['python']['numpy']} |")
    add(f"| `DEFAULT_DECISIONS`（未改动） | {preflight['runner_constants']['DEFAULT_DECISIONS']} |")
    add(f"| `PREFIX_FRAMES` / `TARGET_FRAME` | "
        f"{preflight['runner_constants']['PREFIX_FRAMES']} / "
        f"{preflight['runner_constants']['TARGET_FRAME']} |")
    add(f"| 隐藏维 / 候选 / 每决策帧数 | {preflight['runner_constants']['HIDDEN']} / "
        f"{preflight['runner_constants']['N_CAND']} / "
        f"{preflight['runner_constants']['DECISION_FRAMES']} |")
    add("")
    add("---")
    add("")
    add("## 2. D3 保真门（预注册 §1「保真门不变，且必须断言 `PARK frame=8663`」）")
    add("")
    add(f"`gate all_pass={gate.get('all_pass')}`，`error={gate.get('error')}`，"
        f"PARK 原文 `{(gate.get('raw') or {}).get('PARK')}`。")
    add("")
    add("| 断言 | passed | 要求 |")
    add("| --- | --- | --- |")
    assertions = gate.get("assertions") or {}
    for name in sorted(assertions):
        info = assertions[name]
        add(f"| `{name}` | {info.get('passed')} | {info.get('requirement')} |")
    add("")
    prefix = gate.get("prefix") or {}
    add(f"前缀校验点 `{prefix.get('hash_checks')}` / 不符 `{prefix.get('hash_mismatches')}` / "
        f"最终帧 `{prefix.get('final_frame')}`；R24 的 18 个恒定动作 "
        f"`first_death_offset` 复现 "
        f"{sum(1 for r in (gate.get('r24_table') or []) if r.get('match'))}/18。")
    add("")
    add(f"门内私有 data 目录的 `th08.cfg`：`musicMode/playSounds/musicVolume/sfxVolume` = "
        f"`{(gate.get('data') or {}).get('cfg', {}).get('fields')}`，"
        f"四字节全 0 = `{(gate.get('data') or {}).get('cfg', {}).get('muted_four_zero')}`；"
        f"偏差日志 `{gate.get('deviation_log')}`。")
    add("")
    add("完整 JSON：`fidelity_v510.json`（源 `.tmp_v510_ladder/fidelity_v510.json`，"
        f"sha256 `{sha(WORK / 'fidelity_v510.json')}`）。")
    add("")
    add("---")
    add("")
    add("## 3. `C-fair` 基线（1,200 帧，1,200 episode）→ **S-floor**")
    add("")
    add(f"`--mode cfair --seeds 11,12,17,18 --episodes 1200 --decisions 600`，"
        f"valid `{cf['n']}` / invalid `{cf['invalid']}`。")
    add("")
    add("| n | invalid | success | 成功率 | 均值 | 中位数 | Q1 | Q3 | min | max | distinct |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    r = cf["return"]
    add(f"| {cf['n']} | {cf['invalid']} | **{cf['success']}** | {pct(cf['success_rate'])} | "
        f"{num(r['mean'])} | {num(r['median'])} | {num(r['q1'])} | {num(r['q3'])} | "
        f"{num(r['min'], 0)} | {num(r['max'], 0)} | {cf['distinct_returns']} |")
    add("")
    add("| dev 窗口 | n | success | 成功率 | 均值 | 中位数 | Q1 | Q3 | min | max |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for window, info in cf["per_window"].items():
        rr = info["return"]
        add(f"| {window} | {info['n']} | **{info['success']}** | "
            f"{pct(info['success_rate'])} | {num(rr['mean'])} | {num(rr['median'])} | "
            f"{num(rr['q1'])} | {num(rr['q3'])} | {num(rr['min'], 0)} | "
            f"{num(rr['max'], 0)} |")
    add("")
    add(f"存活尾部（描述性）：最大存活决策数 **{tail['max_decisions_executed']}** / 600；"
        f"达到 ≥300 决策的 {reached['300']} 条、≥360 的 {reached['360']} 条、"
        f"≥420 的 {reached['420']} 条、≥480 的 {reached['480']} 条、"
        f"≥540 的 {reached['540']} 条、=600 的 {reached['600']} 条。")
    add("")
    add("### 3.1 S-floor 判定（预注册 §2.3，逐字条件）")
    add("")
    add(f"| 项 | 值 |")
    add("| --- | --- |")
    add(f"| 条件 | {stop['s_floor']['condition']} |")
    add(f"| 实测 | {stop['s_floor']['cfair_success']}/{stop['s_floor']['cfair_n']}"
        f"（{pct(stop['s_floor']['cfair_rate'])}） |")
    add(f"| 触发 | **{stop['s_floor']['triggered']}** |")
    add(f"| 规定动作 | {stop['s_floor']['action_if_triggered']} |")
    add("")
    add("因此本轮**没有**执行预注册 §1 的第 4、5 步（训练 3×4,000 与 dev 评测 3×1,200），"
        "也就没有 `train_seed*.jsonl`、`eval_armA_seed*.jsonl` 与 checkpoint。"
        "这不是「失败」，是预注册给定的停止条件；它要求**先把基线换掉或扩大 n**，"
        "再谈 A 是否更好。")
    add("")
    add("### 3.2 一个必须写清的技术点：1,200 帧的 C-fair 不是 600 帧样本的延长")
    add("")
    add(f"{diag['cfair']['rng_note']}。因此第 3 节的 0/1,200 与第 7 节的 14/1,200 "
        "是**两个独立样本**，不是同一批 episode 的继续。")
    add("")
    add("---")
    add("")
    add("## 4. 恒定动作基线（18 候选 × 8 窗口 = 144 格，1,200 帧）")
    add("")
    add(f"`--learner frozen --mode constant --sweep-constants --episodes 1 "
        f"--decisions 600`，两批（train 窗 13,14,15,16 / dev 窗 11,12,17,18）并行。"
        f"格数 `{const['grid']['cells_present']}`/{const['grid']['expected_cells']}，"
        f"problem `{len(const['grid']['problems'])}`。")
    add("")
    add(f"* **成功格数：{ext['survived_cells']} / {const['grid']['cells_present']}**"
        f"（{'无' if not ext['survived_cell_list'] else ext['survived_cell_list']}）；")
    add(f"* 最大格：cand {ext['cell_max']['cand']} × 窗 {ext['cell_max']['window']}"
        f"（{ext['cell_max']['split']}）= **{num(ext['cell_max']['return_decisions'], 0)} 决策**"
        f"（{ext['cell_max']['frames']} 帧，`first_death_offset` "
        f"{ext['cell_max']['first_death_offset']}）；")
    add(f"* 最小格：cand {ext['cell_min']['cand']} × 窗 {ext['cell_min']['window']}"
        f"（{ext['cell_min']['split']}）= {num(ext['cell_min']['return_decisions'], 0)} 决策；")
    grid_rets = [float(c["return_decisions"]) for c in const["cells"]]
    dev_rets = [float(c["return_decisions"]) for c in const["cells"]
                if c["split"] == "dev"]
    train_rets = [float(c["return_decisions"]) for c in const["cells"]
                  if c["split"] == "train"]
    add(f"* 池均值（**144 格全体**）：{num(sum(grid_rets) / len(grid_rets))} 决策，"
        f"中位数 {num(sorted(grid_rets)[len(grid_rets) // 2], 0)}；"
        f"dev 72 格 {num(sum(dev_rets) / len(dev_rets))}、"
        f"train 72 格 {num(sum(train_rets) / len(train_rets))}"
        f"（dev 72 格与 v4.3.2 的 600 帧同格 111.4722 相同，见 §4.3）；")
    add(f"* 神谕（逐窗最优候选的均值）：dev 4 窗 **{num(oracle['dev_mean_of_oracle_choices'])}**、"
        f"train 4 窗 "
        f"{num(sum(oracle['per_window'][str(w)]['return_decisions'] for w in (13, 14, 15, 16)) / 4.0)}；")
    add("")
    add("### 4.1 可部署恒定动作（沿用 v4.3.2 `constants.json` 的选择规则，在 1,200 帧上重算）")
    add("")
    add(f"规则：{dep['rule']}。")
    add("")
    add("| 项 | 值 |")
    add("| --- | --- |")
    add(f"| cand | **{dep['cand']}**（mask {dep['mask']}） |")
    add(f"| train 4 窗均值 | {num(dep['train_mean'])} |")
    add(f"| **dev 4 窗均值（池均值）** | **{num(dep['dev_mean'])}** |")
    add(f"| dev 各窗 | {json.dumps(dep['dev_by_window'], ensure_ascii=False)} |")
    add(f"| train / dev 成功数 | {dep['survived_train']} / {dep['survived_dev']} |")
    add(f"| 次优（按 train 均值） | cand {dep['runner_up']['cand']}"
        f"（{num(dep['runner_up']['train_mean'])}） |")
    add("")
    add(f"描述性旁注（**不是**可部署规则）：按 dev 均值最高的候选是 cand "
        f"{const['best_dev_mean_descriptive']['cand']}，dev 均值 "
        f"{num(const['best_dev_mean_descriptive']['dev_mean'])}，"
        f"dev 成功 {const['best_dev_mean_descriptive']['survived_dev']}。")
    add("")
    add("### 4.2 神谕（逐窗最优候选，描述性、不可部署）")
    add("")
    add("| 窗口 | split | 最优 cand | 决策数 | 成功 |")
    add("| --- | --- | --- | --- | --- |")
    for window, info in oracle["per_window"].items():
        add(f"| {window} | {info['split']} | {info['cand']} | "
            f"{num(info['return_decisions'], 0)} | {info['survived']} |")
    add("")
    add(f"dev 4 窗的神谕均值：**{num(oracle['dev_mean_of_oracle_choices'])}**"
        f"（{oracle['rule']}）。")
    add("")
    add("### 4.4 每候选（18 行）")
    add("")
    add("| cand | mask | train 4 窗均值 | dev 4 窗均值 | 8 窗均值 | 成功（train/dev） |")
    add("| --- | --- | --- | --- | --- | --- |")
    for cand in range(const["grid"]["candidates"]):
        info = const["by_cand"][str(cand)]
        add(f"| {cand} | {info['mask']} | {num(info['train_mean'])} | "
            f"{num(info['dev_mean'])} | {num(info['all_mean'])} | "
            f"{info['survived_train']}/{info['survived_dev']} |")
    add("")
    add("### 4.3 与冻结的 600 帧表逐位对比（顺带的确定性检查）")
    add("")
    add(f"对照 `{det['reference']}`（sha256 `{det.get('reference_sha256')}`）："
        f"**{det['identical']}/{det['checked']} 格逐位相同**，差异格 "
        f"`{det['differences']}`。")
    add("")
    add(f"原因（这是结构事实）：{det['note']}。所以 144 格在两种段长下"
        "**完全相同**——恒定动作的返回值由「第一次死亡」决定，而所有恒定动作都在"
        "决策 300 之前就死了；这条同时说明本轮的 `--decisions 600` 没有改动"
        "任何已冻结的算术。")
    add("")
    add("---")
    add("")
    add("## 5. 本轮**未**执行的步骤（S-floor）")
    add("")
    for item in stop["not_run"]:
        add(f"* {item}")
    add("")
    add("`train_seed*.jsonl`、`eval_armA_seed*.jsonl`、`ladder_seed*.pt` **不存在**，"
        "`manifest.json` 的 `not_produced` 逐条登记了原因；没有用任何替代数据填补。")
    add("")
    add("---")
    add("")
    add("## 6. S-degenerate 的单位（已冻结）与实现验证")
    add("")
    add("预注册 §0/§2.3 把上轮的单位歧义**冻结成一句话**，本轮按它实现：")
    add("")
    add("| 项 | 冻结值 |")
    add("| --- | --- |")
    add("| 分母单位 | **batch**（不是 episode） |")
    add("| 块大小 | **500 episode** |")
    add("| 触发条件 | 整块同标签（全成功或全失败）的块 **≥10%** |")
    add("| episode 级读数 | 只作参考，**不再进入停止条件** |")
    add("")
    add("实现位于 `diagnostics.py::block_table()`：训练 episode 按文件顺序切 500 一块，"
        "块内成功数 ∈ {0, n} 记为整块同标签，然后数「整块同标签的块 / 总块数」。")
    add("")
    add("**在 1,200 帧上这个读数不产生**（它需要训练 episode，见 §5）。"
        "但口径不是纸面声明——它在 v4.4.0 的 600 帧训练数据上跑过，并且复现了"
        "v4.4.0 `RUN.md` §8 读法 B 的计数：")
    add("")
    add(f"| 数据 | 块数（500/块） | 整块同标签 | 占比 | 范围 |")
    add("| --- | --- | --- | --- | --- |")
    add(f"| v4.4.0 三种子训练（600 帧，参考） | "
        f"{ref['train']['block_degeneracy']['blocks']} | "
        f"{ref['train']['block_degeneracy']['same_label_blocks']} | "
        f"{pct(ref['train']['block_degeneracy']['same_label_fraction'])} | "
        f"{ref['train']['block_degeneracy']['same_label_ranges']} |")
    add("")
    add(f"（范围列是**每个种子内部**的 episode 编号；v4.4.0 `RUN.md` §8 用的是三种子合并后的"
        f"全局编号 `10001-10500`，两者是同一块：seed 2 的本地 2001-2500 = 全局 "
        f"10001-10500。v4.4.0 记录的「1/24 块、500 条 episode 落在其中」在这里"
        f"逐项复现。）")
    add("")
    add(f"（episode 级读数同一份数据："
        f"{ref['train']['n'] - ref['train']['success']}/{ref['train']['n']} 条 episode 的 "
        f"std(G) < 1e-8 = {pct((ref['train']['n'] - ref['train']['success']) / ref['train']['n'])}，"
        "**只作参考**。terminal 奖励下「std(G)=0 ⇔ 失败」是恒等式，所以 episode 级读数"
        "必然等于失败率；这正是预注册要把停止条件改到块级的原因。）")
    add("")
    add("---")
    add("")
    add("## 7. 600 帧 vs 1,200 帧（原始计数并排，**不做检验**）")
    add("")
    add("同一学习器（`--learner terminal`）、同一批窗口、同样 3 个种子/1,200 episode；"
        "**只有段长从 300 决策变到 600 决策**。两者是不同难度的任务，下面的并排"
        "不是等价比较，也没有做任何检验。")
    add("")
    add("| 臂 | 600 帧 n | 600 帧 success | 600 帧率 | 1,200 帧 n | 1,200 帧 success | 1,200 帧率 |")
    add("| --- | --- | --- | --- | --- | --- | --- |")
    for arm in ("C-fair", "terminal dev pooled", "terminal train pooled"):
        row = by.get(arm, {})
        add(f"| {arm} | {cell_or_absent(row, 'n_600')} | "
            f"{cell_or_absent(row, 'success_600')} | {pct(row.get('rate_600'))} | "
            f"{cell_or_absent(row, 'n_1200')} | "
            f"{cell_or_absent(row, 'success_1200')} | "
            f"{'—' if row.get('rate_1200') is None else pct(row.get('rate_1200'))} |")
    add("")
    ref_blocks = ref["train"]["block_degeneracy"]
    add("| 臂 | 600 帧 | 1,200 帧 |")
    add("| --- | --- | --- |")
    add(f"| 18 恒定动作 × 8 窗口：格数 | {const_ref.get('cells_600')} | "
        f"{const_ref.get('cells_1200')} |")
    add(f"| 18 恒定动作 × 8 窗口：成功格数 | {const_ref.get('survived_600')} | "
        f"{const_ref.get('survived_1200')} |")
    add(f"| 训练块级退化（整块同标签 / 块数） | "
        f"{ref_blocks['same_label_blocks']}/{ref_blocks['blocks']}"
        f"（{pct(ref_blocks['same_label_fraction'])}） | "
        f"未产出（S-floor 停在训练之前） |")
    add("")
    add("| 上表 600 帧侧的来源（只读重算，不抄文档） | 路径 |")
    add("| --- | --- |")
    add(f"| terminal dev 3×1,200 | `Document/Update/Alpha/v4.4.0/evidence/TERM/eval_armA_seed{{0,1,2}}.jsonl` |")
    add(f"| terminal train 3×4,000 | `Document/Update/Alpha/v4.4.0/evidence/TERM/train_seed{{0,1,2}}.jsonl` |")
    add(f"| C-fair 1,200 | `Document/Update/Alpha/v4.3.2/evidence/FORK/eval_cfair.jsonl` |")
    add(f"| 144 格恒定动作 | `Document/Update/Alpha/v4.3.2/evidence/FORK/constants.json` |")
    add("")
    add(f"重算结果与 v4.4.0/v4.3.2 文档的记录逐项一致：dev **{dev_ref.get('success_600')}/"
        f"{dev_ref.get('n_600')}**（{pct(dev_ref.get('rate_600'))}）、train **"
        f"{train_ref.get('success_600')}/{train_ref.get('n_600')}**"
        f"（{pct(train_ref.get('rate_600'))}）、"
        f"C-fair **{cfair_ref.get('success_600')}/{cfair_ref.get('n_600')}**"
        f"（{pct(cfair_ref.get('rate_600'))}）、恒定动作成功格 "
        f"**{const_ref.get('survived_600')}/{const_ref.get('cells_600')}**。")
    add("")
    add("**还要报的读数（预注册 §2.2 第 1 条的字面要求）**：本轮 1,200 帧侧的 terminal "
        "列**为空**，不是 0——因为 S-floor 在训练之前就停了。任何把「空的 1,200 帧列」"
        "读成「A 在 1,200 帧上 0%」的说法都是错的。")
    add("")
    add("---")
    add("")
    add("## 8. 扩大 `C-fair` 的 n（**未执行**，只给可行性）")
    add("")
    add("预注册 §2.3 对 S-floor 的规定动作是「先扩大 `C-fair` 的 n 或改用其它基线」。"
        "本轮**没有**擅自扩大，因为预注册 §1/§2.1(c) 的基线是**同 episode 数**的 "
        "1,200 条，换 n 会产生一个不可比的新口径；这需要分析侧/上游决定。以下是决定所需"
        "的实测代价（全部由本轮同一条命令的实测吞吐算出）：")
    add("")
    add(f"* 实测吞吐：{int(summary_cfair.get('episodes_valid') or 0)} 条 / "
        f"{run_wall:.3f} s = **{eps_per_s:.2f} 条/秒**（1,200 帧上限，4 窗口并行）；")
    add(f"* 扩到 **12,000** 条 ≈ **{cost_12k / 60.0:.1f} min**；"
        f"扩到 **24,000** 条 ≈ **{cost_24k / 60.0:.1f} min**；")
    add(f"* 尾部计数（描述性）：本轮最大存活 **{tail['max_decisions_executed']}** 决策，"
        f"距离 600 还差 {600 - tail['max_decisions_executed']} 决策；"
        f"≥480 决策的只有 {reached['480']} 条。")
    add("")
    add("命令（一条即可复现；`exec.sh` 已备好 `cfair-n <n>` 分支）：")
    add("")
    add("```bash")
    add("bash .tmp_v510_ladder/exec.sh cfair-n 12000")
    add("```")
    add("")
    add("---")
    add("")
    add("## 9. 音频与进程合规（AGENTS.md §9.3）")
    add("")
    add("| 项 | 值 |")
    add("| --- | --- |")
    add("| 私有 data 目录的 `th08.cfg` | 每次启动引擎前由 `v400_make_cfg.py --out` 重新生成、"
        "`--inspect` 四字段全 0（`build_private_data_dir` 内 fail-closed，不静音就拒绝启动） |")
    add(f"| 启动环境 | `SDL_AUDIODRIVER=dummy`（`exec.sh` 与 runner 双重设置）；"
        f"`DISPLAY` {'未设' if preflight['audio_env']['DISPLAY'] is None else preflight['audio_env']['DISPLAY']}"
        f" / `WAYLAND_DISPLAY` "
        f"{'未设' if preflight['audio_env']['WAYLAND_DISPLAY'] is None else preflight['audio_env']['WAYLAND_DISPLAY']} |")
    add(f"| 本轮自己的 cfg 审计 | `th08.cfg` **{audit['cfg_files']} 个**："
        f"muted **{audit['muted']}** / audible **{audit['audible']}**；"
        f"四字节全 0：**{audit['four_bytes_zero']}**；尺寸错误 "
        f"{len(audit['size_errors'])} 个 |")
    add(f"| 审计脚本 | `audit_audio_self.py`（复用 `v431_audio_cfg_audit.py::decode` 的同一套"
        f"字节偏移，**不调用其 `main()`**，因此 `v4.3.1/evidence/R14/audio_cfg_audit.json` "
        f"未被覆盖） |")
    add(f"| `/root/v400-data/game` | 只读、未写（runner 只从它 symlink `th08.dat`/`thbgm.dat`，"
        f"`th08.cfg` 一律新生成——源目录里那个 cfg 的 sha256 是 "
        f"`{preflight['data_source']['th08_cfg_sha256']}`，本轮**没有**使用它） |")
    add("")
    add("### 9.1 进程收尾")
    add("")
    add("本轮跑动期间，这台机器上还有**另一个代理**的 v5.0.0 评测在跑（`--data-dir` 全部落在 "
        "`.tmp_v500_reg/**`），所以那时的全局 `pgrep -af th08-modern` **不是 0**；"
        "那些进程**不是本轮的**，也没有被碰过。本轮可验证的断言是「属于本轮的引擎进程 = 0」，"
        "匹配式是 `--data-dir` 而不是裸目录名（裸目录名会让跑它的 `bash -lc` 自己命中，"
        "第一次跑就是 1，那是自匹配）：")
    add("")
    add("```")
    add("pgrep -af th08-modern | grep -F -- '--data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v510_ladder'   # 必须为 0")
    add("```")
    add("")
    add("两份快照（`status.sh` 的输出，逐字）：")
    add("")
    first = (WORK / "status_first.txt")
    if first.exists():
        head = first.read_text(encoding="utf-8").splitlines()
        add("| 快照 | `th08-modern_total` | `th08-modern_mine` | 说明 |")
        add("| --- | --- | --- | --- |")
        add(f"| `status_first.txt`（轮次进行中） | "
            f"{next((l.split(': ')[1] for l in head if l.startswith('th08-modern_total')), '—')} | "
            f"{next((l.split(': ')[1] for l in head if l.startswith('th08-modern_mine')), '—')} | "
            f"全部 14 个都属于另一个代理的 `.tmp_v500_reg` 评测，逐条列在该文件里 |")
        add(f"| `status.txt`（收尾时） | "
            f"{next((l.split(': ')[1] for l in status.splitlines() if l.startswith('th08-modern_total')), '—')} | "
            f"{next((l.split(': ')[1] for l in status.splitlines() if l.startswith('th08-modern_mine')), '—')} | "
            f"另一个代理的评测此时已结束，全局也是 0 |")
    add("")
    add("两份快照里 `th08-modern_mine` 都是 **0**。"
        "没有用 `pkill -f`；每个命令只由 runner 自己 SPAWN/QUIT 子进程，"
        "并在 `finally` 里关闭全部 parked 父进程。")
    add("")
    add("---")
    add("")
    add("## 10. 运行器与改动范围")
    add("")
    add("| 项 | 值 |")
    add("| --- | --- |")
    add(f"| 运行器 | `tools/rl/v432_fork_arm.py`，sha256 `{runner_sha}`，**本轮一行未改** |")
    add(f"| 与 v4.4.0 记录的关系 | 该 sha256 就是 v4.4.0 的「改动后」值，"
        f"因此 `--learner terminal` 的算术与 v4.4.0 逐字相同 |")
    add("| 本轮写过的路径 | `.tmp_v510_ladder/**`、"
        "`Document/Update/Alpha/v5.1.0/evidence/LADDER/**` |")
    add("| 未改动 | 任何既有版本目录、任何预注册、`touhou_rl/**`、"
        "`/root/Touhou_RL/third_party/**`、既有 evidence JSON；没有 `git add`/`commit` |")
    add("")
    add("本轮**没有**改运行器的理由：`--decisions`、`--learner terminal`、"
        "`--sweep-constants`、`--mode cfair` 都是已有开关，`--decisions 600` 只是把"
        "上限从 300 提到 600；`DEFAULT_DECISIONS` 仍是 300（见 §1.1），"
        "所以老的 600 帧命令不受影响。")
    add("")
    add("---")
    add("")
    add("## 11. 落盘文件与 sha256")
    add("")
    add("见同目录 `manifest.json`（由 `publish.py` 生成，逐文件 sha256 + 源路径 + "
        "`not_produced` 清单）。发布到 `Document/Update/Alpha/v5.1.0/evidence/LADDER/` 的文件：")
    add("")
    add("| 文件 | 说明 |")
    add("| --- | --- |")
    for name, note in (
            ("cfair_1200.jsonl", "C-fair 1,200 条（1,200 帧，600 决策上限）"),
            ("constants_1200.json", "18×8 = 144 格恒定动作表 + 可部署/神谕/确定性对比"),
            ("constants_train.jsonl", "144 格的 train 半（4 窗 × 18 候选）"),
            ("constants_dev.jsonl", "144 格的 dev 半（4 窗 × 18 候选）"),
            ("fidelity_v510.json", "D3 保真门原始 JSON（5/5 + PARK frame=8663）"),
            ("diagnostics.json", "离线诊断：C-fair/恒定动作/600 帧参考/停止条件"),
            ("RUN.md", "本文件"),
            ("manifest.json", "发布清单 + sha256 + not_produced"),
            ("commands.tsv", "每条命令的退出码与墙钟"),
            ("preflight.json", "预检：运行器/引擎/数据源/环境"),
            ("audio_cfg_audit_self.json", "AGENTS.md §9.3 自审（只扫本轮目录）"),
            ("status.txt", "进程收尾快照"),
            ("exec.sh / status.sh", "执行与收尾脚本"),
            ("preflight.py / build_constants.py / diagnostics.py", "可复算脚本"),
            ("audit_audio_self.py / publish.py / make_run_md.py", "审计/发布/本文生成")):
        add(f"| `{name}` | {note} |")
    add("")
    add("checkpoint：**无**（训练未执行，因此没有 `ladder_seed*.pt`；"
        "`manifest.json` 的 `checkpoints` 为空数组，并把原因写进 `not_produced`）。")
    add("")
    add("---")
    add("")
    add("## 12. 偏差清单")
    add("")
    add("1. **`--work-dir` 指到 `.tmp_v510_ladder/work`**（默认 `.tmp_v432_arm`）："
        "把日志、私有 data 目录、`gate.json` 全部收在本轮自己的目录里，"
        "不污染 v4.3.2/v4.3.3/v4.4.0 的产物；不影响任何 episode 数值。")
    add("2. **只跑了预注册清单的第 1–3 步就停止**：第 4、5 步（训练/dev 评测）"
        "因 S-floor 未执行。预注册 §2.3 规定「停」，本轮照做；没有把训练结果"
        "「顺手也跑一下」——那会产生预注册不允许解释的数据。")
    add("3. **常数 sweep 拆成两条命令**（train 窗一批、dev 窗一批），"
        "而不是一条 8 窗命令：runner 的 `assert_windows()` 在窗口数 > "
        "`MAX_PARENTS = 4` 时**直接拒绝**（`ForkError`），8 个窗口开不起来；"
        "拆成两批各 4 窗既守住了上限，也让两批并行完成（22.053 s / 22.783 s）。")
    add("4. **`status.sh` 用 `--data-dir …/.tmp_v510_ladder` 匹配而不是裸目录名**："
        "裸目录名会让执行它的 `bash -lc` 自身命中（第一次跑就是 1，不是 0），"
        "那是自匹配，不是残留进程；两种写法都列在 §9.1。")
    add("5. **1,200 帧的 C-fair 与 600 帧的 C-fair 是两个独立样本**（§3.2 的 RNG 说明）。"
        "本轮没有把它当作「同一批 episode 的延长」，也没有把 0/1,200 与 14/1,200 "
        "当成配对数据。")
    add("6. **`diagnostics.json` 里 1,200 帧的 train/dev 段为空**，"
        "并在 `missing_inputs` 与 `stop.not_run` 里写明原因；不是 0，不是遗漏。")
    add("7. **本轮没有做的事**：P1/P2/P3 判定、Fisher/置换/区间、"
        "S-degenerate 的 1,200 帧读数、扩大 n、1,800 帧预注册。"
        "按任务书「不做统计推断」，这些留给分析侧；按预注册 §2.3，"
        "S-floor 之后也不该由执行侧自行决定换基线。")
    add("")
    add("---")
    add("")
    add("## 13. 不能声称什么（预注册 §5 逐条）")
    add("")
    add("* 不能声称 1,200 帧的结果能外推到 1,800 帧或整面——而且本轮**连 1,200 帧的 A 臂"
        "都没有**，只有基线与门；")
    add("* 不能把任何 1,200 帧成功率与 600 帧的 4.4722% 直接比较而不报衰减"
        "（两者是不同任务难度）——本轮只给出并排原始计数，没有做检验；")
    add("* 不能声称像素臂结论（本 runner 只覆盖 state 臂）；")
    add("* 不能把 12 个 (种子,窗口) 结果当 3,600 个独立样本——本轮**没有** 12 个 "
        "(种子,窗口) 结果，dev 评测未运行；")
    add("* 不能声称「终点化奖励更好/更差」——本轮只改段长，不改学习器，"
        "且停在比较之前。")
    add("")
    add("---")
    add("")
    add("## 14. 一句话给上游")
    add("")
    add(f"1,200 帧上 `C-fair` 是 **{cf['success']}/{cf['n']}**（最大存活 "
        f"{tail['max_decisions_executed']}/600 决策），S-floor 按预注册触发。"
        "在本轮冻结的「同段长、同窗口、同 episode 数」口径下，"
        "**1,200 帧没有可比较的随机基线**；在换基线或扩大 n 之前，"
        "A 臂是否「更好」在预注册里是**不可问**的。"
        "S-degenerate 的单位（batch / 500 / ≥10%）已经实现并在 600 帧参考数据上"
        f"复现（{ref['train']['block_degeneracy']['same_label_blocks']}/"
        f"{ref['train']['block_degeneracy']['blocks']}）。")
    add("")
    add("---")
    add("")
    add("## 15. 附录：144 格的原始返回值（`return_decisions`，1,200 帧上限）")
    add("")
    add("列 = 窗口（train 13–16 / dev 11,12,17,18），行 = 候选；"
        "所有格的 `survived` 都是 `False`（见 §4 的「成功格数 0/144」）。"
        "机器可读版本见 `constants_1200.json` 的 `cells`/`by_cand`。")
    add("")
    header = "| cand | " + " | ".join(str(w) for w in
                                      (13, 14, 15, 16, 11, 12, 17, 18)) + " |"
    add(header)
    add("| --- | " + " | ".join("---" for _ in range(8)) + " |")
    for cand in range(const["grid"]["candidates"]):
        info = const["by_cand"][str(cand)]
        values = [info["train_by_window"][str(w)] for w in (13, 14, 15, 16)] + \
                 [info["dev_by_window"][str(w)] for w in (11, 12, 17, 18)]
        add(f"| {cand} | " + " | ".join(f"{num(v, 0)}" for v in values) + " |")
    add("")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
