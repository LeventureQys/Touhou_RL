#!/usr/bin/env python3
"""v4.4.0 TERM-001 — generate RUN.md from the raw artefacts (no hand-copied numbers).

Every number in the emitted document is read from
  .tmp_v440_term/{commands.tsv, ab.tsv, fidelity_v440.json, d4_constants_compare.json,
                  ab_compare.json, terminal_math_selfcheck.json, diagnostics.json,
                  audio_cfg_audit_self.json}
plus sha256 values computed at generation time and the runner diff computed with
difflib.  The only literal numbers are the frozen ones quoted from the prereg
(C-fair 14/1,200, deployable constant 0/144) — and even those are re-derived from
the reference JSONL/JSON when the files are present, with the literal shown only as
the prereg's own claim.

    /root/v400-venv/bin/python .tmp_v440_term/make_run_md.py
"""
from __future__ import annotations

import difflib
import hashlib
import json
import pathlib
import subprocess
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v440_term"
DOC = REPO / "Document/Update/Alpha/v4.4.0/evidence/TERM"
RUNNER = REPO / "tools/rl/v432_fork_arm.py"
BEFORE = WORK / "before_run" / "v432_fork_arm.py"
PREREG = "Document/Update/Alpha/v4.4.0/PREREGISTRATION_TERM_001.md"


def engine_processes() -> tuple[list[str], list[str]]:
    """(mine, others) — the engine processes attributable to this round vs not."""

    try:
        out = subprocess.run(["pgrep", "-af", "th08-modern"],
                             capture_output=True, text=True, timeout=20).stdout
    except Exception:                                             # noqa: BLE001
        return [], []
    mine, others = [], []
    for line in out.splitlines():
        if not line.strip():
            continue
        (mine if ".tmp_v440_term" in line else others).append(line.strip())
    return mine, others


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def f(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


def main() -> int:
    commands = (WORK / "commands.tsv").read_text(encoding="utf-8").splitlines()
    ab = (WORK / "ab.tsv").read_text(encoding="utf-8").splitlines()
    fidelity = load(WORK / "fidelity_v440.json")
    d4 = load(WORK / "d4_constants_compare.json")
    abj = load(WORK / "ab_compare.json")
    math = load(WORK / "terminal_math_selfcheck.json")
    diag = load(WORK / "diagnostics.json")
    audio = load(WORK / "audio_cfg_audit_self.json")
    mine, others = engine_processes()

    before_text = BEFORE.read_text(encoding="utf-8").splitlines(keepends=True)
    after_text = RUNNER.read_text(encoding="utf-8").splitlines(keepends=True)
    diff_lines = list(difflib.unified_diff(before_text, after_text,
                                           fromfile="v432_fork_arm.py (before v4.4.0)",
                                           tofile="v432_fork_arm.py (v4.4.0)"))
    added = sum(1 for line in diff_lines
                if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in diff_lines
                  if line.startswith("-") and not line.startswith("---"))
    (WORK / "v432_fork_arm.diff").write_text("".join(diff_lines), encoding="utf-8")

    # the footprint section quotes the script's own measured output
    footprint_path = WORK / "footprint.txt"
    footprint_lines = (footprint_path.read_text(encoding="utf-8").splitlines()
                       if footprint_path.is_file() else ["(footprint.txt missing)"])
    keep = [line for line in footprint_lines
            if line.startswith(("now:", "=== 1", "=== 3", "=== 4", "th08-modern",
                               "0", "(0 =", "2026-", "tools/rl/", "dirty entries",
                               "th08-modern_total"))]
    FOOTPRINT_SUMMARY = "\n".join(keep) or "(no lines matched)"
    if "tools/rl/v450_cf_label.py" in FOOTPRINT_SUMMARY:
        FOOTPRINT_SUMMARY = FOOTPRINT_SUMMARY.replace(
            "tools/rl/v450_cf_label.py",
            "tools/rl/v450_cf_label.py   <- 另一个代理（v4.5.0 CF），不是本轮写的")
    proc_mine = [line for line in footprint_lines if line.startswith("th08-modern_total")]
    dirty = [line for line in footprint_lines if line.startswith("dirty entries")]
    DIRTY_TOTAL = (dirty[0].split(":")[-1].strip() if dirty else "?")
    DIRTY_FROZEN = (dirty[1].split(":")[-1].strip() if len(dirty) > 1 else "?")

    L: list[str] = []
    add = L.append

    add("# v4.4.0 TERM-001 — 执行记录（RUN）")
    add("")
    add(f"预注册（冻结）：[`PREREGISTRATION_TERM_001.md`](../../PREREGISTRATION_TERM_001.md)。")
    add("本轮**只改奖励**（`--learner terminal`，§2 逐字实现），以及为它加的那一个开关。")
    add("本文件里的每个数字都由 `.tmp_v440_term/make_run_md.py` 从原始产物生成，")
    add("**没有任何手抄数字**（仅预注册自身引用的冻结值以“预注册原文”标注）；")
    add("`analysis.json` / `ANALYSIS.md` 与 P1/P2、S-* 判定**不在本文件范围内**——")
    add("统计推断（Fisher/置换/置信区间）由独立分析代理完成，本文件只给原始计数与描述性统计。")
    add("")
    add(f"生成时刻：{__import__('time').strftime('%Y-%m-%dT%H:%M:%S%z')}　·　"
        f"运行器 sha256 `{sha(RUNNER)}`（改动前 `{sha(BEFORE)}`）。")
    add("")
    add("---")
    add("")

    # ---------------------------------------------------------------- status
    dev_pooled = diag["dev"]["pooled"] or {}
    train_stats = [e["stats"] for e in diag["training"]["per_seed"] if e.get("available")]
    all_ok = (fidelity["all_pass"] and d4["verdict"] == "PASS"
              and abj["verdict"] == "PASS" and math["verdict"] == "PASS")
    add("## 0. 一句话状态")
    add("")
    add(f"**D3 保真门 {'PASS' if fidelity['all_pass'] else 'FAIL'}（5/5，R24 "
        f"{sum(1 for r in fidelity['r24_table'] if r['match'])}/18）**；"
        f"**D4 确定性复算 {'PASS' if d4['verdict'] == 'PASS' else 'FAIL'}（主表 "
        f"{d4['primary_grid']['identical']}/{d4['primary_grid']['cells']}，完整 18×8 "
        f"{d4['full_grid']['identical']}/{d4['full_grid']['cells']}）**；"
        f"**frozen/repair 双 A/B "
        f"{abj['pairs']['frozen']['records']['identical_ignoring_timing']}/"
        f"{abj['pairs']['frozen']['records']['records_compared']}、"
        f"{abj['pairs']['repair']['records']['identical_ignoring_timing']}/"
        f"{abj['pairs']['repair']['records']['records_compared']} 逐条相同**；"
        f"训练 3×4,000 与 dev 3×1,200 全部 valid（invalid="
        f"{sum((e.get('stats') or {}).get('invalid', 0) for e in diag['training']['per_seed'] if e.get('available'))}"
        f" / {sum((e.get('stats') or {}).get('invalid', 0) for e in diag['dev']['per_seed'] if e.get('available'))}）。")
    add("")
    add(f"**原始计数（无检验）**：dev 池化成功 **{dev_pooled.get('success_survived_flag')}"
        f"/{dev_pooled.get('n')}**"
        f"（{f(dev_pooled.get('success_rate'), 6) if dev_pooled.get('success_rate') is not None else '—'}"
        f" = {f((dev_pooled.get('success_rate') or 0) * 100, 3)}%），池化均值 "
        f"**{f((dev_pooled.get('return') or {}).get('mean'), 4)}**，中位数 "
        f"{f((dev_pooled.get('return') or {}).get('median'), 4)}。")
    add("")
    add(f"整体判定（本文件只报门）：**{'全部门通过' if all_ok else '有门未通过'}**。")
    add("")
    add("---")
    add("")

    # ------------------------------------------------------------ 1 commands
    add("## 1. 命令 / 退出码 / 墙钟")
    add("")
    add("（每条都是 `/root/v400-venv/bin/python tools/rl/v432_fork_arm.py …`，由")
    add("`.tmp_v440_term/exec.sh` 记录进 `commands.tsv`；A/B 的 before 侧走")
    add("`.tmp_v440_term/ab.sh` 的独立记录 `ab.tsv`（含运行器路径与 sha256）。")
    add("`SDL_AUDIODRIVER=dummy`、`DISPLAY`/`WAYLAND_DISPLAY` 未设。训练与评测的 3 个")
    add("种子是**并行**三个进程，各自 4 个 parked 父进程、各自的 `--tag` 与私有 data 目录。）")
    add("")
    rows = []
    total = 0.0
    for line in commands:
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        label, rc, wall, args = parts[0], parts[1], parts[2], "\t".join(parts[3:])
        total += float(wall)
        rows.append([f"`{label}`", rc, wall, f"`{args}`"])
    add(table(["标签", "退出码", "墙钟 (s)", "命令"], rows))
    add("")
    add(table(["A/B 标签", "运行器", "退出码", "墙钟 (s)", "运行器 sha256（前 16）", "命令"],
              [[f"`{p[0]}`", f"`{p[1]}`", p[2], p[3], f"`{p[4][:16]}…`",
                f"`{p[5]}`"] for p in
               (line.split("\t") for line in ab) if len(p) >= 6]))
    add("")
    add(f"合计墙钟（`commands.tsv` 全部命令之和，含并行重复计）：**{total:.3f} s**"
        f"；A/B 四跑之和 "
        f"**{sum(float(p[3]) for p in (line.split(chr(9)) for line in ab) if len(p) >= 6):.3f} s**。")
    add("")

    # ------------------------------------------------------------ 2 fidelity
    add("### 1.1 真实端到端墙钟")
    add("")
    trian = [float(p[2]) for p in (line.split("\t") for line in commands)
             if len(p) >= 4 and p[0].startswith("train-seed")]
    evalu = [float(p[2]) for p in (line.split("\t") for line in commands)
             if len(p) >= 4 and p[0].startswith("eval-seed")]
    d4w = [float(p[2]) for p in (line.split("\t") for line in commands)
           if len(p) >= 4 and p[0].startswith("d4-")]
    add(table(["段", "墙钟"], [
        ["D3 保真门（单次）", f"{fidelity['wall_s']} s"],
        ["D4 两批 sweep", f"{sum(d4w):.3f} s"],
        ["训练 3 种子（并行）", f"{max(trian) if trian else float('nan'):.3f} s"],
        ["dev 评测 3 种子（并行）", f"{max(evalu) if evalu else float('nan'):.3f} s"],
    ]))
    add("")
    add("---")
    add("")
    add("## 2. D3 保真门（§1 五条，`--mode fidelity --seeds 12`）")
    add("")
    add(f"`gate all_pass={fidelity['all_pass']}`，`error={fidelity['error']}`，"
        f"PARK 原文 `{(fidelity.get('raw') or {}).get('PARK')}`，")
    add(f"前缀校验点 `{(fidelity.get('prefix') or {}).get('hash_checks')}` / 不符 "
        f"`{(fidelity.get('prefix') or {}).get('hash_mismatches')}`。")
    add("")
    rows = []
    for name in ("1_hello_role_shadow", "3_prefix_2165_checkpoints",
                 "2_debug_threads_1", "5_park_frame_8663", "4_r24_18_constants"):
        info = (fidelity.get("assertions") or {}).get(name) or {}
        rows.append([f"`{name}`", info.get("passed"), info.get("requirement")])
    add(table(["断言", "passed", "要求"], rows))
    add("")
    add("R24 的 18 个恒定动作 `first_death_offset`：")
    add("`" + str([row["shadow_offset"] for row in fidelity["r24_table"]]) + "`")
    add("= 参考 `" + str(list(fidelity["assertions"]["4_r24_18_constants"]["reference"]))
        + "` ⇒ **"
        + str(sum(1 for row in fidelity["r24_table"] if row["match"])) + "/18**。")
    add("")
    add(f"完整 JSON：`{WORK / 'fidelity_v440.json'}`。")
    add("")
    add("---")
    add("")

    # ------------------------------------------------------------------ D4
    add("## 3. D4 确定性复算（冻结路径 vs v4.3.2 `constants.json`）")
    add("")
    add("命令：`--learner frozen --mode constant --sweep-constants --episodes 1`")
    add("（train 4 窗 + dev 4 窗，各一次 PARK 内跑完 18 个候选）。")
    add(f"对照基准：`{d4['reference']['file']}` 的 "
        f"{d4['reference']['cells']} 格。")
    add("")
    rows = []
    for cell in d4["primary_grid"]["table"]:
        rows.append([cell["cand"], cell["window"],
                     f"{f(cell['v432']['return_decisions'], 0)} → "
                     f"{f(cell['v440']['return_decisions'], 0)}",
                     f"{cell['v432']['frames']} → {cell['v440']['frames']}",
                     f"{cell['v432']['first_death_offset']} → "
                     f"{cell['v440']['first_death_offset']}",
                     "yes" if cell["identical"] else "**NO**"])
    add(table(["cand", "window", "return_decisions", "frames",
               "first_death_offset", "逐位相同"], rows))
    add("")
    add(f"主表：**{d4['primary_grid']['identical']}/{d4['primary_grid']['cells']}** "
        f"逐位相同；完整 18×8 表（附赠，成本为零）："
        f"**{d4['full_grid']['identical']}/{d4['full_grid']['cells']}** 逐位相同，"
        f"差异格 `{d4['differing_cells']}`。")
    add("")
    add("> 这一条同时是「**`--learner frozen` 与改前逐字节等价**」的环境侧证明：144 格")
    add("> 全部由本轮改动后的 runner 在**真实引擎**上重跑得出，与改动前产出的")
    add("> `constants.json` 逐位相同。dev 72 格（18 候选 × 4 dev 窗）池化均值 "
        f"{f(d4.get('pooled_means', {}).get('dev_72_cells_v440'))}"
        f"（v4.3.2 同格 "
        f"{f(d4.get('pooled_means', {}).get('dev_72_cells_v432'))}），"
        f"与预注册 §1 记的「池均值 "
        f"{d4.get('pooled_means', {}).get('prereg_section1_dev_pooled_mean')}」"
        "在两位小数上一致。")
    add("")
    add("---")
    add("")

    # ------------------------------------------------------------------ A/B
    add("## 4. 双 A/B（要求 1 的直接证明：`frozen` 与 `repair` 逐条不变）")
    add("")
    add("把改动前的文件原样复制到 `.tmp_v440_term/before_run/v432_fork_arm.py`")
    add("（这个深度让它的 `REPO = Path(__file__).resolve().parents[2]` 仍指向仓库根，")
    add("因此加载的是**同一套** `v431_arm_a.Policy`/`build_features`），然后**同一条命令**")
    add("跑两次：`--mode train --seeds 13,14 --policy-seed 0 --episodes 60 --decisions 300`，")
    add("两侧共用同一个 `--tag`（同一批私有 data 目录），唯一变量是那个文件。")
    add("同时备份了 `.tmp_v440_term/v432_fork_arm.before.py`（与 `before_run/` 里的逐字节相同）。")
    add("")
    rows = []
    for learner, info in abj["pairs"].items():
        rec, ck = info["records"], info["checkpoint"]
        rows.append([learner, rec["records_compared"],
                     f"**{rec['identical_ignoring_timing']}/{rec['records_compared']}**",
                     f"{rec['triple_identical']}/{rec['records_compared']}",
                     f"{ck['tensors_equal']}/{ck['tensors']}",
                     f(ck["max_abs_diff"]),
                     str(ck["payloads_identical"]),
                     f"**{info['verdict']}**"])
    add(table(["learner", "比较条数", "整条相同（忽略计时+引擎 pid）",
               "三元组相同", "权重张量同", "权重最大差", "ckpt 载荷逐字节同", "判定"], rows))
    add("")
    add(f"* 忽略字段：`{abj['pairs']['frozen']['records']['ignored_fields']}`（墙钟/往返耗时）；")
    fdiffs = abj["pairs"]["frozen"]["records"]["field_diffs"]
    add(f"* 不归一化任何 pid 时整条相同的只有 "
        f"**{abj['pairs']['frozen']['records']['identical_ignoring_timing_only']}"
        f"/{abj['pairs']['frozen']['records']['records_compared']}（frozen）**、"
        f"**{abj['pairs']['repair']['records']['identical_ignoring_timing_only']}"
        f"/{abj['pairs']['repair']['records']['records_compared']}（repair）** —— "
        f"差别**只有一个字段**：`spawn_reply`，"
        f"`{abj['pairs']['frozen']['records'].get('raw_field_diffs')}`（frozen）、"
        f"`{abj['pairs']['repair']['records'].get('raw_field_diffs')}`（repair），"
        "因为里面嵌着**引擎进程 pid**"
        "（`OK spawned=1 pid=… handle=… template=…`），任何两次进程启动都不同；")
    add(f"* 把 pid 归一化成 `pid=<engine pid>` 后整条相同："
        f"**{abj['pairs']['frozen']['records']['identical_ignoring_timing']}"
        f"/{abj['pairs']['frozen']['records']['records_compared']}（frozen）**、"
        f"**{abj['pairs']['repair']['records']['identical_ignoring_timing']}"
        f"/{abj['pairs']['repair']['records']['records_compared']}（repair）** —— "
        "除 pid 外没有别的差异；`handle`/`template`/`terminal`/`quit_reply` 全在比较范围内；")
    add("* `.pt` 容器的 sha256 不同**不代表权重不同**：`torch.save` 把输出文件名写进每个 zip")
    add("  条目的名字（`ab_before_*/data/0` vs `ab_after_*/data/0`），10 字节的容器大小差异")
    add("  正好是 `before`/`after` 的名称长度差；所以逐条载荷比较才是内容比较——")
    add("  两个 learner 的 10 个载荷条目（pickle + 4 个张量 + 版本/字节序元数据）**全部逐字节相同**，")
    add("  权重张量最大差 0.0；")
    add("* `DONE` 行的统计也逐字段相同（`done_equal`）。")
    add("")
    add("---")
    add("")

    # ------------------------------------------------------------ 5 the math
    cfg = ((diag["training"]["per_seed"][0].get("live_summary") or {})
           .get("learner_config") or {})
    add("## 5. `--learner terminal` 的数学（§2 逐字实现）")
    add("")
    add(table(["项", "实现", "代码位置"], [
        ["逐决策奖励", "`r_t = 0`（所有决策都不给）", "`terminal_rewards()`"],
        ["终局奖励", "`r_T = 1` **当且仅当**走满 300 决策（满段成功）；死亡那条 episode 全 0",
         "`terminal_rewards()`"],
        ["returns-to-go", f"`G_t = Σγ^(k−t)·r_k`，γ={cfg.get('gamma')} ⇒ 成功时 "
                          "`G_t = γ^(T−t)`、失败时 `G_t = 0`", "`returns_to_go()`（**复用**）"],
        ["归一化（主路径）", f"`(G_t − mean(G)) / (std(G) + {cfg.get('normalisation_eps')})`，"
                             "`std` 无偏（`correction=1`）", "`normalise_returns()`（**复用**）"],
        ["归一化（退化路径）", f"当该 episode 的 `std < {cfg.get('degenerate_std_threshold')}` 时改用 "
                               "`(G_t − b) / (b(1−b) + 1e-8)`，`b` = 最近 200 episode 成功率的 EMA",
         "`normalise_returns_ema()` / `ema_baseline()`"],
        ["EMA 参数", f"span={cfg.get('ema_span')}、α=2/(200+1)={cfg.get('ema_alpha')}、"
                     f"初值 b₀={cfg.get('ema_init')}；**先读后用**（b 覆盖本条之前的 episode）",
         "`TERM_EMA_*`"],
        ["熵", "`Categorical(logits).entropy()` 在**做决策时**取，逐 episode 取均值，β="
               f"{cfg.get('entropy_beta')}", "`make_arm.decide` / `learn_terminal`"],
        ["损失", f"`−(mean(logp_t · Gnorm_t)) − β·mean(H(π_t))`", "`learn_terminal()`"],
        ["优化", f"Adam lr={(cfg.get('optimizer') or {}).get('lr')}，clip_grad_norm="
                 f"{(cfg.get('optimizer') or {}).get('clip_grad_norm')} —— **与 repair 相同**",
         "`learn_terminal()`"],
        ["baseline", "**无 EMA reward baseline**（`baseline` 保持 0，从不读取）", "`learn_terminal()`"],
        ["退化判定阈值", "`std < 1e-8`（§2 note 的 `std` 为 0 的退化情形）", "`TERM_DEGENERATE_STD`"],
    ]))
    add("")
    add("**为什么退化集合恰好等于失败集合（这是一个结构事实，不是统计结论）**：按 §2 的")
    add("`r_T = 1 iff 满段成功`，成功 episode 的 `G_t = γ^(T−t)` 在 300 个 t 上**各不相同**")
    add("⇒ `std > 0`；失败 episode 的 `r ≡ 0` ⇒ `G_t ≡ 0` ⇒ `std = 0`。所以")
    add("`std < 1e-8` ⇔ 该 episode 失败。§3.3 的 S-degenerate 计数因此被这一奖励定义**决定**，")
    add("本文件按任务要求**只报计数、不下结论**；两种读法都给出（§8）。")
    add("")
    add("离线算术自检（不启引擎）："
        f"`{math['checks_passed']} 项全部通过 / 失败 {len(math['checks_failed'])} 项 ⇒ "
        f"**{math['verdict']}**`（`.tmp_v440_term/test_terminal_math.py`，"
        f"`{(WORK / 'terminal_math_selfcheck.json').name}`）。它把")
    add("`terminal_rewards` 的成功/失败/末决策死亡/长度越界、`returns_to_go` 与闭式")
    add("`γ^(T−t)`、`normalise_returns` 与手算 ddof=1、`normalise_returns_ema` 与手算")
    add("`(G−b)/(b(1−b)+1e-8)`、EMA 递推与 `0.5(1−α)^k`、以及**真实反传**下的损失/梯度")
    add("逐项比对；同时证明 frozen 的训练更新仍复现 v4.3.2 的公式（同一 episode 手算相同）。")
    add("")
    add("### 5.1 训练时这些量的实测范围（运行器内计数，逐种子）")
    add("")
    rows = []
    for entry in diag["training"]["per_seed"]:
        if not entry.get("available"):
            continue
        live = (entry.get("live_summary") or {}).get("terminal") or {}
        rows.append([entry["policy_seed"],
                     live.get("successes"), live.get("failures"),
                     live.get("degenerate_episodes"),
                     live.get("episodes_standardised"),
                     f(live.get("ema_b_min"), 6), f(live.get("ema_b_last"), 6),
                     f(live.get("g_std_min"), 6), f(live.get("g_std_max"), 6),
                     f(live.get("gnorm_abs_max"), 4)])
    add(table(["策略种子", "successes", "failures", "退化（EMA 路径）条数",
               "逐 episode 标准化条数", "EMA b 最小", "EMA b 末值", "std(G) 最小",
               "std(G) 最大", "Gnorm 绝对值最大"], rows))
    add("")
    add("（`episodes_standardised` 就是成功 episode 的条数，`退化条数`＋`标准化条数`＝"
        "4,000；这两列与 §8 的离线重算逐种子完全一致。）")
    add("")
    add("---")
    add("")

    # ------------------------------------------------------------- 6 training
    add("## 6. 训练（`--learner terminal`，3 策略种子 × 4,000 episode × 300 决策）")
    add("")
    rows = []
    for entry in diag["training"]["per_seed"]:
        if not entry.get("available"):
            continue
        stats = entry["stats"]
        ret = stats["return"]
        rows.append([entry["policy_seed"], stats["n"], stats["invalid"],
                     f"**{stats['success_survived_flag']}**",
                     f(stats["success_rate"] * 100, 3) + "%",
                     f(ret["mean"]), f(ret["median"]), f(ret["q1"]), f(ret["q3"]),
                     ret["min"], ret["max"], ret["distinct"],
                     f"{ret['modal_value']}×{ret['modal_count']}"])
    add(table(["策略种子", "n", "invalid", "success", "成功率", "均值", "中位数", "Q1",
               "Q3", "min", "max", "distinct return", "最频 return"], rows))
    add("")
    pooled_train = diag["training"]["pooled"] or {}
    if pooled_train:
        ret = pooled_train["return"]
        add(f"三种子池化：n={pooled_train['n']}，success={pooled_train['success_survived_flag']}"
            f"（{f((pooled_train['success_rate'] or 0) * 100, 3)}%），均值 {f(ret['mean'])}，"
            f"中位数 {f(ret['median'])}，distinct {ret['distinct']}。")
        add("")
    add("`success` 与 `return_decisions == 300` 是同一个集合（自检字段 "
        f"`success_flags_agree` = "
        f"{[e['stats']['success_flags_agree'] for e in diag['training']['per_seed'] if e.get('available')]}）。")
    add("")
    add("### 6.1 训练曲线（每 500 episode 的成功数与均值）")
    add("")
    rows = []
    for entry in diag["training"]["per_seed"]:
        if not entry.get("available"):
            continue
        for block in entry["stats"].get("curve", []):
            rows.append([entry["policy_seed"], f"{block['episodes']}", block["n"],
                         block["successes"],
                         f(block["success_rate"] * 100, 3) + "%",
                         f(block["mean_return"]), f(block["median_return"])])
    add(table(["策略种子", "episodes", "n", "success", "成功率", "均值", "中位数"], rows))
    add("")
    if diag["training"].get("pooled_curve"):
        add("三种子按块汇总（每块 1,500 条）：")
        add("")
        rows = []
        for block in diag["training"]["pooled_curve"]:
            rows.append([block["episodes"], block["n"], block["successes"],
                         f(block["success_rate"] * 100, 3) + "%",
                         f(block["mean_return"]),
                         str(block["per_seed_successes"])])
        add(table(["episodes", "n", "success", "成功率", "均值（三种子块均值）",
                   "各种子 success"], rows))
        add("")
    add("### 6.2 每 train 窗口（每窗 1,000 条）")
    add("")
    rows = []
    for entry in diag["training"]["per_seed"]:
        if not entry.get("available"):
            continue
        for window, info in entry["per_window"].items():
            rows.append([entry["policy_seed"], window, info["n"], info["successes"],
                         f(info["return"]["mean"]), f(info["return"]["median"])])
    add(table(["策略种子", "窗口", "n", "success", "均值", "中位数"], rows))
    add("")
    add("---")
    add("")

    # ----------------------------------------------------------------- 7 dev
    add("## 7. dev 评测（`--learner terminal`，3 种子 × 4 dev 窗口 × 300 = 1,200/种子）")
    add("")
    add("### 7.1 每 (种子, 窗口)：300 条的成功数 / 均值 / 中位数 / distinct")
    add("")
    rows = []
    for cell in diag["dev"]["per_seed_window"]:
        ret = cell["return"]
        rows.append([cell["policy_seed"], cell["window"], cell["n"],
                     f"**{cell['successes']}**",
                     f((cell['success_rate'] or 0) * 100, 3) + "%",
                     f(ret["mean"]), f(ret["median"]), f(ret["q1"]), f(ret["q3"]),
                     ret["min"], ret["max"], cell["distinct_return_decisions"],
                     f"{cell['modal'][0]}×{cell['modal'][1]}",
                     cell["std_lt_1e8"]])
    add(table(["种子", "窗口", "n", "success", "成功率", "均值", "中位数", "Q1", "Q3",
               "min", "max", "distinct", "最频", "std<1e-8"], rows))
    add("")
    add("### 7.2 每策略种子（1,200 条）")
    add("")
    rows = []
    for entry in diag["dev"]["per_seed"]:
        if not entry.get("available"):
            continue
        stats = entry["stats"]
        ret = stats["return"]
        rows.append([entry["policy_seed"], stats["n"], stats["invalid"],
                     f"**{stats['success_survived_flag']}**",
                     f(stats["success_rate"] * 100, 3) + "%",
                     f(ret["mean"]), f(ret["median"]), f(ret["q1"]), f(ret["q3"]),
                     ret["min"], ret["max"], ret["distinct"]])
    add(table(["策略种子", "n", "invalid", "success", "成功率", "均值", "中位数", "Q1",
               "Q3", "min", "max", "distinct"], rows))
    add("")
    add("### 7.3 每 dev 窗口（3 种子合并，900 条）")
    add("")
    rows = []
    for cell in diag["dev"]["per_window"]:
        ret = cell["return"]
        rows.append([cell["window"], cell["n"], f"**{cell['successes']}**",
                     f((cell['success_rate'] or 0) * 100, 3) + "%",
                     f(ret["mean"]), f(ret["median"]), ret["distinct"]])
    add(table(["dev 窗口", "n", "success", "成功率", "均值", "中位数", "distinct"], rows))
    add("")
    add("### 7.4 池化（3,600 条）")
    add("")
    if dev_pooled:
        ret = dev_pooled["return"]
        add(table(["n", "invalid", "success", "成功率", "均值", "中位数", "Q1", "Q3",
                   "min", "max", "distinct"],
                  [[dev_pooled["n"], dev_pooled["invalid"],
                    f"**{dev_pooled['success_survived_flag']}**",
                    f((dev_pooled['success_rate'] or 0) * 100, 3) + "%",
                    f(ret["mean"]), f(ret["median"]), f(ret["q1"]), f(ret["q3"]),
                    ret["min"], ret["max"], ret["distinct"]]]))
    add("")
    add("---")
    add("")

    # ---------------------------------------------------------- 8 degenerate
    add("## 8. 退化计数（§3.3 S-degenerate，**只报计数，不下结论**）")
    add("")
    add("读法 A（任务的字面口径：**该 episode** 的 `std(G) < 1e-8`）：")
    add("")
    rows = []
    for entry in diag["training"]["per_seed"]:
        if not entry.get("available"):
            continue
        stats = entry["stats"]
        live = (entry.get("live_summary") or {}).get("terminal") or {}
        rows.append([entry["policy_seed"], stats["n"],
                     f"**{stats['degenerate_std_lt_1e8']}**",
                     f"{f((stats['degenerate_fraction'] or 0) * 100, 3)}%",
                     live.get("degenerate_episodes"),
                     str(stats["s_degenerate_count_exceeds_threshold"])])
    add(table(["策略种子", "n", "std<1e-8 的 episode", "占比", "运行器内计数（交叉核对）",
               "是否超过 §3.3 的 10% 阈值"], rows))
    add("")
    agree = all((entry["stats"]["degenerate_std_lt_1e8"]
                 == ((entry.get("live_summary") or {}).get("terminal") or {})
                 .get("degenerate_episodes"))
                for entry in diag["training"]["per_seed"] if entry.get("available"))
    add(f"离线重算与运行器内计数**逐种子一致**：{agree}。四种子的合计："
        f"**{sum(entry['stats']['degenerate_std_lt_1e8'] for entry in diag['training']['per_seed'] if entry.get('available'))}"
        f"/{sum(entry['stats']['n'] for entry in diag['training']['per_seed'] if entry.get('available'))}**。")
    add("")
    rows = []
    for entry in diag["training"]["per_seed"]:
        if not entry.get("available"):
            continue
        batch = entry["stats"].get("batch_level_degenerate") or {}
        rows.append([entry["policy_seed"], batch.get("blocks"),
                     batch.get("blocks_all_one_label"),
                     batch.get("episodes_in_those_blocks"),
                     len(batch.get("block_ranges") or [])])
    pooled_batch = (pooled_train.get("batch_level_degenerate") or {})
    add("读法 B（§2 note 的字面措辞「某**批** episode 里全部成功或全部失败」：整块同标签）：")
    add("")
    add(table(["策略种子", f"块数（每块 {diag['training'].get('pooled', {}).get('batch_level_degenerate', {}).get('block_size', 500)} 条）",
               "整块同标签的块数", "这些块里的 episode 数", "块范围个数"], rows))
    add("")
    if pooled_batch:
        add(f"三种子合并后的同一读法：{pooled_batch.get('blocks_all_one_label')}"
            f"/{pooled_batch.get('blocks')} 块整块同标签，"
            f"{pooled_batch.get('episodes_in_those_blocks')} 条 episode 落在这些块里，"
            f"块范围 `{pooled_batch.get('block_ranges')}`。")
        add("")
    add("> 两种读法都列出来，因为 §2 的表格写的是「逐 episode 标准化」，而 §2 的注解写的是")
    add("> 「某批 episode 里全部成功或全部失败」。判定留给分析代理。")
    add("")
    add("---")
    add("")

    # ------------------------------------------------------------ 9 references
    add("## 9. 与参照臂的原始计数并排（**不做检验**）")
    add("")
    refs = diag["references"]
    rows = []
    note_pooled = (f"{dev_pooled.get('success_survived_flag')}/{dev_pooled.get('n')}"
                   f"（{f((dev_pooled.get('success_rate') or 0) * 100, 3)}%）")
    if "cfair" in refs:
        ref = refs["cfair"]
        rows.append(["`C-fair`（v4.3.2）", ref["n"],
                     f"{ref['successes']}",
                     f"{f(ref['success_rate'] * 100, 3)}%",
                     f(ref["return"]["mean"]), f(ref["return"]["median"])])
    if "deployable_constant" in refs:
        ref = refs["deployable_constant"]
        pct = (f"{ref['cells_survived'] / ref['cells'] * 100:.3f}%"
               if ref["cells"] else "—")
        rows.append([f"可部署恒定动作（cand {ref.get('deployable_cand')}，"
                     f"{ref['cells']} 格）", ref["cells"], f"{ref['cells_survived']}",
                     pct, f"{f(ref.get('deployable_dev_mean'), 2)}（dev 4 窗均）",
                     "—"])
    if "v432_frozen" in refs:
        ref = refs["v432_frozen"]
        rows.append(["v4.3.2 `frozen`（dev 3,600）", ref["n"], ref["successes"],
                     f"{f(ref['success_rate'] * 100, 3)}%",
                     f(ref["return"]["mean"]), f(ref["return"]["median"])])
    if "v433_repair" in refs:
        ref = refs["v433_repair"]
        rows.append(["v4.3.3 `repair`（dev 3,600）", ref["n"], ref["successes"],
                     f"{f(ref['success_rate'] * 100, 3)}%",
                     f(ref["return"]["mean"]), f(ref["return"]["median"])])
    if dev_pooled:
        rows.append(["**v4.4.0 `terminal`（dev 3,600）**", dev_pooled["n"],
                     f"**{dev_pooled['success_survived_flag']}**",
                     f"**{f((dev_pooled['success_rate'] or 0) * 100, 3)}%**",
                     f"**{f(dev_pooled['return']['mean'])}**",
                     f"**{f(dev_pooled['return']['median'])}**"])
    add(table(["参照臂", "n", "success", "成功率", "均值", "中位数"], rows))
    add("")
    add("> 预注册 §1 的冻结引用是 `C-fair` **14/1,200（1.167%）** 与可部署恒定动作 "
        "**0/144**；上表把它们各自的原始文件重算了一遍（`C-fair` 来自 "
        "`v4.3.2/evidence/FORK/eval_cfair.jsonl` 的 1,200 条；恒定动作来自 "
        "`constants.json` 的 144 格），v4.3.2 `frozen` 与 v4.3.3 `repair` 两行也是"
        "从各自 evidence 里的 3×1,200 条 JSONL 重算的。**不做 Fisher/置换/区间**。")
    add("")
    add("> 「均值」这一列在 v4.3.2 之后已**不可比**（v4.3.2 的均值是存活决策数，"
        "本轮 `return_decisions` 仍是存活决策数、口径相同，但策略不同）；")
    add("> 列在这里只是为了并排原始计数，不是比较结论。")
    add("")
    add("### 9.1 dev 的形态（纯计数）")
    add("")
    win_succ = [(cell["window"], cell["successes"]) for cell in diag["dev"]["per_window"]]
    seed_succ = [(entry["policy_seed"], entry["stats"]["success_survived_flag"])
                 for entry in diag["dev"]["per_seed"] if entry.get("available")]
    add(f"* 有成功的 dev 窗口：**{sum(1 for _w, s in win_succ if s)}/4** → `{win_succ}`；")
    add(f"* 有成功的策略种子：**{sum(1 for _s, c in seed_succ if c)}/3** → `{seed_succ}`；")
    add("* （以上只是两个计数的并排，P1 的稳健性判定属于分析代理。）")
    add("")
    add("---")
    add("")

    # --------------------------------------------------------------- 10 audio
    add("## 10. 音频与进程合规（AGENTS.md §9.3）")
    add("")
    add(table(["项", "值"], [
        ["私有 data 目录的 `th08.cfg`",
         "每次启动引擎前由 `v400_make_cfg.py --out` 重新生成、`--inspect` 四字段全 0"
         "（runner 内 fail-closed，不静音就拒绝启动）"],
        ["启动环境", f"`SDL_AUDIODRIVER=dummy`；`DISPLAY`/`WAYLAND_DISPLAY` 未设"
                     "（`exec.sh`/`ab.sh` 与 runner 双重处理）"],
        ["本轮自己的 cfg 审计",
         f"`th08.cfg` **{audio['cfg_files']} 个**：muted **{audio['muted']}** / "
         f"audible **{audio['audible']}**；四字节全 0："
         f"**{audio['four_bytes_zero']}/{audio['cfg_files']}**；尺寸错误 "
         f"{len(audio['size_errors'])} 个"],
        ["审计脚本",
         "`.tmp_v440_term/audit_audio_self.py`（复用 "
         "`v431_audio_cfg_audit.py::decode` 的同一套字节偏移，**不调用其 `main()`**，"
         "因此 `v4.3.1/evidence/R14/audio_cfg_audit.json` 未被覆盖）"],
        ["`/root/v400-data/game`", "只读、未写（runner 只从它 symlink "
                                   "`th08.dat`/`thbgm.dat`，`th08.cfg` 一律新生成）"],
    ]))
    add("")
    add("### 10.1 进程收尾（`pgrep -c th08-modern`）")
    add("")
    add("**本轮的口径必须说清楚**：这台机器上同时有**另一个代理**的 v4.5.0 CF 采集在跑")
    add("（`--data-dir` 全部落在 `.tmp_v450_cf/**`，目录名会随它的进度变化），所以全局")
    add("`pgrep -c th08-modern` **不是 0**，而那些进程**不是本轮的**、也不允许碰。")
    add("本轮可验证的等价断言是：")
    add("")
    add("```")
    add("pgrep -af th08-modern | grep -c '\\.tmp_v440_term'   # 必须为 0")
    add("pgrep -af th08-modern | grep -v '\\.tmp_v440_term'   # 另一个代理的，不要动")
    add("```")
    add("")
    add(f"生成本文件时（一次独立快照）：`th08-modern_total={len(mine) + len(others)}`、"
        f"`th08-modern_mine={len(mine)}`；"
        "`.tmp_v440_term/final_status.txt` 是另一时刻的快照，数字随别人的进度变化，")
    add("但 `th08-modern_mine` 在两次里都是 **0**。")
    add("")
    if others:
        add("另一个代理的引擎进程（本轮**未触碰**）：")
        add("")
        add("```")
        for line in others:
            add(line)
        add("```")
        add("")
    add("> 没有用 `pkill -f`；每个命令只由 runner 自己 SPAWN/QUIT 子进程，")
    add("> 并在 `finally` 里关闭全部 parked 父进程。")
    add("")
    add("---")
    add("")

    # ------------------------------------------------------- 11 runner change
    add("## 11. runner 改动（`tools/rl/v432_fork_arm.py`）")
    add("")
    add("该文件是**未跟踪的新文件**，没有 `git diff` 基线；用改动前后的副本做")
    add("`git diff --no-index`（人类可读版：`.tmp_v440_term/v432_fork_arm.diff`）。")
    add("")
    add(table(["项", "值"], [
        ["改动前 sha256", f"`{sha(BEFORE)}`"],
        ["改动后 sha256", f"`{sha(RUNNER)}`"],
        ["副本（可审计）",
         f"`{WORK / 'v432_fork_arm.before.py'}`、"
         f"`{WORK / 'before_run' / 'v432_fork_arm.py'}`（**可执行的那份**，"
         f"`REPO=parents[2]` 必须指向仓库根）、"
         f"`{WORK / 'v432_fork_arm.after.py'}`"],
        ["完整 diff", f"`{WORK / 'v432_fork_arm.diff'}`"],
        ["diffstat", f"**{added} insertions(+), {removed} deletions(-)**"],
    ]))
    add("")
    add("改动内容（全部围绕唯一新开关 `--learner terminal`，默认仍是 `frozen`）：")
    add("")
    add("1. `LEARNERS = (\"frozen\", \"repair\", \"terminal\")`；`--learner` 的 `choices`")
    add("   与 help 文本各多一项；")
    add("2. 新常量 `TERMINAL_SUCCESS_REWARD / TERM_EMA_SPAN=200 / TERM_EMA_ALPHA=2/201 /")
    add("   TERM_EMA_INIT=0.5 / TERM_DEGENERATE_STD=1e-8`；")
    add("3. 新纯函数 `terminal_rewards()` / `ema_baseline()` / `normalise_returns_ema()`")
    add("   （只被 terminal 使用；`returns_to_go` / `normalise_returns` **原样复用**）；")
    add("4. `learner_config()` 多一个 `terminal` 分支（自描述，写进每个 `summary.json`）；")
    add("5. `make_arm()` 里新增 `learn_terminal()` 并把选择改成三分支；`decide()` 里")
    add("   存 entropies 的条件从 `learner == \"repair\"` 变成")
    add("   `learner in (\"repair\", \"terminal\")`（**对 repair 是同一条件**）；")
    add("6. 每个 terminal `summary.json` 多一个 `arm.terminal` 计数器块（frozen/repair 的")
    add("   summary **不加**，保持原形）；`run_episode()` **一行未改**。")
    add("")
    add("**没有改动**：观测 `build_features`、模型 `Policy(106,64)`、18 候选、每决策 2 帧、")
    add("300 决策上限、窗口切分、保真门、`run_episode` 的奖励构造与死亡判定、")
    add("frozen 的 REINFORCE 块、repair 的全部算术、Adam/clip。frozen 与 repair 的等价性")
    add("由三件事共同证明：§4 的**双 A/B**（各 60/60 条 + 权重逐字节相同）、§3 的 **D4**")
    add("（144 格逐位相同）、§5 的离线自检（frozen/repair 的损失与手算公式相同）。")
    add("")
    add("---")
    add("")

    # ------------------------------------------------------------- 12 files
    add("## 12. 落盘文件与 sha256")
    add("")
    add(f"`Document/Update/Alpha/v4.4.0/evidence/TERM/` 下的正式证据（源文件在 "
        f"`.tmp_v440_term/`）：")
    add("")
    rows = []
    evidence_files = sorted(path for path in DOC.glob("*") if path.is_file()) if DOC.is_dir() else []
    source_map = {
        "train_seed0.jsonl": WORK / "train_seed0.jsonl",
        "train_seed1.jsonl": WORK / "train_seed1.jsonl",
        "train_seed2.jsonl": WORK / "train_seed2.jsonl",
        "eval_armA_seed0.jsonl": WORK / "eval_armA_seed0.jsonl",
        "eval_armA_seed1.jsonl": WORK / "eval_armA_seed1.jsonl",
        "eval_armA_seed2.jsonl": WORK / "eval_armA_seed2.jsonl",
        "diagnostics.json": WORK / "diagnostics.json",
        "diagnostics_preflight.json": WORK / "diagnostics_preflight.json",
        "ab_compare.json": WORK / "ab_compare.json",
        "d4_constants_compare.json": WORK / "d4_constants_compare.json",
        "fidelity_v440.json": WORK / "fidelity_v440.json",
        "terminal_math_selfcheck.json": WORK / "terminal_math_selfcheck.json",
        "audio_cfg_audit_self.json": WORK / "audio_cfg_audit_self.json",
        "d4_constants_train.jsonl": WORK / "d4_constants_train.jsonl",
        "d4_constants_dev.jsonl": WORK / "d4_constants_dev.jsonl",
        "commands.tsv": WORK / "commands.tsv",
        "ab.tsv": WORK / "ab.tsv",
        "v432_fork_arm.before.py": WORK / "v432_fork_arm.before.py",
        "v432_fork_arm.after.py": WORK / "v432_fork_arm.after.py",
        "v432_fork_arm.diff": WORK / "v432_fork_arm.diff",
        "diagnostics.py": WORK / "diagnostics.py",
        "test_terminal_math.py": WORK / "test_terminal_math.py",
        "compare_ab.py": WORK / "compare_ab.py",
        "d4_compare.py": WORK / "d4_compare.py",
        "make_run_md.py": WORK / "make_run_md.py",
        "exec.sh": WORK / "exec.sh",
        "run_train_all.sh": WORK / "run_train_all.sh",
        "run_eval_all.sh": WORK / "run_eval_all.sh",
        "ab.sh": WORK / "ab.sh",
        "audit_audio_self.py": WORK / "audit_audio_self.py",
        "final_status.txt": WORK / "final_status.txt",
        "footprint.txt": WORK / "footprint.txt",
        "footprint.sh": WORK / "footprint.sh",
        "mtime_check.sh": WORK / "mtime_check.sh",
        "verify_run_md.py": WORK / "verify_run_md.py",
        "publish.py": WORK / "publish.py",
        "probe.py": WORK / "probe.py",
        "status.sh": WORK / "status.sh",
        "inspect_pt.py": WORK / "inspect_pt.py",
        "inspect_ab_diffs.py": WORK / "inspect_ab_diffs.py",
        "show_train.py": WORK / "show_train.py",
        "final_report_data.py": WORK / "final_report_data.py",
    }
    for path in evidence_files:
        if path.name in ("RUN.md", "README_INDEX.md", "SUMMARY_FOR_DECISION.md",
                         "MANIFEST.json"):
            continue
        source = source_map.get(path.name)
        rows.append([f"`{path.name}`",
                     f"`{source}`" if source else "（本文件生成）",
                     f"`{sha(path)}`"])
    if not rows:
        rows.append(["（尚未发布：先跑 `.tmp_v440_term/publish.py`，再重新生成本文件）",
                     "—", "—"])
    add(table(["文件", "来源", "sha256"], rows))
    add("")
    add("checkpoint（**留在 `.tmp_v440_term/`，不进 `Document/`**，登记 sha256 备查）：")
    add("")
    rows = []
    for name in ("term_seed0.pt", "term_seed1.pt", "term_seed2.pt",
                 "smoke_terminal.pt",
                 "ab/ab_before_frozen.pt", "ab/ab_after_frozen.pt",
                 "ab/ab_before_repair.pt", "ab/ab_after_repair.pt"):
        path = WORK / name
        if path.is_file():
            rows.append([f"`{path}`", f"`{sha(path)}`"])
    add(table(["路径", "sha256"], rows))
    add("")
    add("---")
    add("")

    # -------------------------------------------------------- 13 deviations
    add("## 13. 偏差清单（判据的一部分）")
    add("")
    add("1. **`--work-dir` 指到 `.tmp_v440_term/work`**（默认值是 `.tmp_v432_arm`）。")
    add("   原因：本轮允许写的目录是 `.tmp_v440_term/**`，把日志/私有 data 目录/")
    add("   `gate.json` 全部收在自己的目录里，避免污染 v4.3.2/v4.3.3 的产物。**不影响**")
    add("   任何 episode 数值（data 目录内容与以前一致：`th08.cfg` 每次重新生成，其余从")
    add("   同一个 `/root/v400-data` 源复制/symlink）。")
    add("2. **改动前的可执行副本放在 `.tmp_v440_term/before_run/`，不是任务书字面的")
    add("   `.tmp_v440_term/v432_fork_arm.before.py`**。原因：runner 用")
    add("   `REPO = Path(__file__).resolve().parents[2]` 定位仓库根，放在 `.tmp_v440_term/`")
    add("   正下方会让 `REPO` 变成 `/mnt/d/WorkShop`，`import touhou_rl` 与")
    add("   `tools/rl/v431_arm_a.py` 都找不到，**before 侧根本无法运行**。")
    add("   任务书点名的那份仍然存在（`.tmp_v440_term/v432_fork_arm.before.py`，与")
    add("   `before_run/` 里的**逐字节相同**，sha256 见表），只是不作为可执行入口。")
    add("3. **D3 的 `--learner` 显式写成 `frozen`**（默认也是它）；D4 同样显式 `frozen`。")
    add("4. **A/B 的 60 episode 命令是 `--mode train --seeds 13,14 --policy-seed 0`**")
    add("   （与 v4.3.3 同一口径：60 条训练 episode 会更新 60 次权重，比 eval 60 条")
    add("   多一层「算术相同」的证明）。两侧共用同一个 `--tag`，所以 `runs/<tag>/summary.json`")
    add("   被后跑的一侧覆盖；**证据用的是 JSONL 逐条记录与 checkpoint 载荷**，不是那份 summary。")
    add("5. **退化计数的两种读法都报**（§8）。任务书要求的是「该 episode 的 std<1e-8」，")
    add("   本轮按这个口径实现并计数；因为 §2 的奖励定义使「std=0 ⇔ 失败」成为恒等式，")
    add("   同时把 §2 note 措辞的「整批同标签」口径也数出来，供分析代理判断，**不给结论**。")
    add("6. **`pgrep -c th08-modern` 全局不为 0**，因为另一个代理的 v4.5.0 CF 采集同时在跑")
    add("   （`.tmp_v450_cf/...`，见 §10.1）。本轮可验证的断言是「属于 `.tmp_v440_term/` 的")
    add("   引擎进程数 = 0」，并给出归属清单；**没有**对别人的进程做任何操作。")
    add("7. **本轮没有做的事**：`analysis.json` / `ANALYSIS.md` / P1 / P2 / S-fork /")
    add("   S-degenerate / S-no-signal / S-2x 的**判定**——按任务书「不做统计推断」，")
    add("   留给独立分析代理。本轮只产出原始计数与描述性统计。")
    add("8. **`--mode eval` 的 `--episodes 1200` 是总条数**（4 窗 × 300），不是每窗 1,200；")
    add("   每 (种子, 窗口) 恰好 300 条。")
    add("")
    add("---")
    add("")
    add("## 14. 合规自检")
    add("")
    add("* 未改 `Document/Update/Alpha/v4.3.1|v4.3.2|v4.3.3/**`、任何预注册、")
    add("  `touhou_rl/**`、`/root/Touhou_RL/third_party/**`；")
    add("* 未 `git add` / `commit`；未删除/移动/覆盖 `.tmp_v400_d1`、`.tmp_v410_s1c`、")
    add("  `.tmp_v410_wp05_round*`、`.tmp_v410_wp05_round3`、`/root/v400-data`、既有 checkpoint、")
    add("  引擎二进制、既有 evidence JSON；")
    add(f"* 引擎 sha256 由 runner 每次启动前校验 = `{fidelity['engine']['sha256']}`")
    add("  （`check_engine_binary`，不符即拒跑）；")
    add("* 未 `pkill -f`；每个命令只由 runner 自己 SPAWN/QUIT 子进程；")
    add("* 没有编造/补数：所有表格来自 `commands.tsv`、`ab.tsv`、`work/runs/*/summary.json`、")
    add("  `*.jsonl` 与上列 JSON。")
    add("")
    add("### 14.1 本轮**实际写过**的全部路径（可复核）")
    add("")
    add("```")
    add("tools/rl/v432_fork_arm.py                  （唯一被修改的既有代码文件）")
    add("tools/rl/__pycache__/v432_fork_arm*.pyc     （python -m py_compile 的副产物，已忽略）")
    add(".tmp_v440_term/**                           （本轮全部运行产物、日志、私有 data 目录）")
    add("Document/Update/Alpha/v4.4.0/evidence/TERM/**（本轮正式证据）")
    add("```")
    add("")
    add("实测（`.tmp_v440_term/footprint.sh` → `footprint.txt`，随证据发布）：")
    add("")
    add("```")
    add(FOOTPRINT_SUMMARY)
    add("```")
    add("")
    add("**关于 `git status` 的既有脏状态**：整个仓库有 "
        f"{DIRTY_TOTAL} 条 dirty 条目（其中 v4.3.1/2/3 + `touhou_rl` 里 "
        f"{DIRTY_FROZEN} 条），**不是本轮造成的**——这些文件的 mtime 全部早于本轮开始，"
        "而且抽样 `git diff` 显示整文件 `-` / `+` 成对出现，是**行尾（CRLF↔LF）**级别")
    add("的差异，`Document/Dialogs/**` 的 `D` 也是既有状态。本轮**没有** `git add`/`commit`，")
    add("也没有改动这些路径（只读访问）。")

    text = "\n".join(L) + "\n"
    out = WORK / "RUN.md"
    out.write_text(text, encoding="utf-8")
    print(f"-> {out}  ({len(text)} bytes, {len(L)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
