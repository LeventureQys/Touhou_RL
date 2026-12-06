# 索引 — v5.6.0 课程式阈值奖励 {75, 150, 300, 600}（CURR-001，接手从这里开始）

> v5.6.0 **只做一件事**：把阈值集从 v5.5.0 的 **{300, 600}** 换成**课程式 {75, 150, 300, 600}**（每个「首次跨过」+1，最多 4），
> 其余全部冻结（每决策奖励 0、γ=0.99、逐 episode 标准化 + EMA 回退、β=0.01、Adam 3e-3、clip 1.0、600 决策预算、3×4,000 样本、3×4×300 评测、106 维观测、`Policy(106,64,18)`、18 候选、2 帧）。
> 这一轮是 v5.5.0 `S-sparse`（dev 98.64% 的 episode 回报恒为 0）的**处方执行**。
> **结论：P1（≥300）FAIL —— 0.8056% 比基线 1.2500% 还低；P2（≥150）PASS 且强显著 —— 18.1667% vs 8.6667%（p = 1.37e-16）；P3（均值）按点估计 PASS，但置换 p = 0.0649、簇置换 0.4764、符号 1/4 ⇒ 优势不可归因；`S-sparse` 在 dev 口径下触发（68.6944%）；判定 = `S-mixed`。**

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 六节：§0 一句话 → §1 改了什么 → §2 判据表 → §3 有效性诊断 → §4 并排 → §5 能/不能声称 → §6 合规与冲突 |
| **要核某个数字** | [`evidence/CURR/ANALYSIS.md`](evidence/CURR/ANALYSIS.md) | 25,328 字节；逐行重算 `train_seed{0,1,2}.jsonl`（12,000）+ `eval_armA_seed{0,1,2}.jsonl`（3,600） |
| **要机器可读的判定** | [`evidence/CURR/analysis.json`](evidence/CURR/analysis.json) | 74,723 字节；`B_P1_reached300` / `C_P2_reached150` / `D_P3_mean` / `E_P4_descriptive` / `F_S_sparse` / `G_collapse_diagnostics` / `H_validity_discount` / `J_mid_vs_tail` / `K_stop_conditions` / `N_run_md_crosscheck` / `verdicts` |
| **要复跑实验** | [`evidence/CURR/RUN.md`](evidence/CURR/RUN.md) + [`commands.tsv`](evidence/CURR/commands.tsv) | 386 行，34,470 字节；**15** 条命令 + 退出码 + 墙钟 |
| **要知道判据怎么定的** | [`PREREGISTRATION_CURR_001.md`](PREREGISTRATION_CURR_001.md) | 85 行，3,925 字节（FROZEN，sha256 `739c28e58630bd10d7f17f27de87ac6bdcbb19cd3c9b87d4bddf5a7c9ea9abcb`） |
| **要查奖励实现对不对** | [`evidence/CURR/selfcheck_curr.json`](evidence/CURR/selfcheck_curr.json) + `selfcheck_curr.py` | 四个阈值的「首次跨过才付 +1」边界用例 |
| **要查保真门（`S-fork`）** | [`evidence/CURR/fidelity_v560.json`](evidence/CURR/fidelity_v560.json)、[`evidence/CURR/ab_compare.json`](evidence/CURR/ab_compare.json) | 五条断言全 True；A/B 判 **PASS** |
| **要查单值格塌缩** | [`evidence/CURR/analysis.json`](evidence/CURR/analysis.json) `G_collapse_diagnostics` | **3/12**：seed2 / w11、w12、w18，`distinct_returns = 1`；非单值格最小 13 |
| **要查退化占比与基线归一化稀疏度** | [`evidence/CURR/analysis.json`](evidence/CURR/analysis.json) `F_S_sparse` + `J_mid_vs_tail` | dev **68.6944%** / train **11.5500%**；`C-fair lt75 = 67.0000%`（v5.6.0 反而 **+1.6944 pp**） |
| **要查 `max|Gnorm| = 5.6e6`** | [`evidence/CURR/RUN.md`](evidence/CURR/RUN.md) §3.3 + §9 第 9 条 | 23.1221 / **5,626,023.3492** / 1,540.2538（seed0/1/2）；`b` 最大 **0.9999998322545609** |
| **要查音频/进程合规** | [`evidence/CURR/audio_cfg_audit_self.json`](evidence/CURR/audio_cfg_audit_self.json) | **muted 57 / audible 0** |
| **要查发布清单** | [`evidence/CURR/manifest.json`](evidence/CURR/manifest.json) | `published` = **31**；只读输入 **11**；**checkpoint 不发布** |
| **要看姊妹轮** | [v5.5.0](../v5.5.0/SUMMARY_FOR_DECISION.md) · [v5.3.0](../v5.3.0/SUMMARY_FOR_DECISION.md) · [v5.4.0](../v5.4.0/SUMMARY_FOR_DECISION.md) · [v5.2.0](../v5.2.0/SUMMARY_FOR_DECISION.md) · [v5.1.0](../v5.1.0/README_INDEX.md) | 直接前驱（`S-sparse` 来源）/ 密集奖励 / 30 s 零训练 / `T`+`S` 来源 / `C-fair` 冻结基线 |

## 2. 三十秒版本

- **只改阈值集**：`{300,600}` → **`{75,150,300,600}`**，每个首次跨过 +1（最多 4）；每决策奖励仍 0；其余逐项冻结。
- **P1 FAIL，且显著更低**：**29/3,600 = 0.8056%** vs 基线 **1.2500%**（差 **−0.4444 pp**）；单侧 Fisher p = **0.9383**，odds ratio **0.6416**；**CP95 [0.5401%, 1.1549%] 不覆盖基线**。
- **P2 PASS，强显著**：**654/3,600 = 18.1667%** vs 基线 **8.6667%**（**+9.5000 pp**，率比 **2.0962×**）；Fisher **p = 1.3717e-16**；对预注册字面 8.7000% 的二项 **p = 2.5894e-71**。
- **P3 点估计 PASS、统计不显著**：均值 **78.1453** vs 74.8575（**+3.2878**）；**置换 p = 0.0649**（1,298/20,000）；中位数 **54.0** = 基线（持平）。
- **四条折扣口径一致**：12-vs-4 簇置换 **p = 0.4764**（867/1,820）；4 窗口符号 **1/4**（单侧 p = 0.9375）；簇自助 **[−24.6342, 34.0953]**；episode 自助 **[−0.6256, 7.1784]** —— **全部含 0**。
- **`S-sparse` 触发（dev 口径）**：dev **68.6944%**（2,473/3,600）> 50%；**train 11.5500% 不触发**；口径歧义已列出。
- **但相对零训练基线并不更好**：`C-fair` 的 `lt75 = 67.0000%`，v5.6.0 的 68.6944% 比它**高 1.6944 pp**；≥75 率 31.3056% 比基线 33.0000% **低 1.6944 pp**。
- **3/12 单值格**：seed2 / w11、w12、w18 的 `return_decisions` 在 300 次独立 spawn 下**完全相同**（29 / 30 / 30），策略已塌缩成「只与起点有关的确定性长度」。
- **唯一站得住的方向性描述**：9.94 pp 的质量从 `[75,150)` 搬到 `[150,300)`，≥300 尾部**反向 −0.44 pp**，满段仍 **0/3,600**，max 从 486 降到 **445**。
- **判定**：**`S-mixed`**（P2 成立 / P1 不成立）；`S-sparse` 同时触发且处方相反 ⇒ **预注册未定义优先级，无法判定先执行哪一条**。

## 3. 证据一览（`evidence/CURR/`）

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| 判据 | （上一级）[`PREREGISTRATION_CURR_001.md`](PREREGISTRATION_CURR_001.md) | P1 ≥300 / P2 ≥150 / P3 均值 / P4 描述性 / **S-fork / S-sparse（收紧到 50%）/ S-fail / S-ok / S-mixed** |
| 训练流 | `train_seed{0,1,2}.jsonl`（各 3.49 MB，共 **4,000 × 3 = 12,000** 条） | 用于重建 `std(G)`、跨阈值计数、`max|Gnorm|` |
| 评测 armA | `eval_armA_seed{0,1,2}.jsonl`（各 1.04 MB，共 **1,200 × 3 = 3,600** 条） | 3 种子 × 4 dev 窗口 × 300，cap = 600；P1–P4 的唯一数据源 |
| 诊断 | [`diagnostics.json`](evidence/CURR/diagnostics.json)（60,393 字节） | 逐文件 cap/行数/ckpt 断言、`degeneracy`、`criteria_raw` |
| 保真 / A/B | [`fidelity_v560.json`](evidence/CURR/fidelity_v560.json)、[`ab_compare.json`](evidence/CURR/ab_compare.json)、[`diff_stats.json`](evidence/CURR/diff_stats.json)、`runner.diff` | 保真门五条断言 + 四条旧路径的 A/B 等价 |
| 奖励自检 | [`selfcheck_curr.json`](evidence/CURR/selfcheck_curr.json) + `selfcheck_curr.py` | 四个阈值的边界用例 |
| 统计 | [`analysis.json`](evidence/CURR/analysis.json) + [`ANALYSIS.md`](evidence/CURR/ANALYSIS.md) | 15,600 行逐行重算；`ICC`、簇置换、符号检验、中段/尾部拆解、`RUN.md` 交叉核对 |
| 生成脚本 | `compare_ab.py` / `diagnostics.py` / `make_run_md.py` / `make_diff.py` / `preflight.py` / `publish.py` / `recheck.py` / `report_numbers.py` / `peek.py` / `show_curr.py` / `verify.py` / `_make_scripts.py` / `audit_audio_self.py` | 全部随证据发布，可复跑 |
| 执行 | [`RUN.md`](evidence/CURR/RUN.md) + [`commands.tsv`](evidence/CURR/commands.tsv) + `exec.sh` / `verify.out` | 15 条命令 + 退出码 + 墙钟 |
| 音频合规 | [`audio_cfg_audit_self.json`](evidence/CURR/audio_cfg_audit_self.json) | muted 57 / audible 0 |
| 发布 | [`manifest.json`](evidence/CURR/manifest.json)、[`preflight.json`](evidence/CURR/preflight.json) | published 31；只读 11；**checkpoint 不发布** |

## 4. 判据与停止条件（预注册 §2.2）

| 条目 | 条件 | 本轮结果 |
| --- | --- | --- |
| **P1（主）** | ≥300 率 **> 1.2500%** 且 **≥ 0.5000%** | **FAIL**（0.8056%：过第二道门、**不过第一道**） |
| **P2** | ≥150 率 **> 8.7000%**（基线实测 8.6667%） | **PASS**（18.1667%，两条阈值都过） |
| **P3** | 池化均值 **≥ 74.8575** | **点估计 PASS**（78.1453），**置换 p = 0.0649 不显著** |
| **P4（描述）** | ≥600 条数 / 满段 / 中位数 / max | **0 / 0 / 54.0 / 445** |
| `S-fork` | 保真门失败 | **未触发**（五条断言全 True、A/B PASS） |
| `S-sparse`（收紧） | 退化占比 **> 50%** | **触发（dev 68.6944%）；train 11.5500% 不触发** |
| `S-fail` | P1 与 P2 都不成立 | **未触发**（P2 成立） |
| `S-ok` | P1 与 P2 都成立 | **未触发**（P1 不成立） |
| **`S-mixed`** | 只有一条成立 | **触发**（P2 成立 / P1 不成立） |

## 5. 开放项（接手必须先决定的四件事）

1. **`S-sparse` 与 `S-mixed` 的优先级** —— 两者同时触发，处方相反：`S-sparse` 要求「下一轮把最低阈值降到 **50**」，`S-mixed` 要求「按成立的那条方向调整」（保留/加强 150 这一档）。**预注册没有规定优先级 ⇒ 无法判定先执行哪一条。这是预注册的缺口，不是数据问题。**
2. **`S-sparse` 的 dev / train 口径** —— 预注册只写「退化 episode 占比 > 50%」，没写哪个流。dev 触发、train 不触发 ⇒ **换口径会改变触发结论**。
3. **`max|Gnorm| = 5.6e6` 没有判据覆盖** —— clip=1.0 只限住更新幅度，**没有限住优势值的相对权重**；`RUN.md` 记录了它，`analysis.json` **没有独立复算它**（这是覆盖缺口，不是冲突）。下一轮若沿用同一回退式，需先决定是否裁剪优势值或换分母。
4. **`ANALYSIS.md` 未登记 sha256** —— `analysis.json` 的只读输入里没有 `ANALYSIS.md`，**无法判定**散文件与 `analysis.json` 是否严格同步。复核请只信 `analysis.json` + 原始 JSONL。

## 6. 与相邻版本的关系

| 版本 | 与 v5.6.0 的关系 |
| --- | --- |
| [v5.5.0](../v5.5.0/SUMMARY_FOR_DECISION.md) | **直接前驱**。它的 `S-sparse`（dev 98.6389% 退化）给出的处方就是「改用课程式阈值（先 150，再 300，再 600）」⇒ 本轮用了 **{75,150,300,600}**。退化从 98.6389% 降到 **68.6944%**，是本轮唯一确定的改善。 |
| [v5.3.0](../v5.3.0/SUMMARY_FOR_DECISION.md) | 密集存活奖励。它的 ≥150 率 **30.6944%** 仍高于本轮（18.1667%），≥75 率 57.2500% 也远高于本轮（31.3056%）——**课程的「中段优势」没赢过密集奖励**。 |
| [v5.2.0](../v5.2.0/SUMMARY_FOR_DECISION.md) | `T`（终点化 RL）与 `S`（反事实监督）两条**零训练**臂。`S` 的 ≥300 **14.0000%**、均值 **127.8628**、满段 **5/3,600** 仍是整条奖励路线的天花板。 |
| [v5.4.0](../v5.4.0/SUMMARY_FOR_DECISION.md) | 30 s / 900 决策预算的零训练外推。**预算不同（900 vs 600），不可与本轮相除比较。** |
| [v5.7.0](../v5.7.0/PREREGISTRATION_CF600_001.md) | **路线切换点**：三轮奖励工程（v5.3.0 → v5.5.0 → v5.6.0）都没能动到零训练 `S` 的 14.00%，v5.7.0 因此转回**监督路线**（H=240 反事实标签 + DAgger，覆盖扩到 600 决策）。 |
