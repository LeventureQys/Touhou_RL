# 索引 — v4.3.3 学习器修复（接手从这里开始）

> v4.3.3 只做一件事：把 v4.3.2 里发现的「策略塌缩成单一恒定动作」这个**具体缺陷**修掉，
> 用**单因子**改动（returns-to-go + 逐 episode 标准化 + 熵正则）重跑同一套实验，其余全部冻结。

## 1. 读什么

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 约 130 行 |
| **要核数字** | [`evidence/REPAIR/ANALYSIS.md`](evidence/REPAIR/ANALYSIS.md) + [`analysis.json`](evidence/REPAIR/analysis.json) | 22 KB |
| **要复跑** | [`evidence/REPAIR/RUN.md`](evidence/REPAIR/RUN.md) + [`evidence/REPAIR/commands.tsv`](evidence/REPAIR/commands.tsv) | 20 KB |
| **要看判据** | [`PREREGISTRATION_REPAIR_001.md`](PREREGISTRATION_REPAIR_001.md) | 7 KB |
| **要看改了哪行** | [`evidence/REPAIR/v432_fork_arm.diff`](evidence/REPAIR/v432_fork_arm.diff)（185+/11−） | 15 KB |

## 2. 三十秒版本

- 单因子修复：优势从「整条 episode 一个标量」改成 **returns-to-go（γ=0.99，逐 episode 标准化）**，并加 **熵正则 β=0.01**；其余（观测/模型/动作/帧数/样本量/窗口/基线/保真门）**全部冻结**。
- **塌缩消失**：最匹配单候选命中率 100% / 98.1% / 99.1% → **10.67%**；格子内不同取值 36–101（v4.3.2 是 5/12 格单值、12/12 格众数占比 ≥0.96）。
- **均值没变好**：dev 池化 **75.10** vs `C-fair` **72.29**（p=0.099）、可部署恒定动作 **172.25** ⇒ **P3 不成立、`S2` 仍触发**、§4.4 **判负**。
- **唯一变好的是任务成功率**：**4.03%（145/3,600）** vs 随机 **1.17%** vs 恒定动作 **0%**；但集中在 seed2（127/145）与 w17（85/145），种子级/窗口级都不显著。
- 可行性证据：`frozen` 默认行为未变（A/B 60/60 条逐位相同、`constants.json` **144/144** 格逐位相同）。

## 3. 与上一轮的关系

| | v4.3.2（frozen） | v4.3.3（repair） |
| --- | --- | --- |
| 学习器 | 单一标量优势、无熵项 | returns-to-go + 标准化 + 熵 β=0.01 |
| 塌缩 | **三个种子全部塌成恒定动作** | **消失**（最匹配候选 ≤10.67%） |
| dev 池化均值 | 132.80 | **75.10** |
| 任务成功率 | 0/3,600 | **145/3,600（4.03%）** |
| 与可部署 172.25 | 低（−39.45） | 更低 |
| `S2` | 触发 | **仍触发** |

> 两轮的学习器不同，**不能**把差异单独归因于"熵项"或"returns-to-go"；它们只是两套配置的经验对照。

## 4. 复现（不启引擎）

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .tmp_v433_analysis\run_all.ps1
```

## 5. 范围

- 未改 `Document/Update/Alpha/v4.3.1/**`、`v4.3.2/**`、`touhou_rl/**`、`/root/Touhou_RL/third_party/**`；引擎 `rl_v3` 仍 `691bfd77…`。
- `tools/rl/v432_fork_arm.py` 只**新增** `--learner {frozen,repair}`（默认 `frozen`），改前/改后 sha256 与完整 diff 都在证据目录。
- 音频全程静音（本轮 39/39 私有 cfg muted、0 audible）、收尾无残留 `th08-modern`。
