# 第 5 关动作偏好与已知回退

2026-12-02，本机 WSL，原生无渲染模拟器。正式开发最好仍为 Phi 的 26/32。此前扩充模型每版各提出 16 次首次介入，有八次选择了选项 17。该选项在 38607 救回原败局，也在 38610 和 39602 丢掉原胜局。

## 根据相似状态检验已知动作

对每个当前时机和候选移动，只在对应折训练种子中寻找最近的三个不同种子。距离包含当前资源、实际时钟和该移动的短程危险观测。要求其中至少两个种子的同一移动能救回原败局，并且三个近邻均无回退。首次介入从 16 次减到 12 次，已知救回仍为两局，已知回退从三局减到两局，另有两个替代动作缺少终局标签。本项对照没有梯度更新。 [整颗种子留出证据](../../../../../.tmp_v1774_state3_neighbor_evidence_20261202/verification.json)

## 加重已知回退损失

加入七个补测的旧队列动作，训练数据扩充到 41 颗种子、91 个决策点及 425 条实际终局和资源标签。将真实回退样本的直接回报损失权重加倍，再完成 3,200 次实际优化更新。两版各提交 12 次，均救回两局、回退三局。补测相对结果版的最后一个选择后确认 39605 保住原胜局。两版均未晋级。 [训练及模型身份](../../../../../.tmp_v1775_state3_retained_outcome_pilot_20261202/verification.json) · [最后一个选择的原生对照](../../../../../.tmp_v1776_state3_retained_choice_probe_20261202/verification.json)

另用 121 个实际在线时机拟合只根据当前状态预测 Phi 是否会败的模型，完成 1,200 次真实优化更新。整颗种子留出 Brier 分数约为 0.35。以预测败局概率作门槛，首次介入从 12 次减少到 9 次，两版仍各救回两局、丢掉三局。这项预测未改善回退。 [原 Phi 败局预测](../../../../../.tmp_v1777_state3_reference_loss_veto_20261202/verification.json)

## 补齐更多起点的动作覆盖

从四个原胜局和五个原败局的九个训练起点各执行 18 种固定移动及原 Phi 对照。采集前固定种子和在线时钟，每条分支走到实际终局并独立原生重放。171 条完整原生后缀、3,415,567 次控制全部复核。共有 52 个救回动作和 25 个回退动作，342 份私有配置静音。 [完整遍历](../../../../../.tmp_v1773_state3_balanced_movement_sweep_20261202/verification.json)

| 训练种子 | 状态 3 决策数 | Phi 通关 | 18 种移动通关数 |
| --- | ---: | --- | ---: |
| 38610 | 85 | 是 | 16 |
| 39602 | 85 | 是 | 6 |
| 39607 | 105 | 否 | 13 |
| 39609 | 105 | 是 | 7 |
| 39610 | 85 | 否 | 16 |
| 39612 | 85 | 否 | 12 |
| 39613 | 115 | 是 | 18 |
| 39614 | 85 | 否 | 9 |
| 39615 | 105 | 否 | 2 |

动作表训练加入 133 条新实测标签，两个对照共享 558 条终局及资源标签、91 个起点、41 颗训练种子。训练表 SHA-256 `6a60fa411504e41ffaee341494bc10fc241c4605e527c25032b09903fba67d51`。两轮各 3,200 次实际更新。冻结阈值下原未测的 13 个动作全部执行配对实测，26 条独立原生重放、529,759 次实际控制，新增两个回退，零救回。

| 训练设置与策略 | 首次介入数 | 救回原败局 | 丢掉原胜局 |
| --- | ---: | ---: | ---: |
| 普通损失，相对结果 | 14 | 1 | 4 |
| 普通损失，带资源门槛 | 12 | 1 | 3 |
| 加重回退损失，相对结果 | 11 | 1 | 4 |
| 加重回退损失，带资源门槛 | 10 | 1 | 4 |

四版所有首次介入都有终局证据，均未晋级。按邻近种子的已知结果再筛选，两版带资源门槛的候选均为八次介入，已知一救一退，另有五个替代选择未实测。该筛选仍有已知回退。本轮已完成 10,800 次实际优化更新。 [普通损失训练](../../../../../.tmp_v1778_state3_balanced_movement_fit_20261202/verification.json) · [加重损失训练](../../../../../.tmp_v1779_state3_balanced_retained_fit_20261202/verification.json) · [普通损失的近邻复算](../../../../../.tmp_v1780_state3_balanced_neighbor_evidence_20261202/verification.json) · [加重损失的近邻复算](../../../../../.tmp_v1781_state3_retained_neighbor_evidence_20261202/verification.json) · [首次动作完整终局](../../../../../.tmp_v1785_state3_balanced_measured_choices_20261202/verification.json)

## 实际变化后的第二次介入

对 38610、39602、39615 三条已验证的首次介入败局，从自然开局按真实输入恢复到下一处可观测时机，再比较沿用 Phi 加 18 种固定移动。57 条完整原生后缀、966,750 次实际控制通过独立重放。三个起点依次有 6、5、3 个动作能救回。 [二次介入分支](../../../../../.tmp_v1784_state3_second_movement_endings_20261202/verification.json)

冻结相同规则在时钟 85、105 各执行一次选项 17，四个训练专用自然开局共执行八次介入，全部独立复核，通关 1/4，与纯 Phi 相同。39602 的整局 64,032 次控制和实际观测可与配对树的同一分支逐项对应，最终状态和结局相同。改动后另验证历史只允许一次介入的策略，66,368 次旧控制与原生状态全部一致。 [两次固定移动的在线结果](../../../../../.tmp_v1788_state3_two_clock_runtime_20261202/verification.json) · [自然开局与分支逐项对照](../../../../../.tmp_v1791_state3_second_path_equivalence_20261202/verification.json) · [旧策略回归重放](../../../../../.tmp_v1787_state3_legacy_default_replay_20261202/verification.json)

## 复现命令

```powershell
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1754_state3_movement_sweep.py --expanded-coverage --cohorts .tmp_v1682_fresh_late_training_cohort_20261202 .tmp_v1699_additional_6b_training_roots_20261202 .tmp_v1764_stage5_additional_training_roots_20261202 --protection .tmp_v1769_state3_expanded_relative_fit_20261202 --out .tmp_v1773_state3_balanced_movement_sweep_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1774_state3_neighbor_evidence.py --fit .tmp_v1769_state3_expanded_relative_fit_20261202 --native .tmp_v1754_state3_movement_sweep_20261202 .tmp_v1756_state3_initial_oof_probes_20261202 .tmp_v1759_state3_deployed_margin_probes_20261202 .tmp_v1763_state3_supported_choice_probes_20261202 .tmp_v1766_state3_new_training_capture_20261202 .tmp_v1767_state3_last_supported_choice_20261202 .tmp_v1770_state3_expanded_first_choice_probes_20261202 --out .tmp_v1774_state3_neighbor_evidence_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1761_state3_relative_resources_fit.py --parent-fit .tmp_v1769_state3_expanded_relative_fit_20261202 --probes .tmp_v1770_state3_expanded_first_choice_probes_20261202 --support-penalty .25 --regression-weight 2 --out .tmp_v1775_state3_retained_outcome_pilot_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1756_state3_out_of_fold_probe.py --fit .tmp_v1775_state3_retained_outcome_pilot_20261202 --cohorts .tmp_v1682_fresh_late_training_cohort_20261202 .tmp_v1699_additional_6b_training_roots_20261202 .tmp_v1764_stage5_additional_training_roots_20261202 --deployed-margin --all-first-choices --out .tmp_v1776_state3_retained_choice_probe_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1777_state3_reference_loss_veto.py --fit .tmp_v1775_state3_retained_outcome_pilot_20261202 --native .tmp_v1754_state3_movement_sweep_20261202 .tmp_v1756_state3_initial_oof_probes_20261202 .tmp_v1759_state3_deployed_margin_probes_20261202 .tmp_v1763_state3_supported_choice_probes_20261202 .tmp_v1766_state3_new_training_capture_20261202 .tmp_v1767_state3_last_supported_choice_20261202 .tmp_v1770_state3_expanded_first_choice_probes_20261202 --out .tmp_v1777_state3_reference_loss_veto_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1761_state3_relative_resources_fit.py --parent-fit .tmp_v1775_state3_retained_outcome_pilot_20261202 --probes .tmp_v1776_state3_retained_choice_probe_20261202 --sweep .tmp_v1773_state3_balanced_movement_sweep_20261202 --support-penalty .25 --out .tmp_v1778_state3_balanced_movement_fit_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1761_state3_relative_resources_fit.py --parent-fit .tmp_v1775_state3_retained_outcome_pilot_20261202 --probes .tmp_v1776_state3_retained_choice_probe_20261202 --sweep .tmp_v1773_state3_balanced_movement_sweep_20261202 --support-penalty .25 --regression-weight 2 --out .tmp_v1779_state3_balanced_retained_fit_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1784_state3_second_movement_endings.py --sweep .tmp_v1773_state3_balanced_movement_sweep_20261202 --out .tmp_v1784_state3_second_movement_endings_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1786_state3_two_clock_controller.py --fit .tmp_v1778_state3_balanced_movement_fit_20261202 --paired .tmp_v1784_state3_second_movement_endings_20261202 --out .tmp_v1786_state3_two_clock_controller_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1744_stage5_state3_runtime_audit.py --fit .tmp_v1786_state3_two_clock_controller_20261202 --cohort .tmp_v1764_stage5_additional_training_roots_20261202 --arm two_moves --seeds 39602 39607 39610 39615 --out .tmp_v1788_state3_two_clock_runtime_20261202
```
