# 第 5 关动作覆盖与实时进度训练

2026-12-02，本机 WSL 使用既有的无渲染 `th08-sim`。正式开发最好仍为 Phi 的 **26/32**，资格线为 **30/32**。状态 3 是模拟器报告的玩家状态。本轮比较固定移动 8 帧再交回同一 Phi 的完整 Normal 结局。

## 原生动作覆盖

从四个只用于训练的自然开局前缀恢复真实状态。每个起点分别沿用 Phi 或固定执行 18 种移动之一，保持首动作的射击与 Bomb 位。76 条后缀独立重放，逐项核对 1,344,318 次实际控制及原生结局，152 份采集和重放配置均静音。 [动作遍历证据](../../../../../.tmp_v1754_state3_movement_sweep_20261202/verification.json)

| 训练种子 | 状态 3 已观测决策数 | Phi 通关 | 18 种固定移动通关数 |
| --- | ---: | --- | ---: |
| 38602 | 85 | 是 | 13 |
| 38605 | 105 | 否 | 0 |
| 38906 | 85 | 否 | 8 |
| 38911 | 115 | 否 | 0 |

38906 的八个可救回动作集中在该起点。38602 有五个动作会丢掉原胜局。各起点的选择价值根据完整 Ending 和原生通关标志核验。

## 两轮训练与在线核验

两版都学习逐动作的终局概率、同起点的动作排序，以及进入 6B 时的生命和 Bomb。时序版还接收实际进入第 5 关后的决策数、当前 Boss 脚本时钟及最近八次决策的玩家位置和危险预测变化。评估按整颗种子留出，动作选择遵循在线 85、105、115 时钟的首次提交。

| 训练 | 起点与种子 | 终局及资源标签 | 实际优化更新 | 观测版 SHA-256 | 时序版 SHA-256 |
| --- | --- | ---: | ---: | --- | --- |
| 初版 | 51 个，25 颗 | 各 200 | 6,400 | `fac751b693e6056195fc53cd23628a64e56dcd24639d6cbbf95cb341ab169d73` | `7709a2248b1d06000dd36f39941918a6030ba36587465a2fdbf0b3de8491fce0` |
| 补足四个起点动作后 | 51 个，25 颗 | 各 260 | 6,400 | `a28fdac7e4f96a796ee931edd42f09ea9935399bd563092dc7d474e84a9ad116` | `9e4c0843e21d86eed80b600d96dfcd134a4e4982b35c6142454883dd425b5b1b` |

初版冻结时序策略从四个训练种子自然开局完成四局，通关 1/4，与同组 Phi 相同。九次查询共提交两次，改变了八次控制。独立检查从保存的 576 维观测重建计时和历史输入，重新计算实际动作，并原生重放全部 243,452 次控制。 [初版训练](../../../../../.tmp_v1755_state3_context_initial_fit_20261202/verification.json) · [实时运行审计](../../../../../.tmp_v1757_state3_context_runtime_20261202/verification.json) · [扩充训练](../../../../../.tmp_v1758_state3_context_expanded_fit_20261202/verification.json)

## 留出预测的首次动作实测

记录预测及阈值后，模拟器对 14 个原先缺少标签的选择逐一执行实际动作和配对 Phi。共 28 次独立完整后缀重放、461,067 次实际控制，确认三个会扭转原败局的动作与一个会丢掉原胜局的动作。同一败局的两个救回动作分别计入动作数。

| 已固定阈值下的模型 | 首次动作数 | 补实测后未知 | 救回原败局 | 丢掉原胜局 |
| --- | ---: | ---: | ---: | ---: |
| 初版观测 | 7 | 3 | 0 | 1 |
| 初版时序 | 7 | 2 | 0 | 1 |
| 扩充观测 | 5 | 0 | 1 | 1 |
| 扩充时序 | 5 | 0 | 1 | 1 |

扩充观测和扩充时序各在 38609 选中一种救回动作，在 38610 选中同一回退动作。该回退的 6B 入场资源由两命三 Bomb 变为两命两 Bomb。两个版本在同批整颗种子留出均与 Phi 持平，均未晋级。39500–39511 锁定为以后独立筛选使用，永久排除于梯度和最终分配。 [第一批预测实测](../../../../../.tmp_v1756_state3_initial_oof_probes_20261202/verification.json) · [扩充版阈值实测](../../../../../.tmp_v1759_state3_deployed_margin_probes_20261202/verification.json) · [重新计数](../../../../../.tmp_v1760_state3_measured_first_choices_20261202/verification.json)

训练侧 209 个已测移动中有 21 个会救回原败局，其中 20 个在进入 6B 时至少增加一项资源。另有 19 个会丢掉原胜局，显示生命与 Bomb 的取舍仍须用真实结局核验。

## 相对资源与动作覆盖约束

加入上述 14 个已复核动作和四个额外自然决策点的 Phi 标签。数据共 55 个起点、25 颗种子、278 条终局及资源标签。训练目标改为预测同一点相对 Phi 的通关差、生命差和 Bomb 差。一种导出策略增加入场资源门槛。另做同数据、同折的训练对照，给未实测动作的高分增加惩罚。两轮各完成 3,200 次更新。

| 优化目标 | 首次动作数 | 测试前未知 | 已知救回 | 已知回退 |
| --- | ---: | ---: | ---: | ---: |
| 相对结果 | 22 | 16 | 2 | 1 |
| 相对结果与资源门槛 | 21 | 15 | 2 | 1 |
| 未实测动作惩罚 | 11 | 7 | 1 | 1 |
| 未实测动作惩罚与资源门槛 | 11 | 7 | 1 | 1 |

四个冻结候选均未取得独立筛选资格。同一数据与阈值选择口径下，训练惩罚减少了较高分的未验证提案，已知原胜局仍有回退。 [相对资源训练](../../../../../.tmp_v1761_state3_relative_resource_fit_20261202/verification.json) · [加入动作覆盖惩罚](../../../../../.tmp_v1762_state3_relative_supported_fit_20261202/verification.json)

继续实际测试两个动作覆盖惩罚策略提出的八个未验证选择，得到 16 条独立原生重放、278,565 次实际控制。两个策略的首次选择全部实测，各救回两局、回退一局，仍未晋级。最后补测的 38913 保住原胜局。 [原生补测](../../../../../.tmp_v1763_state3_supported_choice_probes_20261202/verification.json) · [最后一次补测](../../../../../.tmp_v1767_state3_last_supported_choice_20261202/verification.json) · [完整复算](../../../../../.tmp_v1768_state3_supported_choices_complete_20261202/verification.json)

额外的 39600–39615 为训练专用自然开局，全部 16 局完成，原 Phi 通关 11/16。全部 1,016,148 次控制通过独立模型复算，首尾两条另做完整原生重放。16 局都进入 6B，18 份配置全部静音。这批种子排除于最终分配。 [额外训练队列](../../../../../.tmp_v1764_stage5_additional_training_roots_20261202/verification.json)

在这 16 局的 32 个状态 3 起点各对照沿用 Phi 和三个固定移动，共 128 条独立完整后缀、2,367,388 次实际控制。五个原败局各至少有一种已实测的救回动作，合计 17 个救回和 10 个回退动作。采集及复核的 256 份私有配置均静音。 [新增动作分支](../../../../../.tmp_v1766_state3_new_training_capture_20261202/verification.json)

将新增动作分支和八个旧队列补测动作并入数据，完成 3,200 次实际更新。覆盖 41 颗训练种子、89 个起点和 416 条终局及资源标签。数据 SHA-256 为 `db8fec01a6fef2e5c2326a5652bfa4b338e93e0a841e89171ed11569d0b425ce`。相对结果和带资源门槛版本的模型 SHA-256 分别为 `bc806ca9d40943dbff312b2e82a19e8ed8623ea6a3a9065f9a8fde4abe55b257`、`02cbf519dcb43a19d53fba48990ade8149c72cc34228961c5d8fcbfcb05f6abc`。补测前，两个阈值冻结的模型各首次提交 16 次，已知救回两局、丢掉两局，另有七个选择需实测。 [扩充相对结果训练](../../../../../.tmp_v1769_state3_expanded_relative_fit_20261202/verification.json)

最后七个首选动作完成独立原生对照，14 条完整后缀、258,480 次实际控制。两版均救回两局、丢掉三局，16 次首选全部实测，其中有八次选中相同的移动选项 17。带资源门槛的整个冻结模型还在四个训练开局运行并独立重放，12 次查询均沿用 Phi，两者同为 1/4，核对 244,750 次控制。本轮累计 22,400 次实际优化更新，最佳正式开发仍为 26/32。 [原生补测](../../../../../.tmp_v1770_state3_expanded_first_choice_probes_20261202/verification.json) · [首选全部实测](../../../../../.tmp_v1772_state3_expanded_choices_complete_20261202/verification.json) · [冻结模型运行](../../../../../.tmp_v1771_state3_expanded_runtime_audit_20261202/verification.json)

## 复现命令

以下命令各自使用新的产物路径。重新运行时需要为 `--out` 指定新目录，并对应更新后续输入路径。

```powershell
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1754_state3_movement_sweep.py --cohorts .tmp_v1682_fresh_late_training_cohort_20261202 .tmp_v1699_additional_6b_training_roots_20261202 --protection .tmp_v1747_stage5_state3_full_fit_20261202 --out .tmp_v1754_state3_movement_sweep_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1755_state3_context_fit.py --base .tmp_v1747_stage5_state3_full_fit_20261202 --cohorts .tmp_v1682_fresh_late_training_cohort_20261202 .tmp_v1699_additional_6b_training_roots_20261202 --out .tmp_v1755_state3_context_initial_fit_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1756_state3_out_of_fold_probe.py --fit .tmp_v1755_state3_context_initial_fit_20261202 --cohorts .tmp_v1682_fresh_late_training_cohort_20261202 .tmp_v1699_additional_6b_training_roots_20261202 --out .tmp_v1756_state3_initial_oof_probes_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1744_stage5_state3_runtime_audit.py --fit .tmp_v1755_state3_context_initial_fit_20261202 --cohort .tmp_v1699_additional_6b_training_roots_20261202 --out .tmp_v1757_state3_context_runtime_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1755_state3_context_fit.py --base .tmp_v1747_stage5_state3_full_fit_20261202 --cohorts .tmp_v1682_fresh_late_training_cohort_20261202 .tmp_v1699_additional_6b_training_roots_20261202 --sweep .tmp_v1754_state3_movement_sweep_20261202 --out .tmp_v1758_state3_context_expanded_fit_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1756_state3_out_of_fold_probe.py --fit .tmp_v1758_state3_context_expanded_fit_20261202 --cohorts .tmp_v1682_fresh_late_training_cohort_20261202 .tmp_v1699_additional_6b_training_roots_20261202 --deployed-margin --exclude-plan .tmp_v1756_state3_initial_oof_probes_20261202/plan.json --out .tmp_v1759_state3_deployed_margin_probes_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1760_state3_measured_first_choice_audit.py --fits .tmp_v1755_state3_context_initial_fit_20261202 .tmp_v1758_state3_context_expanded_fit_20261202 --native .tmp_v1754_state3_movement_sweep_20261202 .tmp_v1756_state3_initial_oof_probes_20261202 .tmp_v1759_state3_deployed_margin_probes_20261202 --out .tmp_v1760_state3_measured_first_choices_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1761_state3_relative_resources_fit.py --parent-fit .tmp_v1758_state3_context_expanded_fit_20261202 --probes .tmp_v1756_state3_initial_oof_probes_20261202 .tmp_v1759_state3_deployed_margin_probes_20261202 --out .tmp_v1761_state3_relative_resource_fit_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1761_state3_relative_resources_fit.py --parent-fit .tmp_v1758_state3_context_expanded_fit_20261202 --probes .tmp_v1756_state3_initial_oof_probes_20261202 .tmp_v1759_state3_deployed_margin_probes_20261202 --support-penalty .25 --out .tmp_v1762_state3_relative_supported_fit_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1756_state3_out_of_fold_probe.py --fit .tmp_v1762_state3_relative_supported_fit_20261202 --cohorts .tmp_v1682_fresh_late_training_cohort_20261202 .tmp_v1699_additional_6b_training_roots_20261202 --deployed-margin --out .tmp_v1763_state3_supported_choice_probes_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1682_fresh_late_training_cohort.py --state3-training --protection .tmp_v1762_state3_relative_supported_fit_20261202 --out .tmp_v1764_stage5_additional_training_roots_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1760_state3_measured_first_choice_audit.py --fits .tmp_v1761_state3_relative_resource_fit_20261202 .tmp_v1762_state3_relative_supported_fit_20261202 --native .tmp_v1754_state3_movement_sweep_20261202 .tmp_v1756_state3_initial_oof_probes_20261202 .tmp_v1759_state3_deployed_margin_probes_20261202 .tmp_v1763_state3_supported_choice_probes_20261202 --out .tmp_v1765_state3_relative_measured_choices_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1756_state3_out_of_fold_probe.py --fit .tmp_v1762_state3_relative_supported_fit_20261202 --cohorts .tmp_v1682_fresh_late_training_cohort_20261202 .tmp_v1699_additional_6b_training_roots_20261202 --deployed-margin --exclude-plan .tmp_v1763_state3_supported_choice_probes_20261202/plan.json --out .tmp_v1767_state3_last_supported_choice_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1760_state3_measured_first_choice_audit.py --fits .tmp_v1761_state3_relative_resource_fit_20261202 .tmp_v1762_state3_relative_supported_fit_20261202 --native .tmp_v1754_state3_movement_sweep_20261202 .tmp_v1756_state3_initial_oof_probes_20261202 .tmp_v1759_state3_deployed_margin_probes_20261202 .tmp_v1763_state3_supported_choice_probes_20261202 .tmp_v1767_state3_last_supported_choice_20261202 --out .tmp_v1768_state3_supported_choices_complete_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1741_stage5_state3_capture.py --expanded-cohort .tmp_v1764_stage5_additional_training_roots_20261202 --protection .tmp_v1762_state3_relative_supported_fit_20261202 --out .tmp_v1766_state3_new_training_capture_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1761_state3_relative_resources_fit.py --parent-fit .tmp_v1762_state3_relative_supported_fit_20261202 --probes .tmp_v1763_state3_supported_choice_probes_20261202 .tmp_v1767_state3_last_supported_choice_20261202 --cohort .tmp_v1764_stage5_additional_training_roots_20261202 --capture .tmp_v1766_state3_new_training_capture_20261202 --support-penalty .25 --out .tmp_v1769_state3_expanded_relative_fit_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1756_state3_out_of_fold_probe.py --fit .tmp_v1769_state3_expanded_relative_fit_20261202 --cohorts .tmp_v1682_fresh_late_training_cohort_20261202 .tmp_v1699_additional_6b_training_roots_20261202 .tmp_v1764_stage5_additional_training_roots_20261202 --deployed-margin --all-first-choices --out .tmp_v1770_state3_expanded_first_choice_probes_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1744_stage5_state3_runtime_audit.py --fit .tmp_v1769_state3_expanded_relative_fit_20261202 --cohort .tmp_v1764_stage5_additional_training_roots_20261202 --arm resource_guard --seeds 39602 39607 39610 39615 --out .tmp_v1771_state3_expanded_runtime_audit_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1760_state3_measured_first_choice_audit.py --fits .tmp_v1762_state3_relative_supported_fit_20261202 .tmp_v1769_state3_expanded_relative_fit_20261202 --native .tmp_v1754_state3_movement_sweep_20261202 .tmp_v1756_state3_initial_oof_probes_20261202 .tmp_v1759_state3_deployed_margin_probes_20261202 .tmp_v1763_state3_supported_choice_probes_20261202 .tmp_v1766_state3_new_training_capture_20261202 .tmp_v1767_state3_last_supported_choice_20261202 .tmp_v1770_state3_expanded_first_choice_probes_20261202 --out .tmp_v1772_state3_expanded_choices_complete_20261202
```
