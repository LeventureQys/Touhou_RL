# 第 5 关玩家状态 3 的在线时机策略

阶段目标保持完整 Normal，要求同一冻结策略以自然资源从第一关开始，无续关通过 1 → 2 → 3 → 4B → 5 → 6B。正式开发门为 **30/32**，历史已审计最好 **26/32**。通过后再用两批全新种子验收，总计至少 **61/64**，每批至少 **30/32**，并核对两条完整绘制参考。

## 在线解码与原生重放

新增策略在第 5 关玩家原生状态 3、零 Bomb 时用实际观测的连续时间计数。首次观察到该状态记为零，每两个实际游戏帧检查一次。在计数 85、105、115 的首次机会调用策略。每局只允许执行一次固定移动，最多 8 帧，离开该状态立即撤销。介入时沿用原 Phi 在起始帧的射击开关，其他关卡全程由原 Phi 控制。状态和时钟可由完整原生回放独立重建。

使用上一轮封存的 54 条终局标签训练初版两臂，实际 **5,600 次参数更新**。两臂的观测及动作集合相同，一版向评分头提供已经过的时长，两版都由同一在线时钟调度。初版时长策略在四个训练专用开局各执行一次介入，四次都发生在计数 85。四局完整独立重放，核验 246,256 次实际动作。Phi 原来一局通关，初版时长策略通关两局，救回 38909 并保住 38900。 [初版训练](../../../../../.tmp_v1743_stage5_state3_initial_fit_20261202/verification.json) [在线执行与原生重放](../../../../../.tmp_v1744_stage5_state3_runtime_audit_20261202/verification.json)

独立使用当前校验器重放原有 37 选项的胜局 39300。65,312 次控制逐项复现，原生终局与原记录逐项一致。 [历史冻结策略兼容复算](../../../../../.tmp_v1746_state3_legacy_replay_20261202/verification.json)

## 补齐真实触发时刻的终局监督

在四个初版在线诊断种子上补测六个早期时机，共 23 条完整后缀，全部独立重放，核对 403,568 次实际控制。38906 在计数 85、105 尝试过的动作均未通关。38909 在计数 85 只有几何评分移动通关，和初版在线执行匹配。38912 在计数 85 的所有动作均失败，计数 105 有两个可通关选项。 [四个诊断种子的实测终局](../../../../../.tmp_v1745_stage5_state3_anchor_clocks_20261202/verification.json)

固定时长动作只有在整个 8 帧都满足在线动作作用范围时才提供监督。校准使用每个训练种子实际到达的时钟机会，按物理输入顺序只计算首次介入。没有通过原生终局实测的首选计为未知。后续多个时刻的成功不能替代早期已经选定的动作结局。

另在 16 个训练专用自然开局补测 31 个时机，共完成 123 条独立原生重放，核对 2,388,977 次实际控制和 246 份静音配置。实际分支包含 5 个救回、12 个回退。每个开局预设一个较早的时机，并在原轨迹实际到达时补测 115。当原轨迹未达到窗口时不会生成标签。 [多起点完整终局记录](../../../../../.tmp_v1741_stage5_state3_capture_20261202/verification.json)

## 扩充后重新训练

合并后实际使用 25 颗训练种子的 51 个起点、200 条原生终局标签。留出划分以整颗种子为单位。首次介入校准对照 73 个实际在线时机及 222 条已知选项结局，其中包括动态 Phi。两臂再完成 **5,600 次真实更新**，并导出冻结模型。在按首次介入评估的训练侧留出中，两臂各档阈值都未录得实测救回，最终选中 0.70 的分差阈值，两臂训练侧留出均选择沿用 Phi。 [扩充数据的训练结果](../../../../../.tmp_v1747_stage5_state3_full_fit_20261202/verification.json)

同 25 个训练开局中，Phi 自然通关 15 局。原败局中有七个种子至少存在一个已实测的救回时机，原胜局中有九个种子至少存在一个回退时机。这是已实测选项的逐种子可达性。 [真实终局可达性](../../../../../.tmp_v1752_state3_measured_clock_support_20261202/verification.json)

随后又完成 **2,800 次实际更新**，加入允许继续等待的终局训练目标。八个较早起点在保持原 Phi 到后续时机时存在实际可通关动作，训练将这些证据编码成等待选项。该版本在训练侧整种子留出同样未录得救回。 [等待终局拟合](../../../../../.tmp_v1750_stage5_state3_wait_fit_20261202/verification.json)

等待版在与初版相同的四个训练专用开局执行完整诊断。四局均选择沿用 Phi，通关 1/4，初版为 2/4。四条实际轨迹分别完成独立原生重放。 [等待版在线诊断](../../../../../.tmp_v1751_stage5_state3_wait_runtime_20261202/verification.json)

## 12 个全新种子的完整筛选

两个扩充版各完成 12 个自然开局，Phi 和两个候选均为 **9/12**。两版各查询时钟 36 次，每次都选择沿用 Phi。三版合计 36 局，审计 2,315,712 次实际控制、514,524 次 6B 原 Phi 控制及三条完整原生重放。39 份私有配置的静音字段均为零。另逐局对比候选和 Phi 的完整 576 维观测、掩码、控制、帧数及原生终局，24 局的 1,543,808 次候选控制完全一致。 [完整轨迹逐项对照](../../../../../.tmp_v1753_state3_full_pair_audit_20261202/verification.json)

两个候选均未晋级。当前正式开发最好仍为 26/32，最终种子未新增分配。39400–39411 永久排除于梯度和新最终分配。下一轮在同点实测终局上补充可在线观测的关卡进度与危险变化，重点检验训练侧留出的首次介入能否命中已知救回。 [新种子的全部结果](../../../../../.tmp_v1748_stage5_state3_screen_20261202/verification.json)

## 复算命令

```powershell
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1741_stage5_state3_capture.py --cohorts .tmp_v1682_fresh_late_training_cohort_20261202 .tmp_v1699_additional_6b_training_roots_20261202 --protection .tmp_v1733_stage5_matched_terminal_fit_20261202 --out .tmp_v1741_stage5_state3_capture_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1734_stage5_terminal_screen.py --state3-screen --parent-fit .tmp_v1733_stage5_matched_terminal_fit_20261202 --out .tmp_v1742_stage5_state3_phi_reference_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1743_stage5_state3_fit.py --base .tmp_v1740_stage5_state3_aligned_targets_20261202 --protection .tmp_v1733_stage5_matched_terminal_fit_20261202 --out .tmp_v1743_stage5_state3_initial_fit_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1744_stage5_state3_runtime_audit.py --fit .tmp_v1743_stage5_state3_initial_fit_20261202 --cohort .tmp_v1699_additional_6b_training_roots_20261202 --out .tmp_v1744_stage5_state3_runtime_audit_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1741_stage5_state3_capture.py --anchor-clocks --cohorts .tmp_v1682_fresh_late_training_cohort_20261202 .tmp_v1699_additional_6b_training_roots_20261202 --protection .tmp_v1733_stage5_matched_terminal_fit_20261202 --out .tmp_v1745_stage5_state3_anchor_clocks_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1349_temporal_option_audit.py --source .tmp_v1737_stage5_matched_terminal_screen_20261202/retained/campaign-39300 --checkpoint .tmp_v1733_stage5_matched_terminal_fit_20261202/retained.ts --out .tmp_v1746_state3_legacy_replay_20261202 --replay
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1743_stage5_state3_fit.py --base .tmp_v1740_stage5_state3_aligned_targets_20261202 --protection .tmp_v1733_stage5_matched_terminal_fit_20261202 --capture .tmp_v1741_stage5_state3_capture_20261202 .tmp_v1745_stage5_state3_anchor_clocks_20261202 --cohorts .tmp_v1682_fresh_late_training_cohort_20261202 .tmp_v1699_additional_6b_training_roots_20261202 --out .tmp_v1747_stage5_state3_full_fit_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1734_stage5_terminal_screen.py --state3-screen --parent-fit .tmp_v1733_stage5_matched_terminal_fit_20261202 --fit .tmp_v1747_stage5_state3_full_fit_20261202 --phi .tmp_v1742_stage5_state3_phi_reference_20261202 --out .tmp_v1748_stage5_state3_screen_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1743_stage5_state3_fit.py --wait-aware --base .tmp_v1740_stage5_state3_aligned_targets_20261202 --protection .tmp_v1733_stage5_matched_terminal_fit_20261202 --capture .tmp_v1741_stage5_state3_capture_20261202 .tmp_v1745_stage5_state3_anchor_clocks_20261202 --cohorts .tmp_v1682_fresh_late_training_cohort_20261202 .tmp_v1699_additional_6b_training_roots_20261202 --out .tmp_v1750_stage5_state3_wait_fit_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1744_stage5_state3_runtime_audit.py --fit .tmp_v1750_stage5_state3_wait_fit_20261202 --cohort .tmp_v1699_additional_6b_training_roots_20261202 --out .tmp_v1751_stage5_state3_wait_runtime_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -m pytest -p no:cacheprovider --basetemp .tmp_v1743_pytest_run -q tests/test_stability_panels.py tests/test_v912_normal_campaign.py
```
