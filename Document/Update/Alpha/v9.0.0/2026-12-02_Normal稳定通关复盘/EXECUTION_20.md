# 第 5 关介入时机与实际终局训练

第一期目标仍是同一冻结策略从自然开局完成整个 Normal。正式开发至少 **30/32**，历史已审计最好 **26/32**。开发通过后再验收两批全新种子，合计 **61/64**、每批至少 **30/32**，另做两条完整绘制参考对照。

## 找到一个旧学生无法介入的时刻

38906 的教师首次改变物理控制之前，学生和原 Phi 仍有相同的状态与输入前缀。教师在第 5 关决策 45063 已提交固定移动，下一决策才出现物理动作分歧。这时模拟器记录玩家原生状态 3，原学生的作用范围只允许第 5 关玩家状态 0。以原 Phi 的真实前缀恢复决策 45063，仅替换最初 8 帧，再交回完全相同的 Phi。动态 Phi 继续输入失败，固定教师动作通关。两条完整后缀独立原生重放，核对 31,122 次实际输入。原学生在该窗口结束后才获得下一次可介入机会。 [38906 原生对照](../../../../../.tmp_v1732_stage5_timed_endings_20261202/state3/verification.json)

## 学生实际选项边界的新终局

从七个训练专用种子选取第 5 关的真实在线决策边界，复测 133 条原生短分支，独立短重放 15 条。新测 36 条完整后缀，全部独立原生重放，核对 576,592 次实际控制。固定 8 帧初始选项后均由同一冻结学生续打。五条分支将原学生败局改为通关，八条分支丢掉原学生胜局。231 份私有配置的静音字段均为零，计数包含状态 3 对照的配置。

38906 首个进入原学生作用范围的决策是 45078。该点测试的五种初始选项全部失败。38909 在教师的首个物理分歧处有两种可通关选项，38911 在前一个实际边界测得一种。38912 的两个通关选项包含动态沿用 Phi，提示此时继续让学生使用固定动作也可能有害。 [七个起点的完整证据](../../../../../.tmp_v1732_stage5_timed_endings_20261202/verification.json)

## 匹配终局的两版训练

合并此前四个学生访问点和新增七个点，得到 48 条完整终局标签与 34 对同点胜负选项。11 个起点中的七个存在实际胜负差异。训练保持 Phi 参数冻结，两版都使用 190 条教师数据、84 条实测 8 帧标签及 1,283 个原 Phi 胜局锚点。保留约束版另监督 29 个实际出现在冻结学生胜局里的选项，并扩大原 Phi 胜局约束。

每版实际 4,000 次更新，包含四个整种子留出和一次全量拟合，合计 **8,000 步**。留出时连同该种子其他训练标签一并排除。四个留出种子共有五个可区分胜负的起点，两版在已测选项内均未选中通关动作。冻结权重仍进入预先锁定的 12 个种子整局对照。39300–39311 永远排除于梯度和最终分配。 [训练证明与冻结身份](../../../../../.tmp_v1733_stage5_matched_terminal_fit_20261202/verification.json)

## 12 个全新种子的整局筛选

| 冻结策略 | 完整 Normal | 救回 Phi 败局 | 丢掉 Phi 胜局 | 第 5 关介入次数 |
| --- | --- | --- | --- | --- |
| Phi | 7/12 | 0 | 0 | 0 |
| 终局排序 | 4/12 | 0 | 39303、39310、39311 | 199 |
| 胜局保留约束 | 6/12 | 0 | 39303 | 122 |

三版合计 36 局经过动作审计，核对 2,290,604 次控制、479,604 次 6B 原 Phi 控制和 10 条完整原生重放。46 份私有配置的静音字段均为零。两版均未通过预先规定的至少一局救回、零回退门槛。正式最好仍为 **26/32**，最终注册表保持原样。

首次筛选在比较种子清单时，内存元组和 JSON 列表类型不同，启动校验退出。修正后使用原来锁定的 Phi 轨迹与同一对权重，初次尝试未启动候选对局。 [启动故障](../../../../../.tmp_v1735_stage5_matched_terminal_screen_20261202/execution_failure.json) [整组逐局证据](../../../../../.tmp_v1737_stage5_matched_terminal_screen_20261202/verification.json)

## 扩展玩家状态 3 的原生对照

使用八个另外的训练专用种子，各从第 5 关第一个较长的状态 3 窗口靠近末端选一个点，复测动态 Phi、固定当下 Phi 动作、当前几何评分移动及先前教师使用过的移动。所有固定动作只执行 8 帧，随后均由同一原 Phi 接管。32 条完整后缀核对 648,095 次实际控制及 64 份私有静音配置。

38909 的三个替代动作都救回 Phi 败局，38912 只有几何评分移动救回。38900 的固定当下动作和先前教师移动使原胜局失败，几何评分移动保持通关。这个对照参考了已记录的窗口末端，单独作为训练数据，后续须用当前和过去的状态设计在线触发。 [八个额外原生对照](../../../../../.tmp_v1736_stage5_state3_endings_20261202/verification.json)

合并 38906 的直接证据后，封存九个起点的 **34 条独立重放终局标签**，其中四个起点有胜负差异。原生输入使用当前 522 维及 54 维零填充。对比只依赖已观察状态的触发时钟，九个起点中四个与首次达到连续 115 次两帧决策的位置一致。其余五个用同一可实时计数的触发点另行补测。 [封存标签与时钟覆盖](../../../../../.tmp_v1738_stage5_state3_targets_20261202/verification.json)

五个补测起点的 20 条完整后缀全部独立原生重放，共核对 475,163 次实际控制。固定在 115 次决策介入没有救回这五个样本中的败局，38903 的几何评分移动使原胜局失败。38909 提供了直接的时机对照。原 Phi 在两个时刻的基准均失败，同样的物理输入 2、38、58 各固定 8 帧，在 105 次决策时全部通关，在晚 20 帧的 115 次决策时全部失败。下一版时机头需同时使用当前状态和观察时钟。 [五个对齐时刻的原生证据](../../../../../.tmp_v1739_stage5_causal_age_endings_20261202/verification.json)

最终封存数据包含九颗训练种子、14 个实际起点、54 条原生终局标签。九个种子的第一个可计数 115 次决策触发点均已有测量，五个补测保留原时刻的对照。拟合和留出按整颗种子分离。 [合并后的可训练标签](../../../../../.tmp_v1740_stage5_state3_aligned_targets_20261202/verification.json)

## 复算命令

```powershell
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1732_stage5_timed_endings.py --student .tmp_v1730_stage5_student_training_paths_20261202 --previous .tmp_v1731_stage5_student_actual_branches_20261202 --fit .tmp_v1723_stage5_handoff_fit_20261202 --cohort .tmp_v1699_additional_6b_training_roots_20261202 --teacher .tmp_v1721_verified_stage5_handoff_labels_20261202 --out .tmp_v1732_stage5_timed_endings_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1733_stage5_matched_terminal_fit.py --parent .tmp_v1723_stage5_handoff_fit_20261202 --initial .tmp_v1623_early_resource_forecast_ablation_20261202 --student .tmp_v1730_stage5_student_training_paths_20261202 --labels .tmp_v1721_verified_stage5_handoff_labels_20261202 .tmp_v1727_expanded_stage5_verified_labels_20261202 --durations .tmp_v1722_stage5_native_action_duration_20261202 .tmp_v1728_expanded_stage5_native_duration_20261202 --branches .tmp_v1731_stage5_student_actual_branches_20261202 .tmp_v1732_stage5_timed_endings_20261202 --out .tmp_v1733_stage5_matched_terminal_fit_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1734_stage5_terminal_screen.py --parent-fit .tmp_v1723_stage5_handoff_fit_20261202 --out .tmp_v1734_stage5_phi_screen_reference_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1734_stage5_terminal_screen.py --parent-fit .tmp_v1723_stage5_handoff_fit_20261202 --fit .tmp_v1733_stage5_matched_terminal_fit_20261202 --phi .tmp_v1734_stage5_phi_screen_reference_20261202 --out .tmp_v1737_stage5_matched_terminal_screen_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1736_stage5_state3_endings.py --cohort .tmp_v1699_additional_6b_training_roots_20261202 --fit .tmp_v1723_stage5_handoff_fit_20261202 --out .tmp_v1736_stage5_state3_endings_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1738_stage5_state3_targets.py --first .tmp_v1732_stage5_timed_endings_20261202/state3 --more .tmp_v1736_stage5_state3_endings_20261202 --fit .tmp_v1723_stage5_handoff_fit_20261202 --out .tmp_v1738_stage5_state3_targets_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1736_stage5_state3_endings.py --causal-age 115 --cohort .tmp_v1699_additional_6b_training_roots_20261202 --fit .tmp_v1723_stage5_handoff_fit_20261202 --out .tmp_v1739_stage5_causal_age_endings_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1738_stage5_state3_targets.py --first .tmp_v1732_stage5_timed_endings_20261202/state3 --more .tmp_v1736_stage5_state3_endings_20261202 --causal .tmp_v1739_stage5_causal_age_endings_20261202 --fit .tmp_v1723_stage5_handoff_fit_20261202 --out .tmp_v1740_stage5_state3_aligned_targets_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -m pytest -p no:cacheprovider --basetemp .tmp_v1733_pytest_run -q tests/test_stability_panels.py tests/test_v912_normal_campaign.py
```
