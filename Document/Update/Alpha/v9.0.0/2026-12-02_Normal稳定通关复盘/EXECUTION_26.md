# 第 5 关配对效果模型与独立验证准备

## 已核验的结果

两种第二动作效果模型共用 107 条路径、69 颗训练种子和 686 条原生终局标签，每种实际更新 3,200 次。普通版的两个未知留出动作已通过四条独立重放补验，共核对 60,334 次控制和八份静音配置。补验后普通版与类别加权版在训练种子留出均为 23 次介入、8 次救回、2 次回退、零未知。共享效果评分版使用同一张表更新 3,200 次，留出结果选择全部沿用首次路径。 [训练记录](../../../../../.tmp_v1894_state3_wide_second_effects_fit_20261202/verification.json) · [类别加权](../../../../../.tmp_v1895_state3_wide_second_balanced_fit_20261202/verification.json) · [原生补验](../../../../../.tmp_v1897_state3_wide_second_effects_held_audit_20261202/verification.json) · [共享效果评分](../../../../../.tmp_v1899_state3_wide_shared_effects_fit_20261202/verification.json)

离线复算普通版阈值 0.995 的整颗种子留出为 7 次救回和 1 次回退，类别加权版阈值 0.992 为 8 次救回和 1 次回退。普通版进一步提高到 0.99999 后仍救回 5 次，两个已知回退均未选中。整表拟合冻结权重的分数分布另列，复算期间未改变运行中的冻结策略。 [阈值复算](../../../../../.tmp_v1903_state3_followup_score_transfer_20261202/verification.json)

较早的首动作资源约束版在 40080–40111 完成 **23/32**，与 Phi 逐局一致，实际零次介入。32 条独立完整重放核对 2,059,389 次控制。较低阈值版在同组为 **21/32**，介入三局，回退 40085 和 40089，零救回。32 局独立原生重放核对 2,052,391 次控制和 64 份静音配置。 [资源约束整局复核](../../../../../.tmp_v1880_state3_wide_resource_guard_runtime_20261202/verification.json) · [低阈值整局复核](../../../../../.tmp_v1889_state3_calibrated_wide_runtime_20261202/verification.json)

冻结第二动作模型在 38600–38615 中未参与该模型拟合的七个既有训练种子通关 **5/7**，Phi 为 **6/7**。救回 38612，回退 38601 和 38614。38601 只发生首次介入，38614 发生两次介入。七局完成独立原生重放，共 452,272 次实际控制。本组用于检查迁移表现。 [未参与拟合的既有七局](../../../../../.tmp_v1904_state3_wide_effects_unfitted_20261202/verification.json)

配对效果版在 40080–40111 通关 **28/32**，Phi 为 **23/32**。救回 40082、40086、40088、40092、40094、40109，回退 40111。32 局完整独立原生重放，共 2,079,195 次实际控制和 64 份静音配置。39940–39955 的独立参考臂已在冻结候选锁落盘后开始。 [训练侧整局复核](../../../../../.tmp_v1898_state3_wide_second_effects_full_runtime_20261202/verification.json) · [独立候选锁](../../../../../.tmp_v1900_state3_effects_transfer_locked_Phi_20261202/locked_candidate.json)

相对只执行首次动作的 20/32，第二动作救回八局、零回退，逐局核对首次介入及第二动作前完全相同的控制。既有未拟合组的 38612 在两条路径的全部 66,752 次控制及终局均一致，救回来自首次介入。38614 在相同的 47,266 次控制后执行第二动作，首次动作对照通关而候选失败。 [32 局动作归因](../../../../../.tmp_v1911_state3_wide_effects_full_causality_20261202/verification.json) · [未拟合组动作归因](../../../../../.tmp_v1915_state3_unfitted_two_action_causality_20261202/verification.json)

另三个既有训练组中，冻结配对版分别通关 15/16、15/16、7/9，Phi 为 11/16、10/16、5/9。四个训练组同一 SHA 合计 **65/73**，Phi **49/73**，救回 19 局、回退 3 局。使用这四组真实整局结果，首动作门控的普通和时序两版各完成 2,250 次实际更新，整颗训练种子留出仍都选择每局介入。 [核心训练组](../../../../../.tmp_v1901_state3_wide_effects_core_training_20261202/verification.json) · [第二训练组](../../../../../.tmp_v1902_state3_wide_effects_external_training_20261202/verification.json) · [第三训练组](../../../../../.tmp_v1905_state3_wide_effects_third_training_20261202/verification.json) · [普通门控](../../../../../.tmp_v1913_state3_joint_effect_first_gate_20261202/verification.json) · [时序门控](../../../../../.tmp_v1914_state3_joint_effect_temporal_gate_20261202/verification.json)

## 独立筛选资格

39940–39955 已预留给下一个冻结的第二动作候选，永久排除梯度和最终面板分配。启动前，资格检查读取 40080–40111 的完整训练侧运行，验证每局原生回放、静音、终局、Phi 基线身份以及候选 SHA，要求至少 27 局通关。真实 20/32 报告在预检中返回退出码 1，未生成参考臂目录。独立参考臂开始前写入候选锁。进入正式开发仍要求独立筛选至少救回一局且零回退。正式开发资格线为 30/32，最终仍为两个全新批次合计至少 61/64。 [资格门预检](../../../../../.tmp_v1908_state3_transfer_gate_preflight_20261202/verification.json)

39940–39955 独立筛选完成，候选 **8/16**，Phi **7/16**。救回 39942、39944、39945、39950，回退 39947、39952、39955，未通过零回退晋级规则。32 局全部独立原生重放，核对 2,000,046 次控制和 64 份静音配置。其中两次回退只执行了首次动作。另将 40200–40231 提前登记为训练专用开局，Phi **21/32**，32 局全部自然到达 6B，核对 2,049,031 次控制，两条完整原生重放和 34 份静音配置。这个训练组与独立筛选、正式开发和最终分配隔离。 [独立筛选报告](../../../../../.tmp_v1917_state3_effects_transfer_screen_20261202/verification.json) · [新训练组基线](../../../../../.tmp_v1920_state3_replication_training_cohort_20261202/verification.json)

对独立筛选中发生两次介入的 39950、39952 补齐首次动作对照。附加原生重放核对 120,672 次实际控制及四份静音配置。39950 在第二次介入前共享 37,487 次控制，由第二次介入救回。39952 的首次对照已失败，第二动作前共享 47,847 次控制，两条路径均失败。因此该筛选的三个回退均在首次介入后已经发生。归因运行修正了审计参数后复用两条完整轨迹，独立核验在新目录完成。筛选轨迹永久排除梯度。 [独立回退归因](../../../../../.tmp_v1935_state3_effects_transfer_causality_20261202/verification.json)

同时对照同一配对效果冻结模型在既有训练组的完整表现。在另一支实验中，读取训练组首次固定介入的实际路径，在跳过早机会后补采较晚的第二动作。针对 40090 和 40094 已确认 Phi 与固定首次动作均未通关，新的首次动作遍历明确选择这种起点，并核对首次动作前缀相同且四次控制的窗口内存在实际变化。 [延迟动作采集](../../../../../.tmp_v1906_state3_wide_delayed_followup_20261202/plan.json) · [共同败局遍历](../../../../../.tmp_v1907_state3_wide_remaining_failure_first_sweep_20261202/plan.json)

共同败局首次动作遍历已完整核验 38 条原生重放、803,497 次实际控制和 76 份静音配置。40090 找到三个救回动作，40094 找到五个。首动作复训读取原报告并检查动作窗口。 [共同败局实测结果](../../../../../.tmp_v1907_state3_wide_remaining_failure_first_sweep_20261202/verification.json)

加入 38 条合规新标签后，首动作模型累计 104 个起点、792 条终局和资源标签，完成 3,200 次更新，两套分数的整颗种子留出均为两次介入、一次救回、零回退及零未知。第二动作的三个独立初始化模型共 9,600 次更新，在原表整颗种子留出得六次救回、一次回退、零未知。集成版在未拟合七个既有种子通关 **5/7**，Phi **6/7**，保住 38614 但丢掉 38611。 [首动作复训](../../../../../.tmp_v1912_state3_wide_shared_failures_first_fit_20261202/verification.json) · [第二动作集成训练](../../../../../.tmp_v1909_state3_wide_effect_ensemble_fit_20261202/verification.json) · [集成版整局核验](../../../../../.tmp_v1916_state3_effect_ensemble_unfitted_20261202/verification.json)

在 30 条实际首次介入轨迹上补采了较晚的第二次动作机会。165 条独立原生重放核验 3,343,436 次实际控制及 330 份静音配置。观察到 21 个救回动作和 17 个回退动作。固定物理输入比较了 101 对早、晚动作，推迟后有 18 对败转胜、11 对胜转败。另对 38612、38614 补验 11 条独立原生重放，确认三个回退动作。新数据用于复训第二动作，冻结筛选继续使用原 SHA。 [晚时机原生结果](../../../../../.tmp_v1906_state3_wide_delayed_followup_20261202/verification.json) · [时机对比](../../../../../.tmp_v1919_state3_wide_late_timing_causality_20261202/verification.json) · [回退动作补采](../../../../../.tmp_v1918_state3_held_failure_late_capture_20261202/verification.json)

普通及加权配对模型使用 139 条路径和 864 条终局标签各完成 3,200 次实际更新。逐时机统计下两版留出均选择等待。按在线顺序在 30 个完整配对路径上只计最先执行的动作，普通版阈值 0.999999 在整颗种子留出救回两次、零回退及零未知，整表拟合分数在同一阈值救回五次、零回退。重新导出只改阈值，所有权重逐张量相等，30 条已测路径的选择逐项复现。 [普通配对复训](../../../../../.tmp_v1921_state3_wide_late_effects_fit_20261202/verification.json) · [加权复训](../../../../../.tmp_v1922_state3_wide_late_balanced_fit_20261202/verification.json) · [在线顺序复算](../../../../../.tmp_v1926_state3_chronological_calibration_20261202/verification.json) · [冻结核验](../../../../../.tmp_v1930_state3_chronological_frozen_followup_20261202/verification.json)

只使用较晚机会的模型用 66 条路径、395 条终局标签完成 3,200 次真实更新。补齐三个未知留出选项时完成六条独立原生重放及 102,030 次控制。留出最终为两次救回、零回退、零未知。当前该版与按在线顺序校准的版本分别进行完整自然开局对照。 [较晚时机专项训练](../../../../../.tmp_v1925_state3_wide_late_opportunity_fit_20261202/verification.json) · [专项模型留出补验](../../../../../.tmp_v1927_state3_late_specialized_choice_audit_20261202/verification.json)

新增训练组中，40202 的首次固定动作使原胜局失败，40210 的首次固定动作救回原败局。两条首次动作控制已完成原生重放，用作 18 个方向的成对采样起点。另外在 6B 最后一次受击前的三个实测训练起点遍历 18 个动作和 Phi，共 57 条独立原生重放、15,385 次实际控制、114 份静音配置，结局均与原局一致。下一组同源对照已移到第一次受击前。 [首次动作成对采样设置](../../../../../.tmp_v1938_state3_replication_first_action_sweep_20261202/plan.json) · [6B 最后受击前实测](../../../../../.tmp_v1934_state3_late_boss_choice_sweep_20261202/verification.json)

40203 在 6B 第一次受击前 16 次决策的窗口中，动作 15 救回原败局，并通过 13,867 次控制的原生完整后缀复核。首次介入的另一种配对效果目标使用原 104 个起点和 792 条标签，完成 3,200 次实际更新，整颗种子留出选择全部沿用 Phi。 [40203 原生后缀](../../../../../.tmp_v1937_state3_earlier_6b_choice_sweep_20261202/seed-40203-index-51733/audit-move-15/verification.json) · [首次动作效果模型](../../../../../.tmp_v1939_state3_first_paired_effect_fit_20261202/verification.json)

新训练组 40200–40231 的完整策略为 **19/32**，只执行首次固定动作为 **20/32**，Phi 为 **21/32**。两个候选臂各完成 32 条完整原生重放，分别核对 2,039,026 和 2,041,805 次控制。两臂救回相同四局，完整策略额外回退 40228。该组在候选拟合之前预留为训练专用。 [完整策略结果](../../../../../.tmp_v1928_state3_effects_replication_training_20261202/verification.json) · [首次固定策略结果](../../../../../.tmp_v1929_state3_first_only_replication_training_20261202/verification.json)

在 40202、40210 的首次动作完整遍历获得 38 条独立原生重放、908,852 次实际控制和 76 份静音配置。观察到十个救回动作、四个回退动作。全部 38 条标签加入后，首动作训练表为 106 个起点、830 条终局标签，追加 3,200 次真实更新。两种打分的整颗种子留出均为一次救回、零回退、零未知。 [首次动作新数据](../../../../../.tmp_v1938_state3_replication_first_action_sweep_20261202/verification.json) · [首动作复训](../../../../../.tmp_v1940_state3_replication_first_action_fit_20261202/verification.json)

6B 第一次受击前的三个同源试验完成 57 条独立原生重放，核对 588,692 次控制和 114 份静音配置。与最后受击前的对照匹配了 54 对相同的物理动作，较早执行时七个结果由败转胜、十五个由胜转败。此结果来自训练路径的回放，下一批样本继续覆盖原胜局和原败局。 [6B 首次受击前原生结果](../../../../../.tmp_v1937_state3_earlier_6b_choice_sweep_20261202/verification.json) · [6B 相同动作时机比较](../../../../../.tmp_v1942_state3_6b_choice_timing_audit_20261202/verification.json)

额外 32 局的归因确认，完整策略相对首次动作唯一输赢变化为 40228 回退。共同前缀精确到 41,943 次控制，两条路径进 6B 时均为三命，完整策略的 Bomb 由对照的三次降到零次。按在线顺序校准的保守阈值版已经在原 32 个训练开局完成 **25/32**，Phi **23/32**，核对 2,062,873 次完整原生重放控制。加入新增组动作标签的加权效果版完成 3,200 次更新，整颗种子留出仍全部沿用 Phi。 [新增组逐局归因](../../../../../.tmp_v1943_state3_replication_action_causality_20261202/verification.json) · [保守阈值在线结果](../../../../../.tmp_v1931_state3_chronological_wide_runtime_20261202/verification.json) · [加权首次动作复训](../../../../../.tmp_v1947_state3_replication_balanced_first_effect_fit_20261202/verification.json)

较晚第二时机版在原训练组整局 **27/32**，核对 2,075,932 次原生控制。保守阈值版及较晚专门版分别比只执行首次动作多救回五局和七局，两版相对该首次动作对照均零回退。较晚版已启动新的 32 个未拟合训练开局对照。以完整策略配对结果拟合首次门控时，线性时序及加权非线性版分别实际更新 2,250 和 3,250 次，两版留出仍在全部 105 局介入，现有配对含 23 局救回及九局回退。 [较晚版整局](../../../../../.tmp_v1933_state3_late_opportunity_wide_runtime_20261202/verification.json) · [两版第二动作归因](../../../../../.tmp_v1952_state3_conservative_second_causality_20261202/verification.json) · [扩大首次配对复训](../../../../../.tmp_v1946_state3_replication_joint_first_gate_20261202/verification.json) · [非线性门控复训](../../../../../.tmp_v1953_state3_replication_nonlinear_first_gate_20261202/verification.json)

6B 受击预报使用 113,622 次实际观察、288 个正时间窗，完成 4,000 次更新。整颗训练种子留出在阈值 0.999 落入三个介入窗，提前一次，另 28 局不触发。只用已过时间的参照命中零次、提早 15 次。整表复训的冻结分数在同阈值命中两处。已按训练专用采样阈值 0.995 选定 40215、40226、40227 的现有观察进行真实动作遍历，采样触发条件由当前和历史观测决定。 [6B 受击预报](../../../../../.tmp_v1948_6b_first_hit_forecast_20261202/verification.json) · [冻结分数复核](../../../../../.tmp_v1949_6b_forecast_score_transfer_20261202/verification.json) · [采样设置](../../../../../.tmp_v1954_6b_forecast_triggered_choice_sweep_20261202/plan.json)

## 验证命令

```powershell
$env:PYTHONPATH=(Get-Location).Path
python -m pytest -p no:cacheprovider --basetemp .tmp_v1900_pytest_run -q tests/test_stability_panels.py tests/test_v912_normal_campaign.py
```

本次退出码 0，6 个测试通过。
