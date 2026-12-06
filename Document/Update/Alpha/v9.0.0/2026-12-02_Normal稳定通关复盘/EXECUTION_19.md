# 第 5 关接力学生训练与整局筛选

第一期以同一冻结状态策略从自然开局完成整个 Normal 为目标。开发门为 **30/32**，当前已审计基准为 Phi 的 **26/32**。开发门通过后才分配两批全新种子，验收合计至少 **61/64**、每批至少 **30/32**，并核对两条完整绘制参考。 [正式基准](../../../../../.tmp_v1011_masked_full_audit_20261130/verification.json)

## 按实际控制时长复测第 5 关纠错

在先前核验的三条训练轨迹上，恢复 31 个第 5 关零 Bomb 决策点的自然输入前缀。每点测原 Phi 动态选动作、固定教师选中的动作 8 帧后回到 Phi，以及固定同一动作 32 帧后回到 Phi。每条分支使用相同 96 帧观测窗。在 93 条实际原生分支中，逐项复现原有动态与 32 帧标签。固定 8 帧在 17 个状态上避免前 32 帧致命状态，固定 32 帧在 26 个状态上做到。九条短分支用独立普通构建逐步重放。核验 133 份私有静音配置四项为零。这些数值衡量局部窗口。 [逐状态原生测量](../../../../../.tmp_v1722_stage5_native_action_duration_20261202/verification.json)

## 两版在线策略实训

两版共享冻结 Phi 和网络结构，仅在第 5 关可移动、零 Bomb 时允许选择固定 8 帧的移动选项。其他阶段逐步执行 Phi。模仿版以 133 条合法教师数据和 1,283 条原胜局安全锚点训练。接力监督版另外使用 30 条实测 8 帧短期标签（16 条正向）、89 条整局分支标签（30 条改变结局），以及 20 条实际 6B 入场生命变化标签。新教师数据贡献 30 条合法动作，剩余一条经实际解码规则排除。

两版均完成三个整种子留出和一次全量拟合，每次 900 步，合计 **7,200 次真实更新**。三个留出种子为 38906、38908、38911。同一留出种子的本地动作、整局与资源标签一并从该折移除。模仿版复现 8/30 个留出教师动作，接力监督版复现 6/30。阈值仅使用训练侧原胜局锚点校准。开发、保留、退役最终种子与预先锁定的 39200–39207 均排除于梯度。 [数据边界与来源](../../../../../.tmp_v1723_stage5_handoff_fit_20261202/plan.json) [更新计数、留出结果与冻结 SHA](../../../../../.tmp_v1723_stage5_handoff_fit_20261202/verification.json)

| 冻结策略 | SHA-256 |
| --- | --- |
| 模仿 | `201959479c414c4d41e98e66e05bf5d7e879871781d42bd12f9fdb98a3d0d2f1` |
| 接力监督 | `9f29e3e67917af5fbcea474b8351d0d335438a76c2dbb740b925c90c25891fce` |

## 全新种子的冻结整局筛选

三版策略分别从八个事先锁定的新种子自然开局。24 局合计独立复核 1,496,973 次实际控制以及九条完整原生重放，308,789 次 6B 控制逐项符合原 Phi。33 份私有配置静音四项均为零。

| 策略 | 完整 Normal | 救回 Phi 败局 | 丢掉 Phi 胜局 | 第 5 关介入次数 |
| --- | --- | --- | --- | --- |
| Phi | 3/8 | 无 | 无 | 0 |
| 模仿 | 4/8 | 39200、39205 | 39203 | 139 |
| 接力监督 | 4/8 | 39207 | 无 | 68 |

接力监督版达到预设的救回至少一局且零回退门槛，晋级正式开发。39207 的两个 6B 入场生命与 Bomb 数均为 3/1，原生复核了不同的实际状态轨迹和终局。39200–39207 永久排除于梯度及最终分配。首次审计将整型决策标记用作数组索引，触发额外零 Bomb 检查错误。修正为布尔掩码后，从原有的首批 12 条自然轨迹复核，补齐第二批 12 局。首批输入、权重和原始报告保留。 [首次审计现场](../../../../../.tmp_v1724_stage5_handoff_screen_20261202/execution_failure.json) [完整筛选证据](../../../../../.tmp_v1726_stage5_handoff_screen_recovered_20261202/verification.json)

## 完整正式开发

同一冻结接力监督版完成 32 局正式开发，**24/32**，原 Phi **26/32**。救回 35111、35121，回退 35100、35104、35105、35123。全部 32 局完成独立原生重放，审计 2,057,215 次实际动作及终局。第 5 关前的 1,225,740 次控制与 Phi 历史参考一致，进入 6B 后的 461,347 次控制逐项重算为原 Phi。64 份私有静音配置四项均为零。

接力监督版未达到 30/32 的开发门。历史正式最好仍为 26/32，最终验收注册表仅保留已退役旧面板。正式开发轨迹持续排除于训练数据。 [完整开发逐局结果](../../../../../.tmp_v1729_stage5_handoff_formal_20261202/verification.json)

## 四个额外训练败局的第 5 关教师补采

继续使用相同的自然前缀和第 5 关限定教师，进入 6B 后交回原 Phi。四个额外训练开局从 Phi 的 **0/4** 增至教师的 **3/4**。四条轨迹共 503,452 帧，三条通关轨迹通过三构建逐帧对照，失败轨迹也由普通构建完整复现最终原生状态。核对 53,158 次 6B 实际动作全部来自原 Phi，以及 5,427 份私有静音配置。 [逐局原生证据](../../../../../.tmp_v1725_expanded_stage5_teacher_handoff_20261202/verification.json)

| 训练种子 | Phi 的 6B 入场 命 / Bomb | 教师后的入场 命 / Bomb | 整局结果 |
| --- | --- | --- | --- |
| 38907 | 2 / 1 | 3 / 2 | 救回 |
| 38909 | 2 / 2 | 3 / 1 | 救回 |
| 38910 | 2 / 2 | 3 / 1 | 救回 |
| 38912 | 2 / 3 | 3 / 1 | 失败 |

38910 有四个带 Bomb 标志的两帧控制，提议时库存为零。38912 多带一命进入 6B，最终仍然失败，该整局另行保留。三个成功种子共新增 60 个零 Bomb 决策点及 2,220 个真实短分支，重放对齐 522 维原始状态和扩展的 576 维当前输入。后续动作拟合按在线解码器过滤非法选项。 [新增训练数据与校验](../../../../../.tmp_v1727_expanded_stage5_verified_labels_20261202/verification.json)

在 55 个实际提交过的新增决策点，复测 165 条原生分支和九条独立短重放。固定 8 帧在 20 个状态规避前 32 帧致命状态，固定 32 帧在 45 个状态规避。229 份私有静音配置四项均为零。合并两个训练专用批次，86 个纠错点的短期收益为 37 个和 71 个。后续继续以完整自然开局评估动作时长。 [增量实际时长标签](../../../../../.tmp_v1728_expanded_stage5_native_duration_20261202/verification.json)

## 学生实际访问的训练状态

在同一七个训练开局，Phi **1/7**、接力监督学生 **2/7**、第 5 关限定教师 **6/7**。学生救回 38910 并保住 38908。七条学生整局独立原生重放，共核对 430,350 次实际控制及 14 份静音配置。教师在 38906 和 38911 首次偏离 Phi 实际输入的时刻分别早于学生 3,028 和 2,546 帧。38909 学生三次选了固定输入，实际输入始终与 Phi 一致，教师则在第 5 关改变了实际输入并通关。 [训练轨迹与首次实际动作分歧](../../../../../.tmp_v1730_stage5_student_training_paths_20261202/verification.json)

从四条学生实测轨迹各取一个第 5 关在线决策点，测 76 条短分支，并独立短重放八条。12 条完整后缀由同一冻结学生续打并独立原生重放，共核对 187,108 次控制和 112 份静音配置。38909 的两个替代八帧选项都将原败局变为通关。38908 两个替代方案均丢掉原胜局。38906 和 38907 此轮试过的选项全部失败。四个沿用原选项的完整后缀逐项复现原轨迹。后续结合这些正负例，并针对实测漏掉或太晚介入的训练轨迹继续补采。 [所有替代动作的实际终局](../../../../../.tmp_v1731_stage5_student_actual_branches_20261202/verification.json)

## 复算命令

```powershell
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1709_native_hold_duration_audit.py --stage5 --examples .tmp_v1721_verified_stage5_handoff_labels_20261202 --fit .tmp_v1716_fixed_student_outcome_fit_20261202 --out .tmp_v1722_stage5_native_action_duration_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1723_stage5_handoff_fit.py --base .tmp_v1697_expanded_final_stage_teacher_fit_20261202 --protection .tmp_v1716_fixed_student_outcome_fit_20261202 --labels .tmp_v1721_verified_stage5_handoff_labels_20261202 --duration .tmp_v1722_stage5_native_action_duration_20261202 --endings .tmp_v1649_joint_early_outcome_refit_20261202 --resources .tmp_v1669_phi_ending_resource_labels_20261202 --initial .tmp_v1623_early_resource_forecast_ablation_20261202 --out .tmp_v1723_stage5_handoff_fit_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1724_stage5_handoff_screen.py --fit .tmp_v1723_stage5_handoff_fit_20261202 --out .tmp_v1724_stage5_handoff_screen_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1724_stage5_handoff_screen.py --fit .tmp_v1723_stage5_handoff_fit_20261202 --reuse-first-batch .tmp_v1724_stage5_handoff_screen_20261202 --out .tmp_v1726_stage5_handoff_screen_recovered_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1719_stage5_only_native_handoff.py --additional --cohort .tmp_v1699_additional_6b_training_roots_20261202 --fit .tmp_v1723_stage5_handoff_fit_20261202 --out .tmp_v1725_expanded_stage5_teacher_handoff_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1721_verified_stage5_handoff_labels.py --source .tmp_v1725_expanded_stage5_teacher_handoff_20261202 --fit .tmp_v1723_stage5_handoff_fit_20261202 --out .tmp_v1727_expanded_stage5_verified_labels_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1709_native_hold_duration_audit.py --stage5 --examples .tmp_v1727_expanded_stage5_verified_labels_20261202 --fit .tmp_v1723_stage5_handoff_fit_20261202 --out .tmp_v1728_expanded_stage5_native_duration_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1729_stage5_handoff_formal.py --fit .tmp_v1723_stage5_handoff_fit_20261202 --screen .tmp_v1726_stage5_handoff_screen_recovered_20261202 --out .tmp_v1729_stage5_handoff_formal_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1730_stage5_student_training_paths.py --fit .tmp_v1723_stage5_handoff_fit_20261202 --cohort .tmp_v1699_additional_6b_training_roots_20261202 --teachers .tmp_v1719_stage5_only_native_handoff_20261202 .tmp_v1725_expanded_stage5_teacher_handoff_20261202 --out .tmp_v1730_stage5_student_training_paths_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1715_fixed_student_branched_endings.py --stage5 --student .tmp_v1730_stage5_student_training_paths_20261202 --fit .tmp_v1723_stage5_handoff_fit_20261202 --out .tmp_v1731_stage5_student_actual_branches_20261202
wsl.exe -d Ubuntu -- env PYTHONPATH=. /root/v400-venv/bin/python -m pytest -p no:cacheprovider --basetemp .tmp_v1724_pytest_run -q tests/test_stability_panels.py tests/test_v912_normal_campaign.py
```
