# 二次介入的独立筛选、正式开发与真实轨迹补采

2026-12-02，本机 WSL 的无渲染真实逻辑继续按 team 0 完整 Normal 主线从自然开局运行。正式开发基准为 Phi 26/32。开发、预留筛选和最终种子均排除于梯度。

## 冻结筛选设置

对齐后完整观测版（SHA-256 `f1eec66e0af223b7cd786f9235e7ba41ea8526bd83f08e6f9d62f7a66982f5a7`）在 16 个训练开局中通关 14 局，Phi 通关 11 局。相对第一次介入对照，第二次介入救回三局、零回退。锁定该 checkpoint 后，在预留的 39500–39511 上执行候选与 Phi 的同种子对照。种子及相关结果永久排除于训练和最终验收。 [训练种子完整对照](../../../../../.tmp_v1808_state3_aligned_outcomes_sixteen_20261202/verification.json) · [预留筛选设置](../../../../../.tmp_v1814_state3_followup_locked_screen_20261202/comparison_plan.json)

预留筛选中候选 **9/12**，Phi **8/12**。候选救回 39503，保住全部 Phi 原胜局。两个对照臂的 24 局均完成独立原生重放，核验 1,542,731 次实际控制与 48 份静音配置。候选通过筛选后，以同一 SHA 完成了正式 32 局开发。 [预留筛选报告](../../../../../.tmp_v1814_state3_followup_locked_screen_20261202/verification.json) · [正式开发设置](../../../../../.tmp_v1820_state3_followup_formal_development_20261202/plan.json)

用该候选在训练侧的两条实际成功输入（39602、39614）预检绘制参考链。无渲染构建与保留绘制的同调度构建在 261,888 个游戏帧上的跟踪哈希全部相同，两次均由原生通关和 Ending 确认。 [绘制链预检](../../../../../.tmp_v1822_state3_followup_draw_preflight_20261202/verification.json)

## 真实第一次介入轨迹上的二次动作

从 16 条实际只介入一次的自然轨迹中扣除三个已有同起点覆盖的种子，在余下 13 条轨迹到达下一处可见决策时钟后，对照四个已冻结模型提出的第二动作、几何候选及继续沿用 Phi。执行并独立重放 80 条后缀，核对 1,460,694 次实际控制。在三条原败局路径上找到七个救回动作，同时观察到六个会翻掉胜局的动作。 [真实轨迹补采](../../../../../.tmp_v1807_state3_on_policy_followup_20261202/verification.json)

用相同已执行输入前缀合并重复起点和配对标签后，原始训练集与补采结果共得到 25 条路径、17 颗训练种子和 216 条实际终局标签。分别学习完整观测条件下的终局和救回、维持、回退三种配对结果，各完成 3,200 次真实更新。

| 模型 | 训练路径救回、回退、未测 | 整颗种子留出救回、回退、未测 |
| --- | --- | --- |
| 终局概率 | 10、0、0 | 0、2、1 |
| 配对结果概率 | 10、0、1 | 1、2、2 |

扩充这批数据后的两个模型仍有明显整种子留出回退，当前冻结筛选策略保留原身份。 [终局概率训练](../../../../../.tmp_v1816_state3_on_policy_outcomes_fit_20261202/verification.json) · [配对概率训练](../../../../../.tmp_v1817_state3_on_policy_effects_fit_20261202/verification.json)

## 首次介入补采

检查 39601、39609、39615 在第一次介入时可选的所有 18 种同状态移动及 Phi。57 条原生独立重放核验 950,148 次控制。两个 Phi 原胜局有 24 个动作会翻成败局，第三个原败局的单次移动未观察到可救回动作。与已核验的旧配对合并后首次模型训练表为 95 个起点、629 条终局与资源标签。完成 3,200 次实际更新，两个模型整颗种子留出均救回一项、回退两项，另有两个选择未测。 [首次动作覆盖](../../../../../.tmp_v1812_state3_first_decision_coverage_20261202/verification.json) · [首次动作扩充训练](../../../../../.tmp_v1818_state3_first_decision_alternatives_fit_20261202/verification.json)

另一批训练种子 38900–38915 上，首次固定动作控制组的 16 局全部完成独立原生重放，核验 1,032,263 次实际控制。它通关 12/16，Phi 通关 10/16，救回 38906、38907、38909，丢掉 38908。已用这批轨迹开展实际第二动作采样。 [扩充训练对照](../../../../../.tmp_v1819_state3_first_move_external_training_20261202/verification.json)

## 正式 32 局开发

正式开发退出码为 0，候选与 Phi 均通关 **26/32**。候选救回 35111、35115，丢掉 35103、35116。32 局全部独立原生重放，核对 2,067,208 次实际控制、64 份静音配置。1,225,740 次第 5 关前的实际输入与 Phi 对照完全相同。候选距 30/32 资格线还差四局，最终注册表仅有原退役面板。 [正式开发报告](../../../../../.tmp_v1820_state3_followup_formal_development_20261202/verification.json)

两次救回在 6B 开始时各增加一命。两次回退分别少一枚 Bomb 和少一命。四局都在第 5 关触发两次介入，且不足以从两臂对照区分哪次介入造成资源变化。后续训练仍使用训练专用同起点对照，正式开发种子仅用于报告成绩。

## 低样本复训

沿用 25 条路径及 216 条原生终局标签，依次检验保留原模型预测和让 18 种移动共用一个打分网络。前者在每折重新训练锚点，排除同一批留出种子，共 6,400 次实际更新，整颗种子留出为两次救回、一次回退、两次动作未测。共享打分网络完成 3,200 次实际更新，留出为一次救回、零回退、一次未测。这是同一份训练数据上的留出诊断。 [保留预测复训](../../../../../.tmp_v1823_state3_followup_warm_fit_20261202/verification.json) · [共享移动打分](../../../../../.tmp_v1827_state3_followup_shared_movement_pilot_20261202/verification.json)

## 扩展训练种子的配对结果

在 38900–38915 的 14 条实际介入路径上，83 条新增独立重放核验 1,716,861 次控制和 166 份静音配置。找到七个可救回动作和 17 个可丢掉胜局的动作。两条路径未到达所要求的完整动作窗口。合并后得到 39 条路径、31 颗训练种子及 299 条原生终局标签。三套模型在相同数据实际更新 12,800 次，整颗种子留出均救回一次，已测回退分别为一、二、零次。 [补采报告](../../../../../.tmp_v1821_state3_external_on_policy_followup_20261202/verification.json) · [保留预测](../../../../../.tmp_v1825_state3_external_warm_fit_20261202/verification.json) · [配对结果](../../../../../.tmp_v1826_state3_external_effects_fit_20261202/verification.json) · [共享评分](../../../../../.tmp_v1829_state3_external_shared_fit_20261202/verification.json)

共享评分的四个留出首选先前未测。以冻结的留出分数和原阈值确定动作，补齐八条独立原生重放、142,210 次控制。四个动作均达到合法完整动作窗，其中一个造成回退。该版留出结果为一次救回、一次回退，全部首选均已有原生结果。 [留出动作补测](../../../../../.tmp_v1831_state3_external_shared_held_choice_audit_20261202/verification.json)

原正式候选在同批 16 局自然开局完整审计为 **8/16**，Phi 为 **10/16**，只执行首次介入为 **12/16**。对应训练路径在第二动作前的原生状态和实际控制完全相同，第二动作救回 38912、丢掉五个第一次介入后原胜局。将两批共 32 局的因果配对加入首次门控训练后，完成 2,250 次更新，整颗种子留出下仍无救回。 [整局诊断](../../../../../.tmp_v1824_state3_followup_external_training_20261202/verification.json) · [二次动作对照](../../../../../.tmp_v1835_state3_external_training_causality_20261202/verification.json) · [首次门控复训](../../../../../.tmp_v1832_state3_first_gate_thirtytwo_20261202/verification.json)

新一批预登记训练种子 38602–38610 上，首次介入对照 **6/9**、Phi **5/9**，九局独立原生重放核验 577,196 次实际控制。已启动该批的第二动作补采，同时扩充 38900–38915 上跳过第一个后续时机后进入下一个时机的标签。 [第三批首次动作对照](../../../../../.tmp_v1828_state3_first_move_third_training_20261202/verification.json)

冻结早期共享评分版在这批实际运行中得到 **7/9**，独立原生重放 577,351 次控制。对 Phi 救回 38607、38609，零回退。这两个种子均没有进入该冻结模型的拟合。已登记 39700–39711 为本模型后续的独立筛选，种子永久排除于梯度和最终验收。 [共享评分第三批整局](../../../../../.tmp_v1830_state3_shared_followup_third_training_20261202/verification.json) · [新预留筛选设置](../../../../../.tmp_v1838_state3_shared_fresh_Phi_20261202/plan.json)

使用 299 条终局标签的扩充共享评分模型在 39600–39615 通关 **15/16**，Phi 和只执行首次介入均为 **11/16**。16 局全部独立原生重放，核验 1,048,390 次控制。与只执行首次介入相比，第二动作救回 39602、39609、39614、39615，零回退。以上种子用于训练，跨种子评估继续单独记录。 [扩充共享评分整局](../../../../../.tmp_v1833_state3_external_shared_sixteen_20261202/verification.json) · [二次动作归因](../../../../../.tmp_v1844_state3_expanded_shared_causality_20261202/verification.json)

## 等待下一个介入时机

在 38900–38915 的 14 条有两个可用时机的自然路径上，跳过时钟 105 后，在 115 做 80 条后续独立原生重放。共核验 1,702,251 次控制和 160 份静音配置，找到四个救回及十个回退动作。与同路径较早时机对齐后，共有 57 对完全相同的物理输入可比较。推迟时有十对从败转胜，五对从胜转败。 [较晚动作采样](../../../../../.tmp_v1836_state3_later_on_policy_followup_20261202/verification.json) · [同动作跨时机对照](../../../../../.tmp_v1842_state3_followup_timing_audit_20261202/verification.json)

第三批较早动作新增 50 条独立原生重放。加入第三批及四个补验动作后，保守共享评分版训练表为 47 条路径和 348 条终局标签。再加较晚时机达到 61 条路径、39 颗训练种子、428 条终局标签。扩充前后各 3,200 次实际更新，两版在整颗种子留出中均择定第二动作不介入。 [第三批补采](../../../../../.tmp_v1834_state3_third_on_policy_followup_20261202/verification.json) · [保守版本](../../../../../.tmp_v1840_state3_shared_conservative_fit_20261202/verification.json) · [双时机版](../../../../../.tmp_v1841_state3_shared_late_fit_20261202/verification.json)

在较晚时机的 14 条配对轨迹上复算冻结的保留预测版。该版所选动作全部有完整原生结果，救回 38908、38912，零回退。固定原模型参数，将允许执行第二动作的时机限定为 115，并启动 16 个相同训练种子的完整在线复核。早期门控另以等待后这套冻结模型的实际输赢作为基线，在整颗种子留出中核验。 [只在较晚时机介入的冻结模型](../../../../../.tmp_v1846_state3_late_only_control_20261202/verification.json)

另在 39600–39615 补齐 16 个可用的较晚时机，101 条原生重放核验 1,829,992 次实际控制，得到六个救回和十一个回退动作。首轮以较晚策略的实际结果替代「完全不做第二动作」的基线，使用 14 对真实路径完成 3,200 次更新。整颗种子留出选择保留等待。 [额外较晚时机](../../../../../.tmp_v1845_state3_later_core_training_20261202/verification.json) · [等待基线试训](../../../../../.tmp_v1848_state3_wait_value_fit_20261202/verification.json)

## 早期共享评分版独立筛选

冻结 SHA `3a302e7768c22f2bfd29f73809980d89cce1021e9638617b604744326fa939a9` 在 39700–39711 通关 **10/12**，Phi **7/12**。救回 39700、39702、39704，零回退。24 局完整独立原生重放，核验 1,549,718 次控制和 48 份静音配置。按预登记规则进入正式开发，同一冻结 checkpoint 不作调整。 [冻结记录](../../../../../.tmp_v1838_state3_shared_fresh_Phi_20261202/locked_candidate.json) · [独立筛选](../../../../../.tmp_v1839_state3_shared_fresh_screen_20261202/verification.json) · [正式开发设置](../../../../../.tmp_v1849_state3_shared_formal_development_20261202/plan.json)

扩充共享评分版也在 38602–38610 完成训练侧自然开局，**8/9** 对 Phi **5/9**，全部九局和 588,789 次控制独立原生重放。救回 38603、38607、38609，零回退。扩充版与早期版使用不同 SHA。 [扩充版第三批整局](../../../../../.tmp_v1843_state3_expanded_shared_third_training_20261202/verification.json)

早期版正式开发完整退出，候选 **20/32**、Phi **26/32**。候选救回 35118、35121，回退八局。全部 32 局、2,054,435 次实际控制通过独立原生重放，64 份私有配置保持静音。开发未达资格线，已曝光的变化局只用于因果对照，最终注册表仅有原退役面板。 [正式结果](../../../../../.tmp_v1849_state3_shared_formal_development_20261202/verification.json)

扩充版 SHA `dcf9b9a8bad4e2081f834398b0e3ebbd9463aff7aaf21fc1ba36893218535226` 已于其参考臂启动前锁定在下一批 16 个独立预留种子。39840–39855 永久排除于梯度与最终面板。只在较晚时机介入的另一策略在第三批完整审计得到 **4/9** 对 Phi **5/9**，回退 38610。 [新筛选冻结记录](../../../../../.tmp_v1858_state3_expanded_fresh_Phi_20261202/locked_candidate.json) · [等待策略第三批](../../../../../.tmp_v1852_state3_late_only_third_training_20261202/verification.json)

扩充版在 38900–38915 完成 **15/16** 对 Phi **10/16**，独立核对 1,045,280 次实际控制。三批训练侧合计 **38/41** 对 Phi **26/41**，救回十三局、回退一局。三批结果均使用同一冻结 checkpoint，涵盖训练中使用的种子，独立筛选成绩另计。 [扩充版第二批整局](../../../../../.tmp_v1853_state3_expanded_shared_second_training_20261202/verification.json)

早期版正式开发发生输赢变化的十局全部完成首次介入对照，并核对共同的首次提交及第二动作前完整输入。八个回退中，四个在仅执行首次动作时已经失败，另外四个由第二动作从胜变败。两次救回均在只执行首次动作时发生。该对照共 638,780 次实际控制，仅用于诊断。 [正式回退归因](../../../../../.tmp_v1855_state3_shared_formal_causality_20261202/verification.json)

扩充版的 41 局匹配样本用于首次门控，完成 2,250 次真实更新。整颗种子留出选择仍对 41 局全部执行首次动作，仍有一次实测回退。继续增加 40080–40111 的 32 个训练专用自然开局，提前登记并排除正式开发、独立筛选和最终面板，用以扩展首次动作及第二动作的保胜证据。 [首次门控复训](../../../../../.tmp_v1859_state3_first_gate_fortyone_20261202/verification.json) · [增量训练开局](../../../../../.tmp_v1862_state3_wide_training_cohort_20261202/plan.json)

新增 32 个训练开局的 Phi 基线完成 **23/32**，自然进入 6B 32/32，核验 2,059,389 次控制，两条完整独立原生重放，34 份私有配置静音。首次介入、扩充共享评分及短历史模型三个冻结对照已在同批开局启动。 [新增训练基线](../../../../../.tmp_v1862_state3_wide_training_cohort_20261202/verification.json)

用同一份 77 条路径、39 颗种子、529 条终局标签，比较回看 8 次与 32 次决策的训练，各完成 3,200 次实际更新。将两版此前未知的留出首选补齐六条独立重放后，短历史版救回三次、零回退，长历史版救回一次、零回退。两版均在实测补验后无未知首选，评估仍属于整颗训练种子留出。 [短历史训练](../../../../../.tmp_v1865_state3_equal_data_history8_fit_20261202/verification.json) · [长历史训练](../../../../../.tmp_v1866_state3_equal_data_history32_fit_20261202/verification.json) · [短历史补验](../../../../../.tmp_v1867_state3_history8_held_audit_20261202/verification.json) · [长历史补验](../../../../../.tmp_v1868_state3_history32_held_audit_20261202/verification.json)

扩充版新预留筛选退出码为 0，候选和 Phi 均为 **12/16**。全部 32 局完成独立原生重放，核验 2,064,139 次控制及 64 份静音配置。救回 39850，回退 39848。两局都只在时钟 85 介入一次，输赢变化在首次介入后发生。按原筛选规则该候选未晋级。 [16 局独立筛选](../../../../../.tmp_v1861_state3_expanded_fresh_screen_20261202/verification.json)

在新训练组的 40080 和 40082 完整枚举 18 个首动作及 Phi。38 条独立原生重放核验 807,210 次控制和 76 份静音配置。40080 有六个动作将原胜局翻成败局。40082 有八个动作可救回原败局。38 条训练标签均达到在线动作窗口，用来将首动作训练表扩至 97 个起点、667 条终局和资源标签，并完成 3,200 次真实更新。两版仍有已测的整颗种子留出回退，正在补验其未知首选。 [首次动作全量重放](../../../../../.tmp_v1871_state3_wide_first_action_pair_sweep_20261202/verification.json) · [首次动作复训](../../../../../.tmp_v1872_state3_wide_first_action_fit_20261202/verification.json)

长历史版在前四个新训练开局完成了在线 32 次决策历史的完整审计，通关 3/4，Phi 也是 3/4。40088 较晚动作的独立重放显示，首次介入和短历史版都通关，扩充旧版两次介入后失败。 [长历史在线预检](../../../../../.tmp_v1870_state3_history32_online_preflight_20261202/verification.json)

40088 的追加轨迹比较核对了第二动作前 37,637 次完全相同的控制。短历史版与首次动作对照在整局 63,008 次控制、状态及结局均一致。再在 40088、40093 枚举所有首次动作，完成 38 条独立原生重放，得到六个救回和十二个回退动作。此前七个未知首选全部补验，观察到一次回退。新数据将训练首动作扩到 100 个起点、713 条终局及资源标签，完成 3,200 次更新。资源约束版留出已测一次救回、零回退，还有三个首选待补齐。 [40088 逐项对照](../../../../../.tmp_v1876_state3_wide_40088_causal_preflight_20261202/verification.json) · [第二批首动作遍历](../../../../../.tmp_v1873_state3_wide_first_action_second_pair_20261202/verification.json) · [首次未知补验](../../../../../.tmp_v1874_state3_wide_first_choice_audit_20261202/verification.json) · [首动作扩充复训](../../../../../.tmp_v1875_state3_wide_first_refit_20261202/verification.json)

三种冻结对照在新增 32 个训练开局全部完成。首次动作、扩充共享评分和短历史版均通关 **20/32**，Phi **23/32**。三种对照共有 96 条独立完整原生重放，核验 6,107,830 次实际控制。短历史版整批仅在 40110 多一次动作，保持首次动作对照的所有输赢。 [首次动作整局](../../../../../.tmp_v1863_state3_wide_first_only_20261202/verification.json) · [扩充共享版整局](../../../../../.tmp_v1864_state3_wide_expanded_shared_20261202/verification.json) · [短历史版整局](../../../../../.tmp_v1869_state3_wide_history8_20261202/verification.json)

资源约束首动作的三个未知首选已完成六条独立原生重放，全部符合动作窗。新增一次救回、零回退，冻结留出累计两次救回、零回退、零未知。冻结模型在同批 32 个训练开局的整局复核已启动。以只执行首次介入的实际路径为起点，新一批第二动作采样已启动。 [资源约束补验](../../../../../.tmp_v1877_state3_wide_first_refit_held_audit_20261202/verification.json) · [资源约束整局计划](../../../../../.tmp_v1880_state3_wide_resource_guard_runtime_20261202/plan.json) · [新增第二动作计划](../../../../../.tmp_v1878_state3_wide_live_second_capture_20261202/plan.json)

新增 32 局的逐项对照确认，扩充版第二动作相对首次介入救回 40097、40107、40111，也丢掉 40088、40096、40101。短历史版未改变该对照的整局输赢。加入新增整局配对后，首次门控拟合共 73 条路径、2,250 次实际更新，整颗种子留出仍对全部开局执行首次动作。 [完整动作归因](../../../../../.tmp_v1881_state3_wide_full_causality_20261202/verification.json) · [73 局首次门控](../../../../../.tmp_v1879_state3_first_gate_seventythree_20261202/verification.json)

在相同 73 条路径加入 Boss 当前阶段、原策略分数及近期位置和候选几何变化，追加 2,250 次真实更新，整颗种子留出仍选择全部介入。针对 40108、40111 两个原胜局的动作遍历完成 38 条原生重放、890,118 次控制，确认 13 个可导致回退的选择。加上补验标签后，首动作模型完成 3,200 次更新，训练表达到 102 个起点、754 条终局及资源标签。资源约束版的整颗种子留出已测救回三次、回退三次，另有两个动作未测。 [时序门控对照](../../../../../.tmp_v1884_state3_first_temporal_gate_20261202/verification.json) · [共性回退补采](../../../../../.tmp_v1882_state3_wide_common_loss_first_sweep_20261202/verification.json) · [新增动作复训](../../../../../.tmp_v1883_state3_wide_common_loss_first_fit_20261202/verification.json)

同一训练数据上把回退权重设为 4，再进行 3,200 次真实更新。留出各两次介入、一次救回、零回退，但整表复训的冻结模型最高分为 0.985007，低于留出选定的 0.99。使用训练表全部已实测的动作，阈值 0.125 的资源约束版有七次介入、四次救回、零回退。只改阈值后验证全部权重逐张量相等，冻结推理复现七个原生配对结果所对应的动作选择。整局对照使用同一冻结 SHA。 [较严回退权重](../../../../../.tmp_v1885_state3_wide_stronger_first_risk_fit_20261202/verification.json) · [冻结分数检查](../../../../../.tmp_v1887_state3_first_risk_score_transfer_20261202/verification.json) · [阈值校准产物](../../../../../.tmp_v1888_state3_calibrated_first_control_20261202/verification.json)

新增第二动作采样在 30 条首次介入的自然路径上完成 155 条独立原生重放。核验 3,085,946 次实际控制和 310 份静音配置，得到 18 个救回动作，涉及十条不同路径，另有 17 个回退动作。两条自然路径没有可用完整动作窗。本批全部来自训练专用开局，已启动共享评分和配对结果的后续训练。 [新增第二动作重放](../../../../../.tmp_v1878_state3_wide_live_second_capture_20261202/verification.json)

校准后的首动作模型在七个已选训练开局完成完整自然在线重放。每局的介入决策索引、动作编号、时钟和终局均与原生配对标签完全一致。实际通关 **5/7** 对 Phi **1/7**，核验 440,063 次原生控制。整组 32 局对照单独进行。 [校准策略动作复现](../../../../../.tmp_v1896_state3_calibrated_known_pair_verification_20261202/verification.json)

新增数据合并后，第二动作训练表含 107 条不同起点路径、69 颗训练种子、686 条终局标签。共享评分版和配对结果版各实际更新 3,200 次。前者整颗种子留出选择沿用首次路径，后者已测救回八次、回退一次、另有两次动作待核验。配对结果冻结版已进入同批训练开局的完整对照。 [第二动作共享评分](../../../../../.tmp_v1893_state3_wide_second_shared_fit_20261202/verification.json) · [第二动作配对结果](../../../../../.tmp_v1894_state3_wide_second_effects_fit_20261202/verification.json)

等待基线扩到两批共 27 条完整配对训练路径。冻结较晚策略在实测配对中救回四局、无回退。较早门控完成 3,200 次真实更新，整颗种子留出仍选择保留等待。冻结晚动作的自然开局与独立复核另有运行记录，留出指标只评估新增较早门控。 [两批等待基线门控](../../../../../.tmp_v1850_state3_wait_value_two_cohorts_20261202/verification.json)

仅允许较晚第二动作的冻结策略在 38900–38915 完成 **14/16**，Phi **10/16**，首次介入对照 **12/16**。全部 16 局、1,044,756 次控制完成独立原生复核。在第二动作前核对相同前缀后，仅较晚动作救回 38908、38912，零回退。 [等待策略整局](../../../../../.tmp_v1847_state3_late_only_external_20261202/verification.json) · [等待策略归因](../../../../../.tmp_v1854_state3_late_only_causality_20261202/verification.json)

单独使用较晚时机的 30 条原生路径、181 条终局标签，重新训练共享评分和配对结果两版，共 6,400 次实际更新。整颗种子留出两套均选择完全沿用第一次介入后的原策略。此前的较晚冻结策略沿用较宽训练范围的权重，仍保留该组真实整局参照。 [较晚共享评分](../../../../../.tmp_v1856_state3_late_specialized_shared_fit_20261202/verification.json) · [较晚配对结果](../../../../../.tmp_v1857_state3_late_specialized_effects_fit_20261202/verification.json)

最终验收入口已适配 37 选项控制器。使用真实 26/32 开发报告测试未达标路径，程序返回 2，未建立结果目录或分配新面板。使用一条实际训练局完成新入口的 64,128 次输入、选项和原生重放核验，两份静音配置有效。此处只验证验收入口，最终 64 个根和两条相应绘制对照待开发达标后执行。 [验收入口预检](../../../../../.tmp_v1851_state3_acceptance_preflight_20261202/verification.json)

## 复现命令

```powershell
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1734_stage5_terminal_screen.py --followup-screen --parent-fit .tmp_v1747_stage5_state3_full_fit_20261202 --out .tmp_v1813_state3_followup_locked_Phi_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1734_stage5_terminal_screen.py --followup-screen --parent-fit .tmp_v1747_stage5_state3_full_fit_20261202 --fit .tmp_v1806_state3_followup_aligned_outcomes_20261202 --diagnostic .tmp_v1808_state3_aligned_outcomes_sixteen_20261202 --phi .tmp_v1813_state3_followup_locked_Phi_20261202 --out .tmp_v1814_state3_followup_locked_screen_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1729_stage5_handoff_formal.py --arm followup --fit .tmp_v1806_state3_followup_aligned_outcomes_20261202 --screen .tmp_v1814_state3_followup_locked_screen_20261202 --out .tmp_v1820_state3_followup_formal_development_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1807_state3_on_policy_followup.py --first .tmp_v1803_state3_first_move_sixteen_20261202 --fits .tmp_v1793_state3_followup_expanded_fit_20261202 .tmp_v1794_state3_followup_wide_fit_20261202 .tmp_v1805_state3_followup_aligned_relative_20261202 .tmp_v1806_state3_followup_aligned_outcomes_20261202 --out .tmp_v1807_state3_on_policy_followup_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1807_state3_on_policy_followup.py --cohort-start 38900 --second-opportunity --first .tmp_v1819_state3_first_move_external_training_20261202 --fits .tmp_v1806_state3_followup_aligned_outcomes_20261202 .tmp_v1825_state3_external_warm_fit_20261202 .tmp_v1829_state3_external_shared_fit_20261202 --out .tmp_v1836_state3_later_on_policy_followup_20261202
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1831_state3_followup_held_choice_audit.py --fit .tmp_v1829_state3_external_shared_fit_20261202 --paired .tmp_v1784_state3_second_movement_endings_20261202 .tmp_v1789_state3_expanded_second_movement_endings_20261202 .tmp_v1798_state3_first_fixed_winning_paths_20261202 .tmp_v1807_state3_on_policy_followup_20261202 .tmp_v1821_state3_external_on_policy_followup_20261202 --out .tmp_v1831_state3_external_shared_held_choice_audit_20261202
```
