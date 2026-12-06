# NORM-R27 · 第 5 关跳过早动作后保留较晚选择

研究端签发于 2026-12-02。适用目标为同一冻结策略从自然开局完成 team 0 的 1 → 2 → 3 → 4B → 5 → 6B。训练端使用既有无渲染原生逻辑与私有静音配置执行。

## 已有证据

- **历史记录**　正式开发最好 26/32。39940–39955 的独立筛选为候选 8/16、Phi 7/16，候选救回四局、回退三局，三次回退在只做早动作时已发生。该筛选永久排除于训练。 [正式开发](EXECUTION_25.md) · [独立筛选与归因](EXECUTION_26.md)
- **历史记录**　40200–40231 为预先登记的训练组。Phi 21/32，固定早动作 20/32，旧完整策略 19/32。完整策略相对固定早动作只新增了 40228 的回退。较晚第二动作专门版在较早训练组 27/32，在新训练组 19/32。它在 40226 的完整演示证明这个种子可过。 [复盘](EXECUTION_26.md) · [资产索引](../../../../../ASSET_SYNC.md#200-静音-normal-通关演示与本地回放)
- **研究端静态复核**　第 5 关运行器和独立动作审计都在已有实际提交后才调用 `state3_followup_logits`。现有 `GuardedFirstPolicy` 的零提交分支只在计数 85 提供动作，因此跳过 85 会同时失去 105、115 的较晚选项。当前二次动作采样器也要求来源路径上已有一次实际的固定动作。 [控制器](../../../../../tools/rl/v1811_state3_first_decision_fit.py) · [运行器](../../../../../tools/rl/v1352_temporal_option_campaigns.py) · [独立审计](../../../../../tools/rl/v1349_temporal_option_audit.py) · [采样入口](../../../../../tools/rl/v1807_state3_on_policy_followup.py)
- **历史记录**　有过沿原 Phi 前缀在计数 115 直接试动作的小样本。五个起点上的几种提议没有救回，并造成一处回退。38909 的相同物理动作在 105 有救回、在 115 均失败。本工单同时测两个时机，并增加各时机的动作覆盖。 [时机原生对照](EXECUTION_20.md)

## NORM-R27-A · 训练端回执

目标是识别已有产物的完成状态和身份。只读盘点，不启动进程。回传 v1951 的最终通关数、救回及回退 seed、原生重放数、策略 SHA 和报告 SHA。分别核对 v1944、v1954、v1956 的 `verification.json`、`execution_failure.json` 或现存任务句柄。若存在完整报告，只报原生重放数、救回和回退动作数、报告 SHA。若仍在运行，报当前句柄与已审计数。另回传 v1958 的冻结 SHA 和整颗种子留出实际选择。若无法查到，列出已查路径和错误。可直接在 Windows 训练端仓库执行以下只读命令。

```powershell
$runs = @(
  '.tmp_v1951_state3_late_opportunity_replication_runtime_20261202',
  '.tmp_v1944_state3_replication_followup_capture_20261202',
  '.tmp_v1954_6b_forecast_triggered_choice_sweep_20261202',
  '.tmp_v1956_state3_remaining_replication_first_action_sweep_20261202',
  '.tmp_v1958_6b_shared_native_choice_fit_20261202'
)
foreach ($run in $runs) {
  foreach ($name in @('plan.json', 'verification.json', 'execution_failure.json', 'progress.json')) {
    $path = Join-Path $run $name
    if (Test-Path -LiteralPath $path -PathType Leaf) {
      Get-FileHash -LiteralPath $path -Algorithm SHA256
      $item = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
      $item | Select-Object actual_clear,Phi_clear,checkpoint_sha256,actual_audited_games,actual_native_full_replays,actual_complete_native_replays,actual_native_replays,actual_native_labels,held,rescues,regressions,rescued_actions,regressed_actions,error | ConvertTo-Json -Depth 4 -Compress
    }
  }
}
```

同时回传主机代号、执行时间、实际命令和退出码。已有任务能正常完成时直接复用其产物。

## NORM-R27-B · 零提交路径的双时机试验

**目标**　在没有执行计数 85 动作的原 Phi 路径上，独立实测计数 105、115 的第一次介入，回答较晚选项能否保住早动作导致的回退，并在部分原败局提供真实增益。此处计数是进入连续状态 3 后的两帧决策数。

**允许范围**　训练端执行代理可在 `tools/rl/v1754_state3_movement_sweep.py` 增加独立采样入口，复用原 Phi 轨迹、`v1508` 及 `v1509` 的原生分支和审计。试验产物仅写唯一的新 `.tmp_norm_r27_phi_late_20261202` 目录。沿用既有协议与二进制，保留原 CLI，禁止改引擎、依赖、存档、检查点、已存在证据或最终注册表。分支只使用训练专用的 **40202、40210、40216、40220、40228、40229**。其中三个是早动作回退，两个是早动作救回，40228 在旧完整策略中由第二动作回退。

**执行与验收**

1. 开跑前留存训练组的证明 SHA、源码身份、Phi 和二进制 SHA，核验六颗种子的梯度权限和注册表摘要。区分两种条件历史 `zero_commits` 与 `after_early_commit`。本工单只生成前者。
2. 两个时机分别在原 Phi 自然路径上定位本局首次查询，按上线作用域判断后续四次控制是否完整。遇到该时机首次查询无法完整保持，单列为不可用并给出证据。之后的同龄窗口保持原样。每个可用起点使用 Phi 逐步动作及 18 个固定移动，固定移动保持起始射击开关，持续四次决策。此后沿用 Phi 至原生终局。两个时机各自从同一原 Phi 路径分支。共最多 12 个起点、228 条分支。
3. 核对每个 Phi 分支与原轨迹的输入、观测和终局一致。每个替代分支保留真实动作、控制时长、阶段继承资源、终局及独立后缀重放结果。逐分支核验私有 60 字节 `th08.cfg` 四项为零，并显式设置 `SDL_AUDIODRIVER=dummy`。若发现不静音，暂停该试验并先恢复静音。报告按种子和时机列出保持原胜、真实救回、真实回退与不可用窗口。
4. 对照同种子的已核验早动作结果，报告零提交路径有可救回动作的原败根数，以及原胜根上可保胜的动作范围。发现有利动作后，用此条件的数据拟合独立动作头，整颗种子留出并比较始终沿用 Phi、固定早动作和可跳过早动作的策略。冻结上线权重与阈值，在未参与拟合或选择的种子上重跑完整自然开局，并按现有筛选及正式开发资格验收。该轮枚举结果仅作为训练证据。

入口实现后执行下列命令，随后核对新目录的 `plan.json`、`verification.json` 与逐分支的原生审计。历史运行已占用示例名时使用同一前缀的全新后缀，再将实际命令和路径写入回执。

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -m pytest -p no:cacheprovider --basetemp .tmp_norm_r27_pytest_run -q tests/test_stability_panels.py tests/test_v912_normal_campaign.py
wsl.exe -d Ubuntu -- env SDL_AUDIODRIVER=dummy PYTHONPATH=. /root/v400-venv/bin/python -u tools/rl/v1754_state3_movement_sweep.py --cohorts .tmp_v1920_state3_replication_training_cohort_20261202 --protection .tmp_v1955_state3_replication_protect_wins_first_fit_20261202 --direct-phi-seeds 40202 40210 40216 40220 40228 40229 --direct-phi-ages 105 115 --out .tmp_norm_r27_phi_late_20261202
```

6B 方向先复核 A 工单中 v1954 的动作标签与 6B 冻结动作头身份。预测到受击时机只说明何时可提议动作。只有在同一实时触发位置配对得到实际终局改善后，才进入整局对照。

## 验收口径核对

研究端核对现行 `v1729` 与 `v1851` 实际读取的是 `configs/normal/stability_expanded_protocol.json` 中的 32 个开发根。基础配置仍保存早期八个开发根。正式开发达到 **30/32** 且完成原生独立审计后，按原协议分配两批各 32 个全新验收种子。同一冻结策略须总计 **61/64**、每批至少 **30/32**，另有两条完整绘制参考对照。 [扩展协议](../../../../../configs/normal/stability_expanded_protocol.json) · [正式开发入口](../../../../../tools/rl/v1729_stage5_handoff_formal.py) · [最终验收入口](../../../../../tools/rl/v1851_state3_normal_acceptance.py)

按正式开发 Phi 的 26 胜六败复算，候选零回退时至少要救回四局，回退一局时要救回五局，回退两局时必须救回全部六局。回退三局时即使全部原败局都救回也最多 29/32。这项算术用于排优先级，开发种子始终不参与拟合、阈值调整或选择动作。[正式开发基准](EXECUTION_25.md)
