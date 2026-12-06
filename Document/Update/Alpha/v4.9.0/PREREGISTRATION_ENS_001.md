# 预注册 v490-ENS-001：把 v4.5.0 的三个监督种子做成集成（评测侧，零训练）

冻结时刻：2026-11-21（Asia/Shanghai），**在任何 v4.9.0 评测之前**。
状态：**FROZEN**。

---

## 0. 为什么（一句话）

v4.5.0 的 greedy 是**刀刃式**的：12 个 (种子,窗口) 格里 3 格 100%、9 格 0%，而**同一批 checkpoint 在采样执行下
4/4 窗口都有成功、池化 13.44%**。三个种子的失败窗口不同（seed0 在 w12/w17 成功、seed1 只在 w17、seed2 全 0），
说明它们的**局部安全判断互补**。

这一轮**不训练任何东西**：只把三个种子的 18 维安全 logits **平均**（heterogeneous-free 的同架构集成），
再分别用 argmax（greedy）与 `softmax(mean_z / 1.0)` 采样（stochastic）评测，检验「集成是否同时改善
刀刃性与成功率」。成本只有评测。

---

## 1. 用到的东西（全部既有）

| 项 | 值 |
| --- | --- |
| checkpoint | `v4.5.0` 的 `.tmp_v450_cf/ckpt/seed{0,1,2}/round2.pt`（sha256 见 `v4.5.0/evidence/CF/train_index.json`） |
| 观测/特征 | `v431_arm_a.build_features`（106 维，**不变**） |
| 评测协议 | 4 个 dev 窗口、起点 frame 8663、600 帧、300 决策；每 (窗口) 300 条；greedy 与 stochastic 各一份 |
| 集成规则 | `z_ens(c) = (z_0(c)+z_1(c)+z_2(c))/3`；greedy 取 argmax（并列取小）；stochastic 在 `softmax(z_ens/1.0)` 上采样 |
| 基线 | `C-fair` 1.167%；**v4.5.0 单种子最好 stochastic 13.4444%、greedy 3/12 格**；v4.4.0 4.472% |
| 保真门 | role=shadow / threads=1 / 前缀 2,165 点 0 不符 / `PARK frame=8663`（D3 必须先过） |

---

## 2. 判据

### 2.1 主终点

**P1**：集成 stochastic 池化成功率（4 窗口 × 300 = **1,200 条**）**> 13.4444%**（v4.5.0 单种子最好值）。
- 报 Clopper-Pearson 95%，并说明这是**跨运行方向性比较**（集成与单种子共用同一评测协议，但不同模型）。

**P2（刀刃性）**：集成 greedy 的 **4 个**窗口结果中，成功的窗口数 **≥ 3/4**（v4.5.0 是 2/4）。
- 这是本轮最想要的性质：集成是否能把「部分窗口成功」变成「多数窗口成功」。

### 2.2 停止条件

| # | 条件 | 动作 |
| --- | --- | --- |
| **S-fork** | 保真门失败 | 整轮作废 |
| **S-worse** | P1 与 P2 都不成立 | 判「集成无效」；下一轮回到单模型 + 数据/观测改进 |
| **S-ok** | P2 成立 | 把集成作为后续所有评测的**执行策略**（但训练仍单模型），并进入段长翻倍实验 |

---

## 3. 成本与文件

- 只评测：greedy 4×300 + stochastic 4×300 = 2,400 episode ≈ **8–12 min**；
- 文件：`Document/Update/Alpha/v4.9.0/evidence/ENS/`：`eval_greedy.jsonl`、`eval_stochastic.jsonl`、
  `ensemble_weights.json`（三个 ckpt 的 sha256 与平均方式）、`RUN.md`、`manifest.json`。

---

## 4. 不能声称什么

- 不能声称「集成是更好的学习方法」——它只是执行侧的规则，训练仍是单模型；
- 不能声称跨磁带泛化（仍只有 4 个 dev 窗口）；
- 不能把 greedy 的 4 个窗口结果当 1,200 个独立样本；
- 不能声称像素臂结论。
