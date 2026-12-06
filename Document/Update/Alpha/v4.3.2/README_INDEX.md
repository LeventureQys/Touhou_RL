# 索引 — v4.3.2 fork 重判（接手从这里开始）

> v4.3.2 只做三件事：**证伪 v4.3.1 的 PARK 结论**、**证明 shadow fork 路径逐位保真**、
> **用 fork 把臂 A 的训练/评测放大 60× 后重判**。没有改引擎，没有改 v4.3.1 的任何文件。

## 1. 你是谁，先读哪份

| 目的 | 读这份 | 规模 |
| --- | --- | --- |
| **要一个结论** | [`SUMMARY_FOR_DECISION.md`](SUMMARY_FOR_DECISION.md) | 约 150 行 |
| **要核某个数字** | [`evidence/FORK/ANALYSIS.md`](evidence/FORK/ANALYSIS.md) | 37 KB |
| **要复跑实验** | [`evidence/FORK/RUN.md`](evidence/FORK/RUN.md) | 564 行（26 条命令 + 退出码 + 墙钟） |
| **要核对保真** | [`evidence/FORK/FIDELITY.md`](evidence/FORK/FIDELITY.md) | 28 KB（独立重算） |
| **要知道判据怎么定的** | [`PREREGISTRATION_FORK_001.md`](PREREGISTRATION_FORK_001.md) | 含 rev A 附录（非判据修订） |
| **要看 v4.3.1 错在哪** | [`CORRECTION_R32_R33.md`](CORRECTION_R32_R33.md) | 约 90 行 |
| **要看实现** | [`evidence/FORK/IMPLEMENTATION.md`](evidence/FORK/IMPLEMENTATION.md) + `tools/rl/v432_fork_arm.py` | 1,439 行工具 |

## 2. 三十秒版本

- `PARK` **不需要改引擎**：v4.3.1 的 `threads=5` 来自客户端把 `--rl-role` 写死成 `env`（`tools/rl/v400_student_eval.py:160-176`）；
  真 shadow 进程 `threads=1`，`PARK` 在 frame 8663 立即成功。**`third_party` 零改动**。
- 保真：前缀 **2,165 校验点 / 0 不符**；`R24` 的 18 个恒定动作 **18/18 逐位相同**；成本 **0.1619 ms/帧**（env 记录 7.7 ms/帧）。
- 重判：训练 **12,000** episode（3 策略种子 × 4 窗口 × 1,000）、dev **3,600**、`C-fair` **1,200**，**16,944 条全部 valid**。
  - 臂 A 池化 **132.80** vs `C-fair` **72.29**（+60.51，但**伪重复，p 值不可用**）；
  - 可部署恒定动作 **172.25** ⇒ **臂 A 低 39.45 ⇒ `S2` 触发，不启动像素臂**；
  - 三个策略**全部塌成单一恒定动作**（seed0=cand 4 100%、seed1=cand 12 98.1%、seed2=cand 3 99.1%）；
  - 严格存活定义下臂 A **0/3,600**，`C-fair` **14/1,200**（不可直接比较，见 §5 的「不能声称」）。

## 3. 证据组一览

| 组 | 文件 | 这一组在做什么 |
| --- | --- | --- |
| PARK 诊断 | `.tmp_v432_park/`（gitignored） | 证伪「三前置全不满足」：枚举首值=0、5 线程来自 env role、`d3dDevice` 非空 |
| 保真探针 | `.tmp_v432_fork/`（gitignored）+ `evidence/FORK/FIDELITY.*` | 前缀 2,166 点、PARK/SPAWN/CHILD、观测等价、成本 |
| 实现 | `tools/rl/v432_fork_arm.py` + `evidence/FORK/IMPLEMENTATION.md` | fork 池 runner（fidelity/train/eval/cfair/constant） |
| 执行 | `evidence/FORK/RUN.md` + `train_seed{0,1,2}.jsonl` 等 | 26 条命令、16,944 条原始记录、偏差清单 |
| 统计 | `evidence/FORK/analysis.json` + `ANALYSIS.md` | H1/H2/S2、伪重复诊断、塌缩指纹、功效、R51 复现 |

## 4. 五分钟自查（不需要引擎）

```powershell
$env:PYTHONPATH='D:\WorkShop\Touhou_RL'
python -c "import json;d=json.load(open('Document/Update/Alpha/v4.3.2/evidence/FORK/analysis.json',encoding='utf-8'));print(d['verdicts']['one_line'])"
```

重算全部统计（不启引擎）：`python .tmp_v432_analysis\analyze.py`（脚本与日志在 `.tmp_v432_analysis/`，见 `ANALYSIS.md` §附录）。

## 5. 范围与红线

- **未修改** `third_party/th08-rl/**`、`Document/Update/Alpha/v4.3.1/**`、任何既有 tracked 文件（`tools/rl/v432_fork_arm.py` 与 `Document/.../v4.3.2/**` 是新增）。
- **未触碰** `.tmp_v400_d1`、`.tmp_v410_s1c`、`.tmp_v410_wp05_round*`、`/root/v400-data`、任何 checkpoint 与引擎二进制；`rl_v3` 仍为 `691bfd77…`、`rl_laser` 仍为 `1462829b…`。
- **音频全程静音**：本轮私有 data 目录 60/60 muted、0 audible；既有 105 个 audible 全在本轮之前的旧目录、未被写入。
- 像素臂 B/C 仍不可 fork：像素回读会拉起 Mesa/llvmpipe + SDL 音频线程（`threads=5`），`PARK` 的单线程门拒绝；fork 一个持有 GL 上下文的进程是引擎注释明令禁止的。
