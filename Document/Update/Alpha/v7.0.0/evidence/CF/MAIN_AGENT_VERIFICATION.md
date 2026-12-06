# 主代理独立复核（2026-11-22 01:2x，Asia/Shanghai）

本文件只记录**主代理自己跑的命令与输出**，不改动任何既有证据。
目的：把「管线可被逐位复现」这条结论从执行代理的声明，升级为**两个独立方各自验算过**的事实。

---

## 1. 复核一：v6.0.0 的 K=12 控制臂与 v4.5.0 的 `S` 的 checkpoint 是否真的 bit-identical

**命令**（工作目录 `D:\WorkShop\Touhou_RL`）：对 `.tmp_v450_cf/ckpt/seed{k}/round{r}.pt` 与
`.tmp_v600_obsp/ckpt/k12/seed{k}/round{r}.pt`（k∈{0,1,2}，r∈{0,1,2}）逐文件算 sha256 并比较。

**输出**：

```text
seed0/round0: IDENTICAL 784a5f7ba2964f53 784a5f7ba2964f53
seed0/round1: IDENTICAL c0bd324acec21050 c0bd324acec21050
seed0/round2: IDENTICAL 4abee069d087872e 4abee069d087872e
seed1/round0: IDENTICAL aef780ca89c98d17 aef780ca89c98d17
seed1/round1: IDENTICAL 9f7a7bc820445229 9f7a7bc820445229
seed1/round2: IDENTICAL a93746bb5d123165 a93746bb5d123165
seed2/round0: IDENTICAL 4f380beb43806045 4f380beb43806045
seed2/round1: IDENTICAL 2f37152251b27c75 2f37152251b27c75
seed2/round2: IDENTICAL c69960fcbbd888e9 c69960fcbbd888e9
identical 9 of 9
```

**结论**：**9/9 逐位相同**。v6.0.0 的 K=12 控制臂不是「数字碰巧一样」，而是
**同一批字节**——说明 5,166 状态的采集、H=120 的标签、BCE/Adam 的训练，整条管线可以被另一份独立实现
逐位重建（且 round0/round1 也相同，不只是最终轮）。

---

## 2. 复核二：v7.0.0 的 frames=2 臂与 v4.5.0 冻结证据是否逐行相同

**命令**：把 `Document/Update/Alpha/v4.5.0/evidence/CF/eval_stochastic.jsonl`（3,600 行）与
`.tmp_v700_cf` 下 `eval_frames2_seed{0,1,2}.jsonl`（各 1,200 行）按 `(policy_seed, window, episode)` 连接，
逐行比较 `return_decisions / survived / frames / terminal` 四个字段。

**输出**：

```text
ref rows 3600 v7 rows 3600
checked 3600 field-diffs 0
```

**结论**：**3,600/3,600 行、四个结局字段 0 处不同**。⇒ 引入 `--decision-frames`（默认 2）之后，
`frames=2` 这条默认路径与产生冻结证据的代码**在同一输入上给出同一输出**。

---

## 3. 这两条复核支持什么、不支持什么

**支持**：
- 「三条独立实现/重跑给出同一 13.4444%」这一说法有**字节级**证据（`9/9` checkpoint + `3,600/3,600` 行）；
- 后续所有基于该管线的对照（v5.7.0 的扩覆盖、v5.8.0 的观测、v6.0.0 的 K=48、v7.0.0 的三档）**共享同一个可复现的基线**，
  所以它们之间的差异不是「管线漂移」造成的。

**不支持**：
- 不等于「策略更好」——它只证明**测量与训练可复现**；
- 不等于「跨窗口泛化」——13.4444% 仍然是单锚点、4 个 dev 窗口、每格 300 条的那组数字；
- 不等于「静音无关」——音频中性只在单状态（R18）上验过，本条复核不涉及音频。
