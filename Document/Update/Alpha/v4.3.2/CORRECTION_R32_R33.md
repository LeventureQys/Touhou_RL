# 更正：v4.3.1 的「PARK 结构上关闭」不成立（`R32`/`R33` 需重读）

日期：2026-11-21。改动范围：**只新增本文件**，`Document/Update/Alpha/v4.3.1/**` 一字未改（既有证据按红线保持原样）。

---

## 1. v4.3.1 的原结论

`ROUTE_RECHECK_2026-11-15.md` §4.2p / §4.2q 与 `SUMMARY_FOR_DECISION.md` §4「决定 1」，原文三句：

1. `PARK` 被拒，`ERR park-unsafe role=shadow-required threads=5 setup=0 null_device=0`；
2. 这一行点名**三个互不相关的未满足前置**（线程数、setup 状态、`d3dDevice`）；
3. 因此 fork-server「**在本构建里结构上不可达**」，要修就必须改 `third_party`，需要用户批准。

与此配套的预算是「不修 `PARK`：3 训练种子 × 4 窗口 × 1,000 episode = **234.7 h**；修了 `PARK`：**≈9 h**」。

## 2. 三条判定逐条更正

| # | v4.3.1 | 真值 | 依据 |
| --- | --- | --- | --- |
| 1 | `setup=0` = 未完成 | **`0` 就是 `GAMEPLAY_SETUP_COMPLETE`**：`src/GameManager.hpp:76-81` 的枚举首值即 0；全树无 `#define`、无非 0 赋值；`GameManager.cpp:401 if (gameplaySetupState != 0)` 正是「未完成」的写法 | 源码行 + 运行时 `DEBUG setupState=0` + gdb 直读 `0` + `PARK` 成功本身已通过 `fork.cpp:36` 的 `== GAMEPLAY_SETUP_COMPLETE` |
| 2 | `threads=5` = 引擎天生多线程 | **那个进程不是 shadow**。真 shadow 进程 `threads=1`；`threads=5` 的 5 个线程是 `main + llvmpipe-0 + mesa(swrast) + disk$0 + SDLAudioP2`（3 个 Mesa + 1 个 SDL 音频），只存在于**有 GL 窗口且跑过 `InitializeDSound` 的 env role** | `.tmp_v432_park/proc_env_display_before.txt`（逐 tid comm/state/wchan）、`gdb_env_display_bt.txt`（`thread apply all bt`）、`.tmp_v432_park/proc_park_before.txt`（shadow = 1 线程） |
| 3 | `null_device=0` = 设备缺失、与 `null_device.cpp` 自相矛盾 | **打印式是三分量复合值** `IsShadowRole() && (!DISPLAY) && d3dDevice != NULL ? 1 : 0`（`fork.cpp:266-268`，语义与名字相反：设备存在才打印 1）。shadow 下 `d3dDevice` **非空**（`d3d8_compat.cpp:634-648` 的 null device 仍返回一台设备；gdb 实测 `0x58f46e9a7dd0`）。那个 `0` 的唯一原因是 `IsShadowRole()` 为假 | `gdb_shadow_nodisplay.txt`（`d3dDevice`/`d3dIface`/`startupThreadState`/`subthreadActive`/`globals` 全量快照） |

## 3. 根因：客户端把 role 写死成 `env`

- `tools/rl/v431_park_spawn.py` 传 `EnvHarnessClient(..., role="shadow")`；
- 但该名字解析到 `tools/rl/v400_student_eval.py:160-176`（经 `tools/rl/v410_student_eval.py:222` 转发），其 `start()` **硬编码** `argv = [binary, "--data-dir", dir, "--rl-control", "0,1", "--rl-role", "env"]`，把构造参数覆盖掉；
- 运行时拦截 `subprocess.Popen` 实测：`client.role == "shadow"`，引擎 argv 是 **`--rl-role env`**（`.tmp_v432_park/client_identity.py`）；
- 用同一配置实跑，**逐字**复现 v4.3.1 的 `ERR park-unsafe … threads=5 setup=0 null_device=0`，且 `reset.setup_frames=119` 与 `R33` 记录**完全相同**；
- 反过来，同一二进制、同 seed 的真 shadow 进程 `reset` 哈希 `83d953750afaea5a` 与 `R32` 记录**逐字相同**，`PARK` 在 frame 400/1200/2400/4800 **全部成功**（`.tmp_v432_park/shadow_multipark.json`）。

> 一句话：**不是引擎关着门，是证据里的那个进程根本没进 shadow。** `R32`/`R33` 的 `role: "shadow"` 字段是「客户端以为的 role」，
> 不是「引擎实际的 role」。这两份证据的其余部分（能无头启动、能走完 8,664 帧）仍然成立，只是它们描述的是 env role。

## 4. 更正后的真实能力（本轮实测，未改任何引擎源码）

| 能力 | 结果 | 证据 |
| --- | --- | --- |
| shadow 长前缀逐帧保真 | 8,664 帧 / **2,166 个录制校验点 / 0 不符** | `.tmp_v432_fork/phase_a.json`、`phase_a_checks.jsonl` |
| `PARK` | `OK park=1 template=1 pid=… frame=8663`（**正确位置是 8663，不是 8664**；8664 会让 18 个 offset 整体 +1） | `phase_b.json` |
| fork 子进程保真 | 18 个恒定动作的 `first_death_offset` 与 `R24` **18/18、delta 全 0** | `phase_b.json` |
| 同 mask 两次 spawn | hash 轨迹逐位相同（196 / 521 帧，0 diffs） | `phase_b_traces.jsonl` |
| 父进程不被 fork 扰动 | 全部 child 结束后父进程再走一帧仍等于录制 `hash_post` `3ee412312d87c336` | `phase_b.json` |
| 观测通道等价 | child 的 `STATE`/`HAZARDS` 与 `R26` 记录在 **240/240 字符**上相同（`nb=183 nl=0 ne=4`） | `phase_b.json` |
| 成本 | 每帧 **0.162 ms**（env 记录 7.7 ms，**≈50×**）；`PARK` 0.84 ms；`SPAWN` 1.12 ms；600 帧 child ≈ 0.096 s | `phase_a_frame_ms.json`、`phase_b.json` |

## 5. 因此被推翻 / 被替换的 v4.3.1 结论

| v4.3.1 | v4.3.2 |
| --- | --- |
| 「修 `PARK` 需要改 `third_party`，需批准」 | **不需要改引擎**。P0 修复是客户端一行（见下）；本轮所有实测都用**原封不动的 `rl_v3` `691bfd77…`** |
| 「不修 `PARK`：234.7 h」 | 串行等价成本已降到 **≈1.47 s/episode**（prefix 1.375 + child 0.096）；fork 池下每 episode 只付 child 成本 |
| 「fork-server 在本构建里结构上不可达」 | fork-server **可用**，且保真度已逐位验证 |
| 「`S3`/`S4` 暂不可用，解阻条件是修 `PARK` 或放宽契约」 | 状态臂不再受阻；**像素臂仍然受阻，但原因不同**（见 §6） |

## 6. 仍然成立、且理由被更正的一条：像素臂不可 fork

`PARK` 的 `Ready()` 要求 `IsShadowRole()`，而 shadow = null device（无 GL / 无窗口 / 无 DISPLAY）；
obs-v3 需要**像素回读**，回读会拉起 Mesa/llvmpipe 与 SDL 音频线程（实测 5 线程），于是：

- 在 env role 下 `PARK` 被 `threads==1` 拒绝；
- 放宽这条门去 fork 一个持有 GL 上下文与 Mesa 锁的进程，是引擎注释里明令禁止的（`fork.cpp:1-2`「only a null-device, single-threaded shadow may copy the live game state」；
  `rlharness.cpp` 的 RESET 注释「a process that owns a GL context must not fork (03 3.2)」）。

**所以 v4.3.1「像素两臂被挡住」这个结论仍然成立，但原因应改为**：像素观测与「可 fork 的 shadow 模式」互斥，
而不是「`_pair_cand` 拒绝双 mask」——后者 `R74` 已自行更正为「到不了起始帧」。

## 7. 顺带发现的两处引擎鲁棒性缺陷（**不影响本轮实验**，仅登记）

1. `HandlePark`/`HandleSpawn`/`HandleBranch` 的回复用 `printf`（stdout），而不是 `Reply()`（控制 fd）。
   当调用方用独立的 `--rl-control` fd 时，`PARK` 的 `OK`/`ERR` 会写进 stdout 而不是协议流——本轮第一次探针就这样超时 240 s，
   而引擎其实已经 `OK park=1`。客户端把 stdout 与 `--rl-control` 输出同管道即可规避（本轮所有实测均如此）。
2. `fork.cpp:303` 的 ack 读取 `ReadAll(ready[0], &ack, 1)` 无超时，子进程若在 ack 前死锁会让父进程永久挂起。

两条都记在 `.tmp_v432_park/` 与 `evidence/FORK/` 里，供将来加固；**本轮不修**。

## 8. 对 v4.3.1 交付物的处置

- `Document/Update/Alpha/v4.3.1/**` **不改**（既有证据、报告、预注册全部保持原样）；
- `SUMMARY_FOR_DECISION.md` 的「决定 1」在 v4.3.2 里**作废**（不需要批准改 `third_party`，因为不需要改）；
- 「决定 2：是否再投 3.3 h 把评测补到 n≈163」也**作废**：fork 路径下同样的 n 只需分钟级，v4.3.2 直接把 n 放大两个数量级
  （见 `PREREGISTRATION_FORK_001.md`）。
