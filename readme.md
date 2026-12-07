<div align="center">

<p><strong>English</strong> · <a href="README.zh-CN.md" lang="zh-CN">简体中文</a></p>

<sub>東方永夜抄　～　Imperishable Night.</sub>

<h1>☾　Touhou_RL</h1>

<p><strong>Training a neural network to guide Reimu and Yukari through all six stages of Imperishable Night.</strong></p>

<p>
  <a href="#campaign-results">Campaign results</a> · <a href="#how-the-policy-plays">How the policy plays</a> · <a href="#getting-started">Getting started</a> · <a href="#research-notes">Research notes</a>
</p>

</div>

[![Six frames from a single Normal clear, showing stages 1, 2, 3, 4B, 5 and 6B in chronological order](Document/Research/figures/normal-six-stages.jpg)](Document/Research/从第一帧到完整通关.md)

<p align="center"><sub>One recorded run on training seed 40226. At 02:00, the fireflies of Stage 1. At 30:40, Kaguya’s spell patterns. Lives, bombs and shot power carry across all five transitions.</sub></p>

Touhou_RL learns to play *Touhou 8: Imperishable Night* using the game's stage logic. A headless engine advances enemies, projectiles and collisions. A neural policy reads the current state and chooses when to move, focus, shoot or drop a bomb. It can already clear Normal from a fresh start. **How often can the same frozen policy do it again on new seeds?**

## Campaign results

As of **December 6, 2026**, the best audited result is **26 clears on 32 fixed development seeds**. Each clear covers the full team 0 route, **1 → 2 → 3 → 4B → 5 → 6B**, without a continue.

| Evaluation | Full clears | What counts |
| :-- | :-- | :-- |
| **Retained baseline (Phi)** | **26 / 32** | Each run starts from the beginning. Recorded controls and the engine's ending flags are audited. These seeds have already been used to compare candidates. |
| **Qualification for a final run** | **At least 30 / 32** | A frozen candidate must clear the development threshold and pass the control and replay audits before it receives fresh final seeds. |
| **Final acceptance** | **At least 61 / 64** | The same policy plays two fresh batches of 32, with at least 30 clears in each. Two full input traces also undergo frame-by-frame checks against a reference build with rendering enabled. |

The engine must record the full route, `gameCleared=1`, Supervisor Ending state `9`, practice flag `0` and `numRetries=0`. An earlier final evaluation stopped at 19 clears in 25 runs, when the target was already out of reach. All 64 seeds allocated to that attempt were retired. The stable-clear milestone remains open. [Development report](Document/Update/Alpha/v9.0.0/2026-12-02_Normal稳定通关复盘/EXECUTION_25.md) · [Development seed split](configs/normal/stability_expanded_protocol.json) · [Final evaluation protocol](configs/normal/stability_protocol.json)

### What does one move in Stage 5 leave for Stage 6?

On training seed `32102`, Phi lost. In a December 6 comparison, the researchers changed its directional input at frame **98,451** in Stage 5, then handed control back to Phi. Both runs entered 6B with **three lives in reserve**. The altered run arrived with **two extra bombs** and **122 shot power**, down from 128. It went on to clear the game.

Across four held-out training seeds, Phi cleared **2/4** and the fixed intervention cleared **3/4**. The learned policy kept Phi's original move on all four and finished at **2/4**. The remaining challenge is to recognize when that change will rescue a run while preserving the baseline's wins. Each of the 12 full runs was independently replayed. [Stage 5 experiment, §203](ASSET_SYNC.md#203-norm-l01-a-第-5-关首动作配对2026-12-06)

A second comparison shows why the researchers play each branch to its ending. On seed `36440`, moving right at focused speed for eight frames in phase 67 of Stage 6B delayed the first death by **140 frames**. Once Phi resumed control, the run still ended in defeat. [Paired Stage 6B replays, §206](ASSET_SYNC.md#206-norm-l02-阶段-67-接力原胜保护对照2026-12-06)

## How the policy plays

```mermaid
flowchart LR
    A["Observe the player, resources and incoming bullets"] --> B["Choose inputs, e.g. hold focus and move left"]
    B --> C["The engine advances the game"]
    C --> A
```

- **Observations and actions.** Current Normal experiments use numerical game state. During training, a teacher can try several routes from the same position. During formal evaluation, the student chooses each input online using only the information available at that decision.
- **One process per game.** Each `th08-sim` process runs an independent instance of the stage logic. `LogicEnv.step` submits input and returns the next state. `LogicVector` advances several instances in parallel through shared memory. Full-campaign experiments use `CampaignLogicEnv` and carry resources naturally across stages.
- **Replay and verification.** With the actual inputs recorded, `sequence` and `sequences` can replay trajectories to locate the first frame where two runs diverge. Complete traces can also be checked against a rendering build that uses the same scheduling. The six screenshots above come from one such recorded clear. [Simulator interfaces](tools/simulator/README.md) · [Campaign verification](Document/Update/Alpha/v9.0.0/NORMAL_CAMPAIGN_2026_11_30.md) · [Demo run, §200](ASSET_SYNC.md#200-静音-normal-通关演示与本地回放)

## Getting started

**Move training to another machine.** The handoff guide lists the assets to transfer privately, the checks to run on the new host, and the first baseline and training jobs an agent can pick up. [Training host handoff (Chinese)](Document/ResearchRoute/TRAINING_HOST_HANDOFF.md)

**Read the illustrated walkthrough.** It starts with a single left-or-right decision and shows how a policy that clears Stage 1 can still run out of resources over six stages. The walkthrough and detailed research reports are in Chinese. [From the First Frame to a Full Clear](Document/Research/从第一帧到完整通关.md)

**Run an offline check.** From the repository root in Windows PowerShell, with Python, NumPy and pytest installed, run the following test. It simulates concurrent requests for final evaluation seeds and verifies that each candidate gets a disjoint set while earlier allocations stay intact. The test creates its own temporary registry.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$testDir = Join-Path ([System.IO.Path]::GetTempPath()) ('touhou-readme-' + [guid]::NewGuid())
python -m pytest -p no:cacheprovider --basetemp $testDir -q tests/test_stability_panels.py
```

**Run real stages on the training host.** Use x86-64 Linux or WSL with the matching `th08-sim` build and local `th08.dat` and `thbgm.dat` game archives. Reproducing a policy run also requires its encoder and checkpoint. The engine, game data, weights and run directories stay on the training host. Before launching each instance, create and inspect its private 60-byte `th08.cfg`, verify that all four audio fields are zero and set `SDL_AUDIODRIVER=dummy`. Audit the configuration again after launch. [Build and run guide](tools/simulator/README.md) · [Asset and hash index](ASSET_SYNC.md) · [Audio and collaboration rules](AGENTS.md)

### Research notes

| Question | Where to look |
| :-- | :-- |
| How does a key press reach the engine and return a state? | [Base environment](touhou_rl/training_arena/logic.py) · [Campaign environment](touhou_rl/training_arena/campaign_logic.py) |
| How did the project move from pixel observations and teacher demonstrations to state-based policies? | [Illustrated walkthrough](Document/Research/从第一帧到完整通关.md) · [Early research retrospective](Document/ResearchRoute/README.md) |
| Which interventions rescued a loss, and which cost an existing win? | [Normal stability log](Document/Update/Alpha/v9.0.0/NORMAL_STABILITY_2026_11_30.md) · [December 4 archive](Document/Update/Alpha/v9.0.0/PROJECT_ARCHIVE_2026_12_04.md) · [Stable-clear development guide](Document/ResearchRoute/NORMAL_STABILITY_DEVELOPMENT_GUIDE_2026_12_05.md) |
| How is a frozen policy's campaign score verified? | [Native acceptance runner](tools/rl/v1010_native_acceptance.py) · [Final seed protocol](configs/normal/stability_protocol.json) |

---

Touhou Project, *Imperishable Night*, and the associated characters and game assets belong to ZUN / Team Shanghai Alice. Users supply their own local game data. License information for the engine and third-party dependencies is available in their source trees and release packages.
