"""Exercise shared transport on divergent actions, dense states, and fresh resets."""

import argparse
import json
from itertools import groupby
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl.training_arena.logic import LogicEnv, LogicVector, sha256
from touhou_rl.v400.gym.actions import cand_to_mask
from tools.simulator.verify import load_actions


def check(args):
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in (1100, 1101, 1102):
        folder = ROOT / f".tmp_v901_flight45_stagefresh/eval/{seed}_flight45_1"
        _, masks, _ = load_actions(folder)
        prefix = masks[:4096]
        with LogicEnv(args.reference, args.game, args.out / f"reference-{seed}") as reference, \
             LogicEnv(args.binary, args.game, args.out / f"native-{seed}") as native:
            reference.reset(seed)
            native.reset(seed)
            for mask, frames in groupby(prefix.tolist()):
                reference.client.step(mask, sum(1 for _ in frames))
            native.sequence(prefix)
            assert native.state() == reference.state()
            for invalid in (-1, 65536, .5, True):
                previous = native.frames
                try:
                    native.step(invalid)
                except ValueError:
                    pass
                else:
                    raise AssertionError("invalid mask was accepted")
                assert native.frames == previous
            rng = np.random.default_rng(seed + 903)
            matched, natural_end = 0, False
            for i in range(512):
                # Every move-focus candidate is included before randomized actions.
                candidate = i % 18 if i < 36 else int(rng.integers(18))
                mask = cand_to_mask(candidate, int(i % 41 == 0))
                state, result = native.step(mask, 2)
                reply = reference.client.step(mask, 2)
                assert result["advanced"] == int(reply["advanced"]), (seed, i, "advanced")
                assert state == reference.state(), (seed, i, "state")
                if "hash" in reply:
                    assert result["reply"]["hash"] == reply["hash"], (seed, i, "hash")
                matched += 1
                if i % 32 == 0:
                    assert native.hazards() == reference.hazards(), (seed, i, "hazards")
                if result["terminated"] or reply.get("exit") == "1":
                    # The frozen reference only includes game_over in STEP when
                    # exiting; HUD exposes the same native flag before exit.
                    reference_game_over = reference.client.hud().game_over == 1
                    assert result["terminated"] == (reply.get("exit") == "1" or reference_game_over)
                    natural_end = True
                    break
            first = native.reset(seed)
            assert first == native.reset(seed), (seed, "reset leakage")
            results.append({"seed": seed, "dense_prefix_frames": len(prefix), "online_decisions": matched,
                            "natural_end": natural_end, "invalid_masks_rejected": 4,
                            "fresh_reset_matches": True})
            print(results[-1], flush=True)
    # Different seeds and inputs within a vector must reproduce individual instances.
    with LogicVector(args.binary, args.game, args.out / "mixed-vector", 4) as vector:
        seeds = [23001, 23002, 23003, 23004]
        vector.reset(seeds)
        logs = []
        for i in range(256):
            masks = [cand_to_mask((i + k * 3) % 18, int(i == k * 7)) for k in range(4)]
            logs.append(vector.step(masks, 2))
        for slot, seed in enumerate(seeds):
            with LogicEnv(args.reference, args.game, args.out / f"mixed-reference-{seed}") as env:
                env.reset(seed)
                for i, row in enumerate(logs):
                    reply = env.client.step(cand_to_mask((i + slot * 3) % 18, int(i == slot * 7)), 2)
                    assert row[slot][0] == env.state()
                    assert row[slot][1]["reply"]["hash"] == reply["hash"]
    report = {"binary_sha256": sha256(args.binary), "dense_state_cases": results,
              "mixed_vector_decisions": 1024, "all_comparisons_passed": True}
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print("mixed vector passed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "reference", "game", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    check(p.parse_args())
