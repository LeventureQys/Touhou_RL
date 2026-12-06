"""Inventory explicit Normal campaign experiments and freeze the execution sources."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v431_audio_cfg_audit import decode
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    files, links, episodes, audio = [], [], [], []
    scripts = [Path("tools/rl") / name for name in (
        "v912_normal_campaign.py", "v913_normal_training.py", "v915_normal_risk.py",
        "v916_risk_training.py", "v917_normal_teacher_search.py", "v918_normal_verify.py",
        "v919_normal_optimization.py", "v923_native_campaign_labels.py", "v924_native_value_training.py",
        "v926_normal_temporal_search.py", "v927_normal_resource_search.py", "v928_campaign_inventory.py",
        "v929_normal_mpc.py", "v930_normal_goal_search.py", "v932_normal_ppo.py", "v935_normal_policy.py",
        "v936_normal_ppo_audit.py", "v938_full_campaign_hashes.py")]
    scripts += [Path("tools/simulator") / name for name in (
        "build.py", "sim_batch.cpp", "sim_batch.hpp", "serial_loading.cpp", "serial_loading.hpp", "exercise.py")]
    scripts += [Path("touhou_rl/training_arena/logic.py"), Path("tools/rl/v904_logic_learning.py"),
                Path("tests/test_v912_normal_campaign.py"), Path("configs/normal/campaign_temporal.json")]
    for source in scripts:
        target = args.out / "sources" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        files.append({"path": str(target), "bytes": target.stat().st_size, "sha256": sha256(target)})
    for root in args.roots:
        if root.resolve() == ROOT or not root.is_dir():
            raise ValueError(f"explicit existing experiment root required: {root}")
        for current, folders, names in os.walk(root, followlinks=False):
            folders[:] = sorted(name for name in folders if not (Path(current) / name).is_symlink())
            for name in sorted(names):
                path = Path(current) / name
                if path.is_symlink():
                    links.append({"path": str(path), "target": os.readlink(path)})
                    continue
                files.append({"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)})
                if name == "episode.json":
                    row = json.loads(path.read_text())
                    if "normal_cleared" not in row:
                        continue
                    assert sha256(path.with_name("trajectory.npz")) == row["trajectory_sha256"]
                    assert all(item["muted"] for item in row["audio"])
                    episodes.append({"path": str(path), "seed": row["seed"], "frames": row["frames"],
                                     "decisions": row["decisions"], "mode": row["mode"],
                                     "end": row["end"], "normal_cleared": row["normal_cleared"]})
                if name == "th08.cfg":
                    sound = decode(path)
                    assert sound and sound["muted"], str(path)
                    audio.append(sound)
    result = {"roots": [str(path) for path in args.roots], "files": files, "symlinks": links,
              "episodes": episodes, "audio": audio,
              "summary": {"files": len(files), "campaign_records": len(episodes),
                  "frames": sum(row["frames"] for row in episodes), "decisions": sum(row["decisions"] for row in episodes),
                  "muted_cfg": len(audio), "audible_cfg": 0},
              "scope": "all complete campaign records including teachers, candidates, repeated development roots and failed campaigns; counts are not independent validation seeds"}
    save_json(args.out / "manifest.json", result)
    print(result["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
