"""Seal explicitly named local experiment directories without following asset links."""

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
    records, links, episodes, sounds = [], [], [], []
    source_root = args.out / "sources"
    for path in [Path("touhou_rl/training_arena/logic.py"),
                 *[Path("tools/rl") / name for name in (
                     "v904_logic_learning.py", "v905_logic_continue.py", "v906_logic_rescue.py",
                     "v907_rescue_training.py", "v908_logic_compare.py", "v909_logic_audit.py",
                     "v910_movement_training.py", "v911_logic_inventory.py")],
                 Path("tools/simulator/exercise.py")]:
        target = source_root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        records.append({"path": str(target), "bytes": target.stat().st_size, "sha256": sha256(target)})
    for root in args.roots:
        if not root.is_dir() or root.resolve() == ROOT:
            raise ValueError(f"expected an explicitly named experiment directory: {root}")
        for current, directories, files in os.walk(root, followlinks=False):
            directories[:] = sorted(d for d in directories if not (Path(current) / d).is_symlink())
            for name in sorted(files):
                path = Path(current) / name
                if path.is_symlink():
                    links.append({"path": str(path), "target": os.readlink(path)})
                    continue
                records.append({"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)})
                if name == "episode.json":
                    row = json.loads(path.read_text())
                    assert sha256(path.with_name("trajectory.npz")) == row["trajectory_sha256"]
                    assert all(item["muted"] for item in row["audio"])
                    episodes.append({"path": str(path), "seed": row["seed"], "frames": row["frames"],
                                     "decisions": row["decisions"], "cleared": row["cleared"]})
                if name == "th08.cfg":
                    audio = decode(path)
                    assert audio and audio["muted"], str(path)
                    sounds.append(audio)
    result = {"roots": [str(path) for path in args.roots], "files": records, "symlinks": links,
              "episodes": episodes, "audio": sounds,
              "summary": {"files": len(records), "episodes": len(episodes),
                  "frames": sum(item["frames"] for item in episodes),
                  "decisions": sum(item["decisions"] for item in episodes),
                  "muted_cfg": len(sounds), "audible_cfg": 0},
              "scope": "actual completed episode records; includes repeated seeds in paired arms, development and deployment replays"}
    save_json(args.out / "manifest.json", result)
    print(result["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
