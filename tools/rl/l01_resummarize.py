"""Re-summarise a completed sweep whose campaigns and audits are already on disk."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.l01_report import summarize


def main(args):
    out = Path(args.out)
    plan = json.loads((out / "plan.json").read_bytes())
    arms = tuple(plan["arms"])
    result = summarize(out, plan["seeds"], arms, True, scope=plan.get("scope", "stage5"))
    result.update({"recomputed": True, "goal_complete": False,
                   "not_final_acceptance": plan.get("purpose", "") != "final"})
    target = out / "results.json"
    if target.exists():
        raise SystemExit(f"refusing to overwrite {target}")
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("recomputed", json.dumps({arm: result["clears"].get(arm) for arm in arms}))
    for arm in arms[1:]:
        print(arm, "versus Phi", json.dumps(result[f"{arm}_vs_Phi"], indent=None))
    print("incomplete", result["incomplete_seeds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    main(parser.parse_args())
