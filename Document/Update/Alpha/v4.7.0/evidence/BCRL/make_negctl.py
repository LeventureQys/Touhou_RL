"""Make deliberately wrong-shaped checkpoints for the S-init negative controls.

Everything lands in .tmp_v470_bcrl/ ; no existing asset is touched.  These files
exist only to prove the runner *refuses* to run when the checkpoint does not fit
(prereg §2 + S-init: "missing or shape-mismatched -> stop, never fall back to a
random init").
"""

import importlib.util
import pathlib
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
sys.path.insert(0, str(REPO))

import torch                                                          # noqa: E402

spec = importlib.util.spec_from_file_location("v431_arm_a_badshape",
                                              REPO / "tools" / "rl" / "v431_arm_a.py")
arm_a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arm_a)

out = REPO / ".tmp_v470_bcrl" / "negctl"
out.mkdir(parents=True, exist_ok=True)

# right key names, wrong shapes: 32 -> 16 -> 18 instead of 106 -> 64 -> 18
wrong = arm_a.Policy(32, 16).state_dict()
torch.save(wrong, str(out / "bad_shape.pt"))
print("bad_shape.pt", {k: tuple(v.shape) for k, v in wrong.items()})

# a key that the model does not have
extra = dict(arm_a.Policy(arm_a.feature_dim(), 64).state_dict())
extra["net.9.weight"] = torch.zeros(3, 3)
torch.save(extra, str(out / "extra_key.pt"))
print("extra_key.pt", sorted(extra))

# and the two paths the runner is expected to be pointed at for the "missing" case
print("missing path (must not exist):",
      (out / "does_not_exist.pt").is_file())
