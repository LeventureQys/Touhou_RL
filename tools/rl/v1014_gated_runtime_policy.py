"""Compose a frozen reference 522-d phase policy with a gated candidate policy.

The deliverable is one TorchScript module. Its ``forward`` computes both
policies' logits and selects per decision row::

    logits = where(gate_mask, candidate_logits, reference_logits)
    value  = reference_value

Rows outside the gate therefore keep the reference action bit for bit, while
gated rows use the candidate action. ``bombs0``, ``alive`` and ``danger`` gates
mirror ``tools/rl/v1013_risk_gated_awr.py``: the danger utility uses the 18x3
risk block at ``features[:, 339:393]``.

This tool only replays recorded 522-d observation rows. It never launches the
game engine, a collector, or an evaluator.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v1005_phase_policy import PhasePolicy  # noqa: E402

INPUT_FEATURES = 522
ACTION_LOGITS = 72
GATES = ("bombs0", "alive", "danger")
DEFAULT_DANGER_MARGIN = -0.375
DEFAULT_BATCH = 8192


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fail(message):
    print(f"v1014: {message}", file=sys.stderr)
    raise SystemExit(2)


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def interface_fields():
    return {
        "input_features": INPUT_FEATURES,
        "uses_custom_lasers": True,
        "motion_delay_frames": 1,
        "normalize_score": True,
    }


def gate_definition(gate, danger_margin):
    if gate == "alive":
        return "features[:,8] > 0.5"
    if gate == "bombs0":
        return "(features[:,8] > 0.5) & (features[:,3] * 8.0 < 0.5)"
    return ("alive & (risk[candidate,0] < danger_margin); "
            "risk = features[:,339:393].reshape(-1,18,3); "
            "candidate = argmax(risk[:,0]*16.0 - 0.04*risk[:,1]*448.0 - 0.12*risk[:,2]); "
            f"danger_margin = {danger_margin!r}")


class GatedPhasePolicy(nn.Module):
    input_features: int
    uses_custom_lasers: bool
    motion_delay_frames: int
    normalize_score: bool
    gate: str
    danger_margin: float

    def __init__(self, reference, candidate, gate, danger_margin=DEFAULT_DANGER_MARGIN):
        super().__init__()
        if gate not in GATES:
            raise ValueError(f"unknown gate {gate!r}")
        self.input_features = INPUT_FEATURES
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.normalize_score = True
        self.gate = gate
        self.danger_margin = float(danger_margin)
        self.reference = reference
        self.candidate = candidate

    def gate_mask(self, features):
        alive = features[:, 8] > 0.5
        if self.gate == "alive":
            return alive
        if self.gate == "bombs0":
            return alive & (features[:, 3] * 8.0 < 0.5)
        risk = features[:, 339:393].unflatten(-1, (18, 3))
        utility = risk[:, :, 0] * 16.0 - 0.04 * risk[:, :, 1] * 448.0 - 0.12 * risk[:, :, 2]
        chosen = torch.gather(risk[:, :, 0].contiguous(), 1,
                              torch.argmax(utility, dim=1, keepdim=True)).squeeze(1)
        return alive & (chosen < self.danger_margin)

    def forward(self, features):
        single = features.dim() == 1
        flat = features.reshape(-1, self.input_features)
        reference_logits, reference_value = self.reference(flat)
        candidate_logits, _ = self.candidate(flat)
        mask = self.gate_mask(flat)
        logits = torch.where(mask.unsqueeze(-1), candidate_logits, reference_logits)
        if single:
            return logits.squeeze(0), reference_value.squeeze(0)
        return logits, reference_value

    @torch.jit.export
    def estimate_value(self, features):
        return self.reference.estimate_value(features)


def load_scripted_policy(path, label):
    target = Path(path)
    if not target.is_file():
        fail(f"{label} policy is missing: {target}")
    module = torch.jit.load(str(target), map_location="cpu")
    module.eval()
    if int(getattr(module, "input_features", -1)) != INPUT_FEATURES:
        fail(f"{label} input_features is {getattr(module, 'input_features', None)}, "
             f"expected {INPUT_FEATURES}")
    if getattr(module, "use_phase_features", None) is not False:
        fail(f"{label} is not a use_phase_features=False export")
    for field, expected in interface_fields().items():
        if getattr(module, field, None) != expected:
            fail(f"{label} {field} is {getattr(module, field, None)}, expected {expected}")
    value = sha256(target)
    print(f"{label}: {target} sha256={value}")
    return module, value


def load_foundation_state(path):
    target = Path(path)
    if not target.is_file():
        fail(f"foundation policy is missing: {target}")
    module = torch.jit.load(str(target), map_location="cpu")
    module.eval()
    return module.state_dict(), sha256(target)


def build_phase_policy(module, foundation_path, foundation_state, label):
    state = module.state_dict()
    expected = {"base.inner." + key for key in foundation_state}
    found = {key for key in state if key.startswith("base.inner.")}
    if found != expected:
        fail(f"{label} base tensor names do not match foundation394: "
             f"missing={sorted(expected - found)[:4]} extra={sorted(found - expected)[:4]}")
    for key, value in foundation_state.items():
        if not torch.equal(state["base.inner." + key], value):
            fail(f"{label} base tensor differs from foundation394: {key}")
    model = PhasePolicy(str(foundation_path), use_phase_features=False)
    non_base = {key: value for key, value in state.items()
                if not key.startswith("base.")}
    missing, unexpected = model.load_state_dict(non_base, strict=False)
    if unexpected:
        fail(f"{label} exposes tensors the PhasePolicy has no slot for: {unexpected}")
    lost = [key for key in missing if not key.startswith("base.")]
    if lost:
        fail(f"{label} tensors missing from the PhasePolicy copy: {lost}")
    model.eval()
    return model


def export_gated(model, checkpoint):
    scripted = torch.jit.script(model.eval())
    with torch.no_grad():
        for shape in ((INPUT_FEATURES,), (8, INPUT_FEATURES)):
            probe = torch.randn(shape)
            eager = model(probe)
            traced = scripted(probe)
            if len(eager) != 2 or len(traced) != 2:
                fail("forward did not return a (logits, value) pair")
            if not all(torch.allclose(a, b, atol=1e-5, rtol=1e-5)
                       for a, b in zip(eager, traced)):
                fail(f"scripted export diverges from the eager module on shape {shape}")
    scripted.save(str(checkpoint))
    return scripted


def reload_and_check(checkpoint):
    module = torch.jit.load(str(checkpoint), map_location="cpu")
    module.eval()
    for field, expected in interface_fields().items():
        if getattr(module, field, None) != expected:
            fail(f"exported {field} is {getattr(module, field, None)}, expected {expected}")
    with torch.no_grad():
        probe = torch.randn(4, INPUT_FEATURES)
        output = module(probe)
        if len(output) != 2:
            fail("exported forward must return exactly two values")
        logits, value = output
        if tuple(logits.shape) != (4, ACTION_LOGITS):
            fail(f"exported logits shape is {tuple(logits.shape)}")
        if tuple(value.shape) != (4,):
            fail(f"exported value shape is {tuple(value.shape)}")
        if not hasattr(module, "estimate_value"):
            fail("exported module has no estimate_value")
        single = module(torch.randn(INPUT_FEATURES))
        if tuple(single[0].shape) != (ACTION_LOGITS,) or single[1].dim() != 0:
            fail("exported module does not preserve 1-D input semantics")
    return module


def discover_campaigns(path):
    target = Path(path)
    if not target.is_dir():
        fail(f"--report-features is not a directory: {target}")
    if (target / "trajectory.npz").is_file():
        return [target]
    campaigns = sorted(folder for folder in target.iterdir()
                       if folder.is_dir() and folder.name.startswith("campaign-")
                       and (folder / "trajectory.npz").is_file())
    if not campaigns:
        fail(f"no campaign-*/trajectory.npz under {target}")
    return campaigns


def mask_for_analysis(features, gate, danger_margin):
    alive = features[:, 8] > 0.5
    if gate == "alive":
        return alive
    if gate == "bombs0":
        return alive & (features[:, 3] * 8.0 < 0.5)
    risk = features[:, 339:393].reshape(-1, 18, 3)
    utility = risk[:, :, 0] * 16.0 - 0.04 * risk[:, :, 1] * 448.0 - 0.12 * risk[:, :, 2]
    chosen = torch.gather(risk[:, :, 0].contiguous(), 1,
                          torch.argmax(utility, dim=1, keepdim=True)).squeeze(1)
    return alive & (chosen < danger_margin)


def verify_equivalence(composite, reference, candidate, gate, danger_margin, campaigns,
                       identity, batch):
    totals = {
        "rows": 0, "alive_rows": 0, "bombs0_rows": 0, "gate_hits": 0,
        "miss_rows": 0, "hit_rows": 0,
        "miss_mismatch_rows": 0, "hit_mismatch_rows": 0,
        "miss_max_abs_error": 0.0, "hit_max_abs_error": 0.0,
        "value_mismatch_rows": 0, "value_max_abs_error": 0.0,
        "composite_flips": 0, "composite_flips_on_miss_rows": 0,
        "composite_flips_on_hit_rows": 0,
        "candidate_flips": 0, "candidate_flips_on_hit_rows": 0,
        "candidate_flips_on_miss_rows": 0,
        "identity_mismatch_rows": 0, "identity_max_abs_error": 0.0,
        "composite_hit_rows_equal_candidate": True,
        "composite_miss_rows_equal_reference": True,
        "values_equal_reference": True,
    }
    records = []
    for folder in campaigns:
        with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
            features = data["features"]
            if features.ndim != 2 or features.shape[1] != INPUT_FEATURES:
                fail(f"{folder} features shape is {features.shape}")
            features = np.ascontiguousarray(features, dtype=np.float32)
            rows = int(features.shape[0])
            record = {"campaign": folder.name, "rows": rows, "gate_hits": 0,
                      "miss_mismatch_rows": 0, "hit_mismatch_rows": 0,
                      "composite_flips": 0, "candidate_flips_on_hit_rows": 0}
            for start in range(0, rows, batch):
                x = torch.from_numpy(features[start:start + batch])
                with torch.no_grad():
                    composite_logits, composite_value = composite(x)
                    reference_logits, reference_value = reference(x)
                    if identity:
                        candidate_logits = reference_logits
                    else:
                        candidate_logits, _ = candidate(x)
                mask = mask_for_analysis(x, gate, danger_margin)
                miss = ~mask
                hits = int(mask.sum())
                record["gate_hits"] += hits
                totals["gate_hits"] += hits
                totals["alive_rows"] += int((x[:, 8] > 0.5).sum())
                totals["bombs0_rows"] += int(((x[:, 8] > 0.5) & (x[:, 3] * 8.0 < 0.5)).sum())

                if bool(miss.any()):
                    error = (composite_logits[miss] - reference_logits[miss]).abs()
                    mismatched = int((error > 0).any(dim=-1).sum())
                    totals["miss_rows"] += int(miss.sum())
                    totals["miss_mismatch_rows"] += mismatched
                    record["miss_mismatch_rows"] += mismatched
                    totals["miss_max_abs_error"] = max(totals["miss_max_abs_error"],
                                                       float(error.max()))
                    totals["composite_miss_rows_equal_reference"] &= mismatched == 0
                if bool(mask.any()):
                    error = (composite_logits[mask] - candidate_logits[mask]).abs()
                    mismatched = int((error > 0).any(dim=-1).sum())
                    totals["hit_rows"] += hits
                    totals["hit_mismatch_rows"] += mismatched
                    record["hit_mismatch_rows"] += mismatched
                    totals["hit_max_abs_error"] = max(totals["hit_max_abs_error"],
                                                      float(error.max()))
                    totals["composite_hit_rows_equal_candidate"] &= mismatched == 0

                value_error = (composite_value - reference_value).abs()
                totals["value_mismatch_rows"] += int((value_error > 0).sum())
                totals["value_max_abs_error"] = max(totals["value_max_abs_error"],
                                                    float(value_error.max()))
                totals["values_equal_reference"] &= torch.equal(composite_value, reference_value)

                if identity:
                    identity_error = (composite_logits - reference_logits).abs()
                    identity_mismatched = int((identity_error > 0).any(dim=-1).sum())
                    totals["identity_mismatch_rows"] += identity_mismatched
                    totals["identity_max_abs_error"] = max(totals["identity_max_abs_error"],
                                                           float(identity_error.max()))

                composite_argmax = composite_logits.argmax(dim=-1)
                reference_argmax = reference_logits.argmax(dim=-1)
                candidate_argmax = candidate_logits.argmax(dim=-1)
                composite_flips = composite_argmax != reference_argmax
                candidate_flips = candidate_argmax != reference_argmax
                flips = int(composite_flips.sum())
                totals["composite_flips"] += flips
                record["composite_flips"] += flips
                totals["composite_flips_on_miss_rows"] += int((composite_flips & miss).sum())
                totals["composite_flips_on_hit_rows"] += int((composite_flips & mask).sum())
                totals["candidate_flips"] += int(candidate_flips.sum())
                totals["candidate_flips_on_hit_rows"] += int((candidate_flips & mask).sum())
                totals["candidate_flips_on_miss_rows"] += int((candidate_flips & miss).sum())
                record["candidate_flips_on_hit_rows"] += int((candidate_flips & mask).sum())
            totals["rows"] += rows
            records.append(record)
            print(f"  {folder.name}: rows={rows} gate_hits={record['gate_hits']} "
                  f"miss_mismatch={record['miss_mismatch_rows']} "
                  f"hit_mismatch={record['hit_mismatch_rows']} "
                  f"composite_flips={record['composite_flips']}")

    totals["hit_rate"] = (totals["gate_hits"] / totals["rows"]) if totals["rows"] else 0.0
    conclusions = {
        "gate_miss_rows_bitwise_equal_reference": (
            totals["miss_rows"] > 0 and totals["miss_mismatch_rows"] == 0),
        "gate_hit_rows_bitwise_equal_candidate": (
            totals["hit_rows"] > 0 and totals["hit_mismatch_rows"] == 0),
        "composite_flips_equal_candidate_flips_on_hit_rows": (
            totals["composite_flips"] == totals["candidate_flips_on_hit_rows"]),
        "composite_flips_on_miss_rows_zero": totals["composite_flips_on_miss_rows"] == 0,
        "value_bitwise_equal_reference": totals["value_mismatch_rows"] == 0,
    }
    if identity:
        conclusions["identity_all_rows_bitwise_equal"] = (
            totals["identity_mismatch_rows"] == 0 and totals["rows"] > 0)
        conclusions["identity_all_rows_candidate_equal_reference"] = (
            totals["candidate_flips"] == 0)
    return totals, records, conclusions


def command_build(args):
    out = Path(args.out)
    if out.exists():
        fail(f"--out already exists (refusing to overwrite): {out}")
    if args.gate not in GATES:
        fail(f"--gate must be one of {GATES}, got {args.gate!r}")
    if not np.isfinite(args.danger_margin):
        fail(f"--danger-margin must be finite, got {args.danger_margin}")

    reference, reference_sha = load_scripted_policy(args.reference, "reference")
    candidate, candidate_sha = load_scripted_policy(args.candidate, "candidate")
    identity = reference_sha == candidate_sha
    if identity:
        print("reference and candidate are the same artifact; running identity control")

    foundation_state, foundation_sha = load_foundation_state(args.foundation)
    reference_phase = build_phase_policy(reference, args.foundation, foundation_state, "reference")
    candidate_phase = build_phase_policy(candidate, args.foundation, foundation_state, "candidate")
    model = GatedPhasePolicy(reference_phase, candidate_phase, args.gate, args.danger_margin)
    model.eval()

    out.mkdir(parents=True, exist_ok=False)
    checkpoint = out / "policy.ts"
    export_gated(model, checkpoint)
    composite = reload_and_check(checkpoint)
    checkpoint_sha = sha256(checkpoint)
    print(f"exported: {checkpoint} sha256={checkpoint_sha}")

    header = {
        "schema": "v1014_gated_runtime_policy/1",
        "reference": {"path": str(Path(args.reference)), "sha256": reference_sha},
        "candidate": {"path": str(Path(args.candidate)), "sha256": candidate_sha},
        "foundation": {"path": str(Path(args.foundation)), "sha256": foundation_sha},
        "gate": {"name": args.gate,
                 "definition": gate_definition(args.gate, args.danger_margin),
                 "danger_margin": args.danger_margin if args.gate == "danger" else None},
        "interface": interface_fields(),
        "self_composition": identity,
        "torch": torch.__version__,
        "engine_started": False,
        "output": {"policy": "policy.ts", "sha256": checkpoint_sha},
    }
    gate_config = dict(header)
    gate_config["semantics"] = ("forward returns (torch.where(mask[:,None], candidate_logits, "
                                "reference_logits), reference_value); value is reference-only")
    save_json(out / "gate_config.json", gate_config)

    equivalence = dict(header)
    equivalence["report_features"] = str(Path(args.report_features)) if args.report_features else None
    if args.report_features:
        campaigns = discover_campaigns(args.report_features)
        print(f"line-by-line equivalence over {len(campaigns)} campaigns")
        totals, records, conclusions = verify_equivalence(
            composite, reference, candidate, args.gate, args.danger_margin,
            campaigns, identity, DEFAULT_BATCH)
        equivalence["performed"] = True
        equivalence["campaigns"] = records
        equivalence["totals"] = totals
        equivalence["conclusions"] = conclusions
        save_json(out / "equivalence.json", equivalence)
        print(json.dumps({"rows": totals["rows"], "gate_hits": totals["gate_hits"],
                          "hit_rate": totals["hit_rate"],
                          "composite_flips": totals["composite_flips"],
                          "candidate_flips_on_hit_rows": totals["candidate_flips_on_hit_rows"],
                          "conclusions": conclusions}, sort_keys=True))
        if not all(conclusions.values()):
            fail("line-by-line equivalence failed; see equivalence.json")
    else:
        equivalence["performed"] = False
        equivalence["reason"] = "no --report-features supplied"
        save_json(out / "equivalence.json", equivalence)

    print(f"BUILD_OK gate={args.gate} identity={identity} policy={checkpoint} "
          f"sha256={checkpoint_sha}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="compose and export the gated policy")
    build.add_argument("--reference", required=True, help="frozen 522-d Phi policy.ts")
    build.add_argument("--candidate", required=True, help="522-d candidate policy.ts")
    build.add_argument("--foundation", required=True, help="394-d foundation policy.ts")
    build.add_argument("--gate", required=True, choices=GATES, help="feature gate")
    build.add_argument("--out", required=True, help="new output directory")
    build.add_argument("--danger-margin", type=float, default=DEFAULT_DANGER_MARGIN,
                       help="danger gate risk[candidate,0] threshold")
    build.add_argument("--report-features", default=None,
                       help="panel directory with campaign-*/trajectory.npz")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if args.command == "build":
        command_build(args)


if __name__ == "__main__":
    main()
