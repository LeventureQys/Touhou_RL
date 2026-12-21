"""Seed-use bookkeeping for the Normal stability work (read-only checks)."""

import json
from pathlib import Path

from touhou_rl.training_arena.stability import EXPOSED_NON_FINAL_SEEDS, REPLICATION_FOLLOWUP_TRAINING, WIDE_FOLLOWUP_TRAINING

ROOT = Path(__file__).resolve().parents[2]
PROTOCOLS = tuple(ROOT / "configs/normal" / name for name in (
    "stability_protocol.json", "stability_expanded_protocol.json"))
REGISTRY = ROOT / ".tmp_v955_acceptance_registry_20261130"


def read(path):
    return json.loads(Path(path).read_bytes())


def protected():
    seeds = set(EXPOSED_NON_FINAL_SEEDS)
    for path in PROTOCOLS:
        document = read(path)
        seeds.update(document.get("development_roots", []))
        seeds.update(document.get("initial_training_seeds", []))
        for begin, end in document.get("first_final_panels", []):
            seeds.update(range(begin, end + 1))
        for begin, end in document.get("prior_evaluation_roots_reclassified_as_training", []):
            seeds.update(range(begin, end + 1))
    for path in sorted(REGISTRY.glob("panel-*.json")):
        seeds.update(read(path)["seeds"])
    return seeds


def training_pool():
    """Expanded-protocol pool plus the two cohorts the repository already uses for training."""
    document = read(PROTOCOLS[1])
    start, count = document["training_seed_start"], document["training_seed_count"]
    pool = set(range(start, start + count))
    return pool | set(WIDE_FOLLOWUP_TRAINING) | set(REPLICATION_FOLLOWUP_TRAINING)


def development_roots():
    return set(read(PROTOCOLS[1])["development_roots"])


def retire_roots():
    seeds = set()
    for path in PROTOCOLS:
        for begin, end in read(path).get("first_final_panels", []):
            seeds.update(range(begin, end + 1))
    return seeds


def registry_seeds():
    seeds = set()
    for path in sorted(REGISTRY.glob("panel-*.json")):
        seeds.update(read(path)["seeds"])
    return seeds


def check(seeds, role):
    """Fail closed on any training/development/final overlap."""
    seeds = set(int(seed) for seed in seeds)
    blocked = protected()
    if role == "training":
        assert seeds <= training_pool(), "training seeds must come from the registered training pool"
        assert seeds.isdisjoint(development_roots() | retire_roots() | registry_seeds()), \
            "training seeds collide with development roots, a retired panel or a real panel"
        return {"role": role, "training_pool_size": len(training_pool()),
                "expanded_pool": sorted([min(training_pool()), max(training_pool())]),
                "exposed_training_cohorts": "wide 40080-40111 and replication 40200-40231 are training-only"}
    if role == "development":
        roots = development_roots()
        assert seeds <= roots, f"development seeds outside the protocol roots: {sorted(seeds - roots)}"
        return {"role": role, "protocol_roots": sorted(roots), "used": sorted(seeds)}
    if role == "final":
        panels = retire_roots()
        assert seeds.isdisjoint(blocked | training_pool() | panels), "final seeds overlap a prior exposure"
        return {"role": role, "retired_panels": sorted(panels)}
    raise ValueError(f"unknown seed role: {role}")
