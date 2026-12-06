"""Final acceptance seeds must remain unexposed across concurrent training runs."""

from concurrent.futures import ThreadPoolExecutor
import json

from touhou_rl.training_arena.stability import EXPOSED_NON_FINAL_SEEDS, reserve_panel


def test_concurrent_panel_claims_are_disjoint_and_preserve_first_failed_claim(tmp_path):
    registry=tmp_path/"panels"
    first=reserve_panel(registry,"first.ts","first-sha","binary-sha")
    frozen=(registry/"panel-000.json").read_bytes()
    # A crash or failed score leaves this claim in place. Other trainers cannot reuse it.
    with ThreadPoolExecutor(max_workers=4) as pool:
        claims=list(pool.map(lambda i:reserve_panel(registry,f"policy-{i}.ts",str(i),"binary-sha"),range(8)))
    assert (registry/"panel-000.json").read_bytes()==frozen
    assert first["seeds"]==list(range(38000,38032))+list(range(38100,38132))
    all_claims=[first,*claims]
    all_seeds=[seed for claim in all_claims for seed in claim["seeds"]]
    assert len(all_seeds)==len(set(all_seeds))==9*64
    # Trial 2 overlaps training roots and trial 5 overlaps the timing screen.
    assert sorted(claim["trial"] for claim in all_claims)==[0, 1, 3, 4, *range(6, 11)]
    assert not (registry/"panel-002.json").exists()
    assert set(all_seeds).isdisjoint(EXPOSED_NON_FINAL_SEEDS)
    assert all(0<=seed<=65535 for seed in all_seeds)
    for path in registry.glob("panel-*.json"):
        row=json.loads(path.read_text())
        assert row["binary_sha256"]=="binary-sha"
