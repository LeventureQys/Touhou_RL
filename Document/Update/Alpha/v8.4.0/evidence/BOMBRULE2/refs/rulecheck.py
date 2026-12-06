#!/usr/bin/env python3
"""Offline unit check of v8.4.0's rule semantics (no engine).

Verifies prereg §1's six rules on ``rule_gate`` + ``rule_threshold`` alone, and
that the six pre-existing rules are untouched.  Exit 0 only if every expectation
holds.
"""
import importlib.util
import pathlib
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
spec = importlib.util.spec_from_file_location("v800_bomb", REPO / "tools/rl/v800_bomb.py")
m = importlib.util.module_from_spec(spec)
sys.modules["v800_bomb"] = m
spec.loader.exec_module(m)

fails = []


def expect(label, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'} {label}: got={got!r} want={want!r}")
    if not ok:
        fails.append(label)


# -- pre-existing rules: thresholds unchanged -------------------------------
for rule, want in (("none", None), ("r40", 40.0), ("r60", 60.0), ("r80", 80.0),
                   ("lethal3", 3.0), ("lethal5", 5.0)):
    expect(f"base {rule}", m.rule_threshold(rule), want)
expect("arm r80 -> A3", m.arm_of("r80"), "A3")
expect("arm lethal3 -> L1", m.arm_of("lethal3"), "L1")
for arm, rule in (("R0", "r80"), ("R1", "conserve"), ("R2", "delay200"),
                  ("R3", "double60"), ("R4", "wall"), ("R5", "staged")):
    expect(f"ARMS[{arm}]", m.ARMS[arm], rule)
expect("R0 named explicitly", m.resolve_arm("r80", "R0"), "R0")
expect("old rules never use rule_gate", "lethal3" in m.RULE2_RULES, False)

# -- R1 conserve ------------------------------------------------------------
g = lambda **kw: m.rule_gate(**kw)          # noqa: E731
expect("R1 bombs=3 thr", g(bomb_rule="conserve", decision=10, bombs_before=3,
                           player_x=100.0)["threshold_px"], 80.0)
expect("R1 bombs=2 thr", g(bomb_rule="conserve", decision=10, bombs_before=2,
                           player_x=100.0)["threshold_px"], 80.0)
expect("R1 bombs=1 thr", g(bomb_rule="conserve", decision=10, bombs_before=1,
                           player_x=100.0)["threshold_px"], 120.0)
# -- R2 delay200 ------------------------------------------------------------
expect("R2 decision=0 allowed", g(bomb_rule="delay200", decision=0, bombs_before=3,
                                  player_x=100.0)["decision_ok"], False)
expect("R2 decision=199 allowed", g(bomb_rule="delay200", decision=199,
                                    bombs_before=3, player_x=100.0)["decision_ok"],
       False)
expect("R2 decision=200 allowed", g(bomb_rule="delay200", decision=200,
                                    bombs_before=3, player_x=100.0)["decision_ok"],
       True)
expect("R2 thr 80", g(bomb_rule="delay200", decision=250, bombs_before=3,
                      player_x=100.0)["threshold_px"], 80.0)
# -- R3 double60 ------------------------------------------------------------
expect("R3 thr 60", g(bomb_rule="double60", decision=10, bombs_before=3,
                      player_x=100.0)["threshold_px"], 60.0)
# -- R4 wall ----------------------------------------------------------------
expect("R4 x=20 ok", g(bomb_rule="wall", decision=10, bombs_before=3,
                       player_x=20.0)["position_ok"], True)
expect("R4 x=59 ok", g(bomb_rule="wall", decision=10, bombs_before=3,
                       player_x=59.999)["position_ok"], True)
expect("R4 x=60 off", g(bomb_rule="wall", decision=10, bombs_before=3,
                        player_x=60.0)["position_ok"], False)
expect("R4 x=341 ok", g(bomb_rule="wall", decision=10, bombs_before=3,
                        player_x=341.0)["position_ok"], True)
expect("R4 x=340 off", g(bomb_rule="wall", decision=10, bombs_before=3,
                         player_x=340.0)["position_ok"], False)
expect("R4 thr 80", g(bomb_rule="wall", decision=10, bombs_before=3,
                      player_x=20.0)["threshold_px"], 80.0)
# -- R5 staged --------------------------------------------------------------
for bombs, want in ((3, 80.0), (2, 60.0), (1, 40.0)):
    expect(f"R5 bombs={bombs} thr", g(bomb_rule="staged", decision=10,
                                      bombs_before=bombs,
                                      player_x=100.0)["threshold_px"], want)

print(f"\n{len(fails)} failure(s)")
raise SystemExit(1 if fails else 0)
