#!/usr/bin/env python3
"""v8.26.0 URGENCY -- independent exact check of the one-sided Fisher p-values.

Uses ``fractions.Fraction`` + ``math.comb`` integer arithmetic (no lgamma, no
floating point accumulation) and compares against the evaluator's own
``fisher_greater``.
"""

import importlib.util
import pathlib
from fractions import Fraction
from math import comb

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
spec = importlib.util.spec_from_file_location("v8r0", REPO / "tools/rl/v8r0_urgency.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def exact_fisher_greater(a: int, b: int, c: int, d: int) -> Fraction:
    n1 = a + b
    n2 = c + d
    total = n1 + n2
    m_pos = a + c                       # successes in the pooled sample
    denominator = comb(total, n1)
    numerator = 0
    for x in range(a, min(n1, m_pos) + 1):
        numerator += comb(m_pos, x) * comb(total - m_pos, n1 - x)
    return Fraction(numerator, denominator)


CASES = [
    ("G1 d600 239/240 vs bar 237/240", 239, 1, 237, 3),
    ("G1 d900 146/240 vs bar 117/240", 146, 94, 117, 123),
    ("G1 d1200 34/240 vs bar 30/240", 34, 206, 30, 210),
    ("G2 d900 120/240 vs bar 117/240", 120, 120, 117, 123),
    ("G3 d600 232/240 vs bar 237/240", 232, 8, 237, 3),
    ("G3 d900 123/240 vs bar 117/240", 123, 117, 117, 123),
    ("G2 d1200 9/240 vs bar 30/240", 9, 231, 30, 210),
    ("G3 d1200 5/240 vs bar 30/240", 5, 235, 30, 210),
]

print(f"{'case':38s} {'exact':>14s} {'float(exact)':>14s} {'module':>14s} {'match':>6s}")
for label, a, b, c, d in CASES:
    exact = exact_fisher_greater(a, b, c, d)
    module_p = m.fisher_greater(a, b, c, d)["p_value"]
    value = float(exact)
    ok = abs(value - module_p) < 1e-12
    print(f"{label:38s} {str(exact)[:14]:>14s} {value:14.10f} "
          f"{module_p:14.10f} {str(ok):>6s}")
