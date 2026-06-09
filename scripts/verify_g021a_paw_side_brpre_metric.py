#!/usr/bin/env python3
"""Verify the clean-room Kerker / PAW-side BRPRE metric surface."""

from __future__ import annotations

import math


def main() -> int:
    import materialdft_cpp_core

    result = materialdft_cpp_core.test_paw_side_brpre_metric_surface(
        [
            [4.2, 0.0, 0.0],
            [0.0, 4.7, 0.0],
            [0.0, 0.0, 5.1],
        ],
        ecut_ev=300.0,
        mix_grid=(5, 4, 6),
        n_paw=3,
        bmix_ang_inv=1.2,
        metric_cap=50.0,
    )
    if result["status"] != "implemented":
        raise AssertionError("metric surface is not implemented")

    q02 = float(result["q0_bohr_inv"]) ** 2
    floor = float(result["positive_g2_floor"])
    cap = float(result["metric_cap"])
    max_abs_diff = 0.0
    zero_seen = False
    positive_seen = False
    for item in result["charge_points"]:
        g2 = float(item["g2_bohr_inv_sq"])
        pre = float(item["preconditioner"])
        metric = float(item["metric"])
        if not all(math.isfinite(value) for value in (g2, pre, metric)):
            raise AssertionError("non-finite charge metric entry")
        if g2 <= 1.0e-14:
            zero_seen = True
            expected_pre = 1.0
            expected_metric = 1.0
        else:
            positive_seen = True
            expected_pre = g2 / (g2 + q02)
            g2_eff = max(g2, floor)
            expected_metric = min(cap, (g2_eff + q02) / g2_eff)
        max_abs_diff = max(max_abs_diff, abs(pre - expected_pre), abs(metric - expected_metric))
    if not zero_seen or not positive_seen:
        raise AssertionError("surface did not cover zero and positive reciprocal points")
    if max_abs_diff > 1.0e-12:
        raise AssertionError(f"metric formula mismatch {max_abs_diff:.3e}")
    if list(result["paw_tail_metric"]) != [1.0, 1.0, 1.0]:
        raise AssertionError("PAW-side unit tail metric mismatch")

    print("G021a PAW-side BRPRE metric verification")
    print("covered=cpp-surface,kerker-preconditioner,inverse-metric,zero-G,PAW-tail")
    print(f"max_abs_diff={max_abs_diff:.17e}")
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
