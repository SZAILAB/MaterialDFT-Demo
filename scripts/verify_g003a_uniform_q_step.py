from __future__ import annotations

from dataclasses import dataclass
from math import isclose


Q0_TOL = 1.0e-14


@dataclass(frozen=True)
class PredicateResult:
    accepted: bool
    dq_out: float


def predicate_first_difference(q_grid: list[float], dq_initial: float = -999.0) -> PredicateResult:
    dq_out = dq_initial
    if len(q_grid) < 4:
        return PredicateResult(False, dq_out)
    if abs(q_grid[0]) > Q0_TOL:
        return PredicateResult(False, dq_out)
    dq = q_grid[1] - q_grid[0]
    if not dq > 0.0:
        return PredicateResult(False, dq_out)
    tol = max(1.0e-14, abs(dq) * 1.0e-10)
    expected = dq
    for value in q_grid[1:]:
        if abs(value - expected) > tol:
            return PredicateResult(False, dq_out)
        expected += dq
    return PredicateResult(True, dq)


def oracle_arithmetic_progression(q_grid: list[float], dq_initial: float = -999.0) -> PredicateResult:
    dq_out = dq_initial
    if len(q_grid) < 4:
        return PredicateResult(False, dq_out)
    if abs(q_grid[0]) > Q0_TOL:
        return PredicateResult(False, dq_out)
    dq = q_grid[1] - q_grid[0]
    if dq <= 0.0:
        return PredicateResult(False, dq_out)
    tol = max(1.0e-14, abs(dq) * 1.0e-10)
    for index, value in enumerate(q_grid):
        if abs(value - (q_grid[0] + float(index) * dq)) > tol:
            return PredicateResult(False, dq_out)
    return PredicateResult(True, dq)


def assert_case(name: str, q_grid: list[float], expected_accept: bool) -> None:
    candidate = predicate_first_difference(q_grid)
    oracle = oracle_arithmetic_progression(q_grid)
    if candidate != oracle:
        raise AssertionError(f"{name}: candidate={candidate} oracle={oracle}")
    if candidate.accepted is not expected_accept:
        raise AssertionError(f"{name}: accepted={candidate.accepted}, expected={expected_accept}")
    if candidate.accepted:
        expected_dq = q_grid[1] - q_grid[0]
        if not isclose(candidate.dq_out, expected_dq, rel_tol=0.0, abs_tol=0.0):
            raise AssertionError(f"{name}: dq_out={candidate.dq_out}, expected={expected_dq}")
    elif candidate.dq_out != -999.0:
        raise AssertionError(f"{name}: dq_out changed on rejection: {candidate.dq_out}")


def main() -> None:
    dq = 0.125
    tol = max(1.0e-14, dq * 1.0e-10)
    cases = [
        ("uniform_zero_start", [0.0, dq, 2.0 * dq, 3.0 * dq, 4.0 * dq], True),
        ("uniform_tiny_q0", [0.5e-14, dq + 0.5e-14, 2.0 * dq + 0.5e-14, 3.0 * dq + 0.5e-14], True),
        ("q0_offset_rejected", [2.0e-14, dq + 2.0e-14, 2.0 * dq + 2.0e-14, 3.0 * dq + 2.0e-14], False),
        ("short_grid_rejected", [0.0, dq, 2.0 * dq], False),
        ("zero_step_rejected", [0.0, 0.0, 0.0, 0.0], False),
        ("negative_step_rejected", [0.0, -dq, -2.0 * dq, -3.0 * dq], False),
        ("interior_perturbation_rejected", [0.0, dq, 2.0 * dq + 1.1 * tol, 3.0 * dq, 4.0 * dq], False),
        ("interior_perturbation_within_tolerance", [0.0, dq, 2.0 * dq + 0.5 * tol, 3.0 * dq, 4.0 * dq], True),
        ("cumulative_per_step_drift_rejected", [0.0, 1.0] + [float(i) + float(i - 1) * 0.5e-10 for i in range(2, 20)], False),
        ("large_dq_relative_tolerance", [0.0, 10.0, 20.0 + 0.5e-9, 30.0, 40.0], True),
    ]

    for name, q_grid, expected in cases:
        assert_case(name, q_grid, expected)

    print("G003a uniform q-step verification")
    print(f"cases={len(cases)}")
    print("covered=uniform,q0-offset,short,zero-step,negative-step,interior-perturbation,tolerance-boundary,cumulative-drift,dq_out")
    print("PASS")


if __name__ == "__main__":
    main()
