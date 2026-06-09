from __future__ import annotations


def candidate_size(n_projectors: int, multipole_lmax: int, term_rows: list[list[list[int]]]) -> int:
    if n_projectors <= 0:
        return 0
    highest_l = max(0, multipole_lmax)
    for row in term_rows:
        for column_terms in row:
            for angular_l in column_terms:
                highest_l = max(highest_l, angular_l)
    lm_basis_size = 0
    for angular_l in range(highest_l + 1):
        lm_basis_size += 2 * angular_l + 1
    return n_projectors * n_projectors * lm_basis_size


def oracle_size(n_projectors: int, multipole_lmax: int, term_rows: list[list[list[int]]]) -> int:
    if n_projectors <= 0:
        return 0
    discovered_l = max(
        [multipole_lmax, 0]
        + [angular_l for row in term_rows for column_terms in row for angular_l in column_terms]
    )
    lm_cardinality = (discovered_l + 1) * (discovered_l + 1)
    return n_projectors * n_projectors * lm_cardinality


def assert_case(
    name: str,
    n_projectors: int,
    multipole_lmax: int,
    term_rows: list[list[list[int]]],
    expected: int,
) -> None:
    candidate = candidate_size(n_projectors, multipole_lmax, term_rows)
    oracle = oracle_size(n_projectors, multipole_lmax, term_rows)
    if candidate != oracle:
        raise AssertionError(f"{name}: candidate={candidate}, oracle={oracle}")
    if candidate != expected:
        raise AssertionError(f"{name}: candidate={candidate}, expected={expected}")


def main() -> None:
    cases = [
        ("no_projectors", 0, 3, [[[4]]], 0),
        ("explicit_lmax_only", 2, 2, [], 2 * 2 * 9),
        ("term_discovers_larger_l", 3, 1, [[[0, 3], [1]], [[2]]], 3 * 3 * 16),
        ("empty_rows_keep_explicit_lmax", 1, 4, [[], [[]]], 25),
        ("negative_lmax_and_empty_terms", 2, -7, [], 2 * 2 * 1),
        ("negative_terms_ignored_by_nonnegative_floor", 2, -1, [[[-3], []]], 2 * 2 * 1),
        ("ragged_rows_with_l5", 4, 0, [[], [[1], [5, 2]], [[3]]], 4 * 4 * 36),
    ]
    for case in cases:
        assert_case(*case)

    print("G015a LM occupancy size verification")
    print(f"cases={len(cases)}")
    print("covered=no-projectors,explicit-lmax,term-discovered-lmax,empty-ragged-rows,negative-lmax")
    print("PASS")


if __name__ == "__main__":
    main()
