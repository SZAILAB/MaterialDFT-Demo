from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable


Vec3 = list[float]
Mat3 = list[list[float]]


def _wrap01(x: float) -> float:
    y = x % 1.0
    if y < 0.0:
        y += 1.0
    return y


def _periodic_delta(a: float, b: float) -> float:
    d = a - b
    return d - round(d)


def _periodic_close(a: Vec3, b: Vec3, tol: float) -> bool:
    return (
        abs(_periodic_delta(a[0], b[0])) <= tol
        and abs(_periodic_delta(a[1], b[1])) <= tol
        and abs(_periodic_delta(a[2], b[2])) <= tol
    )


def _canonicalize_bz_component(x: float) -> float:
    y = ((x + 0.5) % 1.0) - 0.5
    if abs(y) < 1.0e-12:
        return 0.0
    if abs(y + 0.5) < 1.0e-12:
        return 0.5
    return y


def _canonicalize_kpoint(k: Vec3) -> Vec3:
    return [_canonicalize_bz_component(v) for v in k]


def _negative_component_count(k: Vec3) -> int:
    return sum(1 for v in k if v < -1.0e-12)


def _better_ibz_representative(candidate: Vec3, current: Vec3) -> bool:
    cand = _canonicalize_kpoint(candidate)
    cur = _canonicalize_kpoint(current)

    neg_c = _negative_component_count(cand)
    neg_r = _negative_component_count(cur)
    if neg_c != neg_r:
        return neg_c < neg_r

    for d in range(3):
        if abs(cand[d] - cur[d]) > 1.0e-12:
            return cand[d] > cur[d]
    return False


def _ibz_sort_key(k: Vec3) -> tuple[float, float, float, float]:
    kp = _canonicalize_kpoint(k)
    return (
        float(_negative_component_count(kp)),
        round(kp[2], 12),
        round(kp[1], 12),
        round(kp[0], 12),
    )


def _matmul3(a: Mat3, b: Mat3) -> Mat3:
    out: Mat3 = [[0.0, 0.0, 0.0] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]
    return out


def _matvec3(a: Mat3, v: Vec3) -> Vec3:
    return [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]


def _transpose3(a: Mat3) -> Mat3:
    return [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]


def _det3(a: Mat3) -> float:
    return (
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    )


def _inverse3(a: Mat3) -> Mat3:
    c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1]
    c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0])
    c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0]
    c10 = -(a[0][1] * a[2][2] - a[0][2] * a[2][1])
    c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0]
    c12 = -(a[0][0] * a[2][1] - a[0][1] * a[2][0])
    c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1]
    c21 = -(a[0][0] * a[1][2] - a[0][2] * a[1][0])
    c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02
    if abs(det) <= 1.0e-18:
        raise ValueError("singular 3x3 matrix")
    inv_det = 1.0 / det
    return [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ]


def _to_col_matrix(row_lattice: Mat3) -> Mat3:
    return _transpose3(row_lattice)


def _max_abs_diff(a: Mat3, b: Mat3) -> float:
    return max(abs(a[i][j] - b[i][j]) for i in range(3) for j in range(3))


def _canonical_k_component(x: float) -> float:
    y = ((x + 0.5) % 1.0) - 0.5
    if abs(y) < 1.0e-12:
        return 0.0
    if abs(y + 0.5) < 1.0e-12:
        return 0.5
    return y


def monkhorst_pack_grid(grid: list[int], shift: list[float]) -> tuple[list[Vec3], list[float]]:
    if len(grid) != 3 or len(shift) != 3:
        raise ValueError("grid and shift must both have length 3")
    if any(g <= 0 for g in grid):
        raise ValueError("grid entries must be positive")

    points: list[Vec3] = []
    n_total = grid[0] * grid[1] * grid[2]
    weight = 1.0 / float(n_total)
    for i in range(grid[0]):
        for j in range(grid[1]):
            for k in range(grid[2]):
                frac = [
                    (float(i) + shift[0] + 0.5 * (1.0 - float(grid[0]))) / float(grid[0]),
                    (float(j) + shift[1] + 0.5 * (1.0 - float(grid[1]))) / float(grid[1]),
                    (float(k) + shift[2] + 0.5 * (1.0 - float(grid[2]))) / float(grid[2]),
                ]
                points.append([_canonical_k_component(frac[0]), _canonical_k_component(frac[1]), _canonical_k_component(frac[2])])
    return points, [weight] * n_total


def _det_int(rot: tuple[int, ...]) -> int:
    a00, a01, a02, a10, a11, a12, a20, a21, a22 = rot
    return (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )


_CANDIDATE_ROTATIONS: list[Mat3] | None = None


def _candidate_integer_rotations() -> list[Mat3]:
    global _CANDIDATE_ROTATIONS
    if _CANDIDATE_ROTATIONS is not None:
        return _CANDIDATE_ROTATIONS
    out: list[Mat3] = []
    for entries in product((-1, 0, 1), repeat=9):
        det = _det_int(entries)
        if abs(det) != 1:
            continue
        out.append(
            [
                [float(entries[0]), float(entries[1]), float(entries[2])],
                [float(entries[3]), float(entries[4]), float(entries[5])],
                [float(entries[6]), float(entries[7]), float(entries[8])],
            ]
        )
    _CANDIDATE_ROTATIONS = out
    return out


@dataclass(frozen=True)
class SymmetryOperation:
    rot_frac: Mat3
    translation_frac: Vec3
    cart_rotation: Mat3
    permutation: list[int]


@dataclass(frozen=True)
class SymmetryInfo:
    operations: list[SymmetryOperation]
    equivalent_groups: list[list[int]]


def _atomic_permutation_for_rotation(
    rot: Mat3,
    elements: list[str],
    frac_positions: list[Vec3],
    tol_frac: float,
) -> tuple[Vec3, list[int]] | None:
    n_atoms = len(frac_positions)
    if n_atoms == 0:
        return None

    ref = 0
    candidate_refs = [idx for idx, e in enumerate(elements) if e == elements[ref]]
    for j_ref in candidate_refs:
        rot_ref = _matvec3(rot, frac_positions[ref])
        t = [_wrap01(frac_positions[j_ref][d] - rot_ref[d]) for d in range(3)]

        used = [False] * n_atoms
        perm = [-1] * n_atoms
        ok = True
        for i in range(n_atoms):
            mapped = [_wrap01(x) for x in _vec_add(_matvec3(rot, frac_positions[i]), t)]
            match = -1
            for j in range(n_atoms):
                if used[j] or elements[j] != elements[i]:
                    continue
                if _periodic_close(mapped, frac_positions[j], tol_frac):
                    match = j
                    break
            if match < 0:
                ok = False
                break
            used[match] = True
            perm[i] = match
        if ok:
            return t, perm
    return None


def _vec_add(a: Vec3, b: Vec3) -> Vec3:
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def _build_equivalent_groups(permutations: Iterable[list[int]], n_atoms: int) -> list[list[int]]:
    parent = list(range(n_atoms))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    for perm in permutations:
        for i, j in enumerate(perm):
            union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n_atoms):
        root = find(i)
        groups.setdefault(root, []).append(i)
    return [sorted(g) for g in groups.values()]


def detect_symmetry_operations(
    lattice_ang: Mat3,
    elements: list[str],
    frac_positions: list[Vec3],
    *,
    tol_metric: float = 1.0e-8,
    tol_frac: float = 1.0e-5,
) -> SymmetryInfo:
    if len(frac_positions) != len(elements):
        raise ValueError("elements and frac_positions size mismatch")
    if len(lattice_ang) != 3 or any(len(row) != 3 for row in lattice_ang):
        raise ValueError("lattice_ang must be a 3x3 matrix")

    a = lattice_ang
    a_col = _to_col_matrix(a)
    a_col_inv = _inverse3(a_col)
    g = _matmul3(a, _transpose3(a))
    operations: list[SymmetryOperation] = []
    seen_keys: set[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = set()

    for rot in _candidate_integer_rotations():
        rot_t = _transpose3(rot)
        lhs = _matmul3(_matmul3(rot_t, g), rot)
        if _max_abs_diff(lhs, g) > tol_metric:
            continue
        maybe_perm = _atomic_permutation_for_rotation(rot, elements, frac_positions, tol_frac)
        if maybe_perm is None:
            continue
        t, perm = maybe_perm
        key = (
            tuple(int(round(rot[0][j])) for j in range(3)),
            tuple(int(round(rot[1][j])) for j in range(3)),
            tuple(int(round(rot[2][j])) for j in range(3)),
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        cart_rot = _matmul3(_matmul3(a_col, rot), a_col_inv)
        operations.append(
            SymmetryOperation(
                rot_frac=rot,
                translation_frac=t,
                cart_rotation=cart_rot,
                permutation=perm,
            )
        )

    if not operations:
        identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        operations = [
            SymmetryOperation(
                rot_frac=identity,
                translation_frac=[0.0, 0.0, 0.0],
                cart_rotation=identity,
                permutation=list(range(len(frac_positions))),
            )
        ]

    groups = _build_equivalent_groups((op.permutation for op in operations), len(frac_positions))
    return SymmetryInfo(operations=operations, equivalent_groups=groups)


@dataclass(frozen=True)
class IbzMap:
    ibz_points: list[Vec3]
    ibz_weights: list[float]
    full_to_ibz: list[int]


def reduce_kmesh_to_ibz(
    kpoints_frac: list[Vec3],
    weights: list[float],
    operations: list[SymmetryOperation],
    *,
    include_time_reversal: bool,
    tol: float = 1.0e-8,
) -> IbzMap:
    if len(kpoints_frac) != len(weights):
        raise ValueError("kpoints and weights size mismatch")
    n_k = len(kpoints_frac)
    if n_k == 0:
        return IbzMap(ibz_points=[], ibz_weights=[], full_to_ibz=[])

    unassigned = set(range(n_k))
    full_to_ibz = [-1] * n_k
    ibz_points: list[Vec3] = []
    ibz_weights: list[float] = []

    def equivalent(i: int, j: int) -> bool:
        kj = kpoints_frac[j]
        ki = kpoints_frac[i]
        for op in operations:
            k_rot = _matvec3(_transpose3(op.rot_frac), ki)
            k_rot = [((x + 0.5) % 1.0) - 0.5 for x in k_rot]
            if _periodic_close(k_rot, kj, tol):
                return True
            if include_time_reversal:
                k_tr = [(((-x) + 0.5) % 1.0) - 0.5 for x in k_rot]
                if _periodic_close(k_tr, kj, tol):
                    return True
        return False

    while unassigned:
        i0 = min(unassigned)
        cls: list[int] = []
        for j in sorted(unassigned):
            if equivalent(i0, j):
                cls.append(j)
        idx_ibz = len(ibz_points)
        best_frac = list(kpoints_frac[i0])
        for j in cls:
            full_to_ibz[j] = idx_ibz
            unassigned.discard(j)
            if _better_ibz_representative(kpoints_frac[j], best_frac):
                best_frac = list(kpoints_frac[j])
        ibz_points.append(_canonicalize_kpoint(best_frac))
        ibz_weights.append(sum(weights[j] for j in cls))

    weight_sum = sum(ibz_weights)
    if weight_sum > 0.0:
        ibz_weights = [w / weight_sum for w in ibz_weights]

    if len(ibz_points) > 1:
        perm = sorted(range(len(ibz_points)), key=lambda i: _ibz_sort_key(ibz_points[i]))
        old_to_new = [-1] * len(ibz_points)
        sorted_points: list[Vec3] = []
        sorted_weights: list[float] = []
        for new_idx, old_idx in enumerate(perm):
            old_to_new[old_idx] = new_idx
            sorted_points.append(ibz_points[old_idx])
            sorted_weights.append(ibz_weights[old_idx])
        full_to_ibz = [old_to_new[idx] if idx >= 0 else idx for idx in full_to_ibz]
        ibz_points = sorted_points
        ibz_weights = sorted_weights

    return IbzMap(ibz_points=ibz_points, ibz_weights=ibz_weights, full_to_ibz=full_to_ibz)


def symmetrize_forces(forces: list[Vec3], operations: list[SymmetryOperation]) -> list[Vec3]:
    n_atoms = len(forces)
    if n_atoms == 0 or not operations:
        return [list(f) for f in forces]
    accum = [[0.0, 0.0, 0.0] for _ in range(n_atoms)]
    n_ops = float(len(operations))
    for op in operations:
        c = op.cart_rotation
        for i, f in enumerate(forces):
            j = op.permutation[i]
            tf = _matvec3(c, f)
            accum[j][0] += tf[0]
            accum[j][1] += tf[1]
            accum[j][2] += tf[2]
    for j in range(n_atoms):
        accum[j][0] /= n_ops
        accum[j][1] /= n_ops
        accum[j][2] /= n_ops
    return accum


def symmetrize_stress(stress: Mat3, operations: list[SymmetryOperation]) -> Mat3:
    if not operations:
        return [[stress[i][j] for j in range(3)] for i in range(3)]
    accum: Mat3 = [[0.0, 0.0, 0.0] for _ in range(3)]
    n_ops = float(len(operations))
    for op in operations:
        c = op.cart_rotation
        transformed = _matmul3(_matmul3(c, stress), _transpose3(c))
        for i in range(3):
            for j in range(3):
                accum[i][j] += transformed[i][j]
    for i in range(3):
        for j in range(3):
            accum[i][j] /= n_ops
    return accum
