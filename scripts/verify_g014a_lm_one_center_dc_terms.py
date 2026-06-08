from __future__ import annotations

import math
from collections.abc import Callable

from scipy.integrate import quad

import materialdft_cpp_core


PI = math.pi
TOL = 1.0e-11


def log_simpson_integral(r: list[float], f: list[float]) -> float:
    h = math.log(r[-1] / r[0]) / float(len(r) - 1)
    n = len(r)
    y = [f[i] * r[i] for i in range(n)]
    intervals = n - 1
    simpson_intervals = intervals
    use_tail = False
    if simpson_intervals % 2:
        simpson_intervals -= 1
        use_tail = True
    total = y[0] + y[simpson_intervals]
    for i in range(1, simpson_intervals):
        total += (4.0 if i % 2 else 2.0) * y[i]
    value = h * total / 3.0
    if use_tail:
        value += 0.5 * h * (y[simpson_intervals] + y[simpson_intervals + 1])
    return value


def cumulative_log_simpson(r: list[float], f: list[float], suffix: bool) -> list[float]:
    h = math.log(r[-1] / r[0]) / float(len(r) - 1)
    y = [f[i] * r[i] for i in range(len(r))]
    if suffix:
        y = list(reversed(y))
    n = len(y)
    out = [0.0] * n
    h3 = h / 3.0
    for i in range(2, n, 2):
        out[i] = out[i - 2] + h3 * (y[i - 2] + 4.0 * y[i - 1] + y[i])
        out[i - 1] = out[i - 2] + h3 * (1.25 * y[i - 2] + 2.0 * y[i - 1] - 0.25 * y[i])
    if n % 2 == 0 and n >= 3:
        out[n - 1] = out[n - 3] + h3 * (y[n - 3] + 4.0 * y[n - 2] + y[n - 1])
    if suffix:
        out = list(reversed(out))
    return out


def lm_l_value(lm: int) -> int:
    angular_l = 0
    while (angular_l + 1) * (angular_l + 1) <= lm:
        angular_l += 1
    return angular_l


def hartree_potential_grid(
    r: list[float],
    density_lm: list[float],
    angular_l: int,
) -> list[float]:
    prefix_integrand = [density_lm[i] * r[i] ** (angular_l + 2) for i in range(len(r))]
    suffix_integrand = [density_lm[i] * r[i] ** (1 - angular_l) for i in range(len(r))]
    prefix = cumulative_log_simpson(r, prefix_integrand, suffix=False)
    suffix = cumulative_log_simpson(r, suffix_integrand, suffix=True)
    factor = 4.0 * PI / float(2 * angular_l + 1)
    potential = []
    for i, rr in enumerate(r):
        inner = prefix[i] / rr ** (angular_l + 1)
        outer = rr**angular_l * suffix[i]
        potential.append(factor * (inner + outer))
    return potential


def hartree_energy_grid(r: list[float], density_by_lm: list[list[float]]) -> float:
    total = 0.0
    for lm, density_lm in enumerate(density_by_lm):
        if max(abs(x) for x in density_lm) <= 1.0e-18:
            continue
        angular_l = lm_l_value(lm)
        potential = hartree_potential_grid(r, density_lm, angular_l)
        integrand = [0.5 * r[i] * r[i] * density_lm[i] * potential[i] for i in range(len(r))]
        total += log_simpson_integral(r, integrand)
    return total


def profile_density(name: str, side: str, anisotropy: float) -> list[tuple[int, Callable[[float], float]]]:
    if name == "gaussian":
        base = (
            (lambda rr: 0.19 * math.exp(-0.72 * rr * rr))
            if side == "ae"
            else (lambda rr: 0.14 * math.exp(-0.44 * rr * rr))
        )
    elif name == "exponential":
        base = (
            (lambda rr: 0.16 * math.exp(-1.35 * rr))
            if side == "ae"
            else (lambda rr: 0.11 * math.exp(-0.95 * rr))
        )
    elif name == "hydrogenic":
        base = (
            (lambda rr: 0.21 * math.exp(-2.0 * rr) * (1.0 + 0.25 * rr))
            if side == "ae"
            else (lambda rr: 0.13 * math.exp(-1.45 * rr) * (1.0 + 0.15 * rr))
        )
    else:
        raise ValueError(name)
    sqrt4pi = math.sqrt(4.0 * PI)
    return [
        (0, lambda rr, base=base: sqrt4pi * base(rr)),
        (1, lambda rr, base=base: anisotropy * sqrt4pi * base(rr)),
        (2, lambda rr, base=base: 0.5 * anisotropy * sqrt4pi * base(rr)),
    ]


def continuum_hartree_energy(
    r_min: float,
    r_max: float,
    density_terms: list[tuple[int, Callable[[float], float]]],
) -> float:
    def potential(angular_l: int, rho: Callable[[float], float], rr: float) -> float:
        inner, _ = quad(
            lambda rp: rho(rp) * rp ** (angular_l + 2),
            r_min,
            rr,
            epsabs=1.0e-11,
            epsrel=1.0e-11,
            limit=200,
        )
        outer, _ = quad(
            lambda rp: rho(rp) * rp ** (1 - angular_l),
            rr,
            r_max,
            epsabs=1.0e-11,
            epsrel=1.0e-11,
            limit=200,
        )
        return 4.0 * PI / float(2 * angular_l + 1) * (
            inner / rr ** (angular_l + 1) + rr**angular_l * outer
        )

    total = 0.0
    for angular_l, rho in density_terms:
        contribution, _ = quad(
            lambda rr: 0.5 * rr * rr * rho(rr) * potential(angular_l, rho, rr),
            r_min,
            r_max,
            epsabs=1.0e-8,
            epsrel=1.0e-8,
            limit=100,
        )
        total += contribution
    return total


def check_cpp_case(profile: str, anisotropy: float) -> tuple[float, float]:
    out = materialdft_cpp_core.test_paw_lm_one_center_dc_synthetic(profile, anisotropy)
    r = [float(x) for x in out["r_bohr"]]
    ae_lm = [[float(x) for x in row] for row in out["ae_lm"]]
    ps_lm = [[float(x) for x in row] for row in out["ps_lm"]]
    ae_hartree = hartree_energy_grid(r, ae_lm)
    ps_hartree = hartree_energy_grid(r, ps_lm)

    checks = {
        "ae_dc": (float(out["ae_dc_ha"]), -ae_hartree),
        "ps_dc": (float(out["ps_dc_ha"]), -ps_hartree),
        "ps_pawpsdc": (float(out["ps_pawpsdc_ha"]), ps_hartree),
        "ps_scalar_pawpsdc": (float(out["ps_scalar_pawpsdc_ha"]), ps_hartree),
        "ps_hartree_energy": (float(out["ps_hartree_energy_ha"]), ps_hartree),
        "ps_xc_energy": (float(out["ps_xc_energy_ha"]), 0.0),
        "ps_hartree_expectation": (float(out["ps_hartree_expectation_ha"]), 2.0 * ps_hartree),
        "ps_xc_expectation": (float(out["ps_xc_expectation_ha"]), 0.0),
        "ps_energy": (float(out["ps_energy_ha"]), ps_hartree),
        "ps_band_expectation": (float(out["ps_band_expectation_ha"]), 2.0 * ps_hartree),
    }
    max_abs = 0.0
    for name, (actual, expected) in checks.items():
        diff = abs(actual - expected)
        max_abs = max(max_abs, diff)
        if diff > TOL:
            raise AssertionError(
                f"{profile}/anisotropy={anisotropy}:{name}: actual={actual}, expected={expected}, diff={diff}"
            )

    continuum = continuum_hartree_energy(
        r[0],
        r[-1],
        profile_density(profile, "ae", anisotropy),
    )
    rel_continuum = abs(ae_hartree - continuum) / max(1.0, abs(continuum))
    return max_abs, rel_continuum


def main() -> None:
    max_cpp_formula_abs = 0.0
    max_continuum_rel = 0.0
    cases: list[str] = []
    for profile in ("gaussian", "exponential", "hydrogenic"):
        for anisotropy in (0.0, 0.18):
            max_abs, continuum_rel = check_cpp_case(profile, anisotropy)
            max_cpp_formula_abs = max(max_cpp_formula_abs, max_abs)
            max_continuum_rel = max(max_continuum_rel, continuum_rel)
            cases.append(f"{profile}:{anisotropy}")

    if max_continuum_rel > 1.0e-6:
        raise AssertionError(f"continuum relative error too large: {max_continuum_rel}")

    print("G014a LM one-center double-counting verification")
    print(f"cases={cases}")
    print("xc_functional=NONE isolates Hartree PAW double-counting formula")
    print(f"max_abs_cpp_vs_grid_formula_ha={max_cpp_formula_abs:.17e}")
    print(f"max_rel_grid_vs_scipy_quad_continuum={max_continuum_rel:.17e}")
    print("PASS cpp_formula_threshold=1e-11 continuum_rel_threshold=1e-6")


if __name__ == "__main__":
    main()
