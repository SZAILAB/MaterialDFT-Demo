from __future__ import annotations

import math
from collections.abc import Callable

from scipy.integrate import quad


PI = math.pi
RY_TO_EV = 13.605826
AUTO_A = 0.529177249
HARTREE_KERNEL_SCALE = 2.0 * RY_TO_EV * AUTO_A * 4.0 * PI


def log_grid(r_min: float, r_max: float, n: int) -> list[float]:
    step = math.log(r_max / r_min) / float(n - 1)
    return [r_min * math.exp(step * i) for i in range(n)]


def simpson_log_weights(radial_grid: list[float]) -> list[float]:
    n = len(radial_grid)
    h = math.log(radial_grid[-1] / radial_grid[0]) / float(n - 1)
    weights = [0.0] * n
    for k in range(n - 1, 1, -2):
        weights[k] += radial_grid[k] * h / 3.0
        weights[k - 1] = 4.0 * radial_grid[k - 1] * h / 3.0
        weights[k - 2] += radial_grid[k - 2] * h / 3.0
    return weights


def cumulative_log_simpson(values: list[float], h: float) -> list[float]:
    n = len(values)
    cumulative = [0.0] * n
    h3 = h / 3.0
    for i in range(2, n, 2):
        cumulative[i] = (
            cumulative[i - 2]
            + h3 * (values[i - 2] + 4.0 * values[i - 1] + values[i])
        )
        cumulative[i - 1] = (
            cumulative[i - 2]
            + h3 * (1.25 * values[i - 2] + 2.0 * values[i - 1] - 0.25 * values[i])
        )
    if n % 2 == 0 and n >= 3:
        cumulative[n - 1] = (
            cumulative[n - 3]
            + h3 * (values[n - 3] + 4.0 * values[n - 2] + values[n - 1])
        )
    return cumulative


def suffix_log_integral(values: list[float], h: float) -> list[float]:
    reversed_cumulative = cumulative_log_simpson(list(reversed(values)), h)
    n = len(values)
    return [reversed_cumulative[n - 1 - i] for i in range(n)]


def radial_poisson_potential(
    angular_l: int,
    radial_grid: list[float],
    raw_rho: list[float],
) -> tuple[list[float], float]:
    h = math.log(radial_grid[-1] / radial_grid[0]) / float(len(radial_grid) - 1)
    r_power_l = [r**angular_l for r in radial_grid]
    inner_integrand = [
        raw_rho[i] * r_power_l[i] * radial_grid[i] for i in range(len(radial_grid))
    ]
    outer_integrand = [raw_rho[i] / r_power_l[i] for i in range(len(radial_grid))]
    inner_tail = suffix_log_integral(inner_integrand, h)
    outer = suffix_log_integral(outer_integrand, h)
    total_inner = inner_tail[0]
    scale = HARTREE_KERNEL_SCALE / float(2 * angular_l + 1)
    potential = []
    for i, r in enumerate(radial_grid):
        inner = total_inner - inner_tail[i]
        potential.append((outer[i] * r_power_l[i] + inner / (r * r_power_l[i])) * scale)
    weights = simpson_log_weights(radial_grid)
    energy = sum(potential[i] * raw_rho[i] * weights[i] for i in range(len(radial_grid)))
    return potential, energy


def continuum_potential(
    angular_l: int,
    r: float,
    r_min: float,
    r_max: float,
    raw_density: Callable[[float], float],
) -> float:
    inner, _ = quad(
        lambda rp: raw_density(rp) * rp**angular_l,
        r_min,
        r,
        epsabs=1.0e-12,
        epsrel=1.0e-12,
        limit=200,
    )
    outer, _ = quad(
        lambda rp: raw_density(rp) * rp ** (-angular_l - 1),
        r,
        r_max,
        epsabs=1.0e-12,
        epsrel=1.0e-12,
        limit=200,
    )
    return (
        r**angular_l * outer + inner / r ** (angular_l + 1)
    ) * HARTREE_KERNEL_SCALE / float(2 * angular_l + 1)


def continuum_energy(
    angular_l: int,
    r_min: float,
    r_max: float,
    raw_density: Callable[[float], float],
) -> float:
    energy, _ = quad(
        lambda r: raw_density(r)
        * continuum_potential(angular_l, r, r_min, r_max, raw_density),
        r_min,
        r_max,
        epsabs=1.0e-8,
        epsrel=1.0e-8,
        limit=100,
    )
    return energy


def check_case(angular_l: int, n: int) -> tuple[float, float]:
    r_min = 1.0e-3
    r_max = 25.0
    radial_grid = log_grid(r_min, r_max, n)
    alpha = 0.8 + 0.1 * angular_l

    def raw_density(r: float) -> float:
        return r ** (angular_l + 2) * math.exp(-alpha * r)

    raw_rho = [raw_density(r) for r in radial_grid]
    potential, energy = radial_poisson_potential(angular_l, radial_grid, raw_rho)
    sample_indices = [n // 10, n // 4, n // 2, 3 * n // 4, 9 * n // 10]
    potential_error = max(
        abs(
            potential[i]
            - continuum_potential(angular_l, radial_grid[i], r_min, r_max, raw_density)
        )
        for i in sample_indices
    )
    reference_energy = continuum_energy(angular_l, r_min, r_max, raw_density)
    relative_energy_error = abs(energy - reference_energy) / max(1.0, abs(reference_energy))
    return potential_error, relative_energy_error


def main() -> None:
    potential_errors = {}
    energy_errors = {}
    for angular_l in range(4):
        for n in (201, 401, 801):
            potential_error, energy_error = check_case(angular_l, n)
            potential_errors[(angular_l, n)] = potential_error
            energy_errors[(angular_l, n)] = energy_error

    for angular_l in range(4):
        coarse = potential_errors[(angular_l, 201)]
        medium = potential_errors[(angular_l, 401)]
        fine = potential_errors[(angular_l, 801)]
        if not (fine < medium < coarse):
            raise AssertionError(
                f"L={angular_l}: potential error did not decrease: "
                f"201={coarse:.6e}, 401={medium:.6e}, 801={fine:.6e}"
            )
        if fine > 5.0e-6:
            raise AssertionError(f"L={angular_l}: fine-grid potential error {fine:.6e}")
        if energy_errors[(angular_l, 801)] > 5.0e-8:
            raise AssertionError(
                f"L={angular_l}: fine-grid relative energy error "
                f"{energy_errors[(angular_l, 801)]:.6e}"
            )

    max_potential_error = max(potential_errors[(angular_l, 801)] for angular_l in range(4))
    max_energy_error = max(energy_errors[(angular_l, 801)] for angular_l in range(4))
    print("G016a radial Poisson multipole verification")
    print("cases=L0..L3 exponential raw densities on log grids n=201,401,801")
    print(f"max_abs_potential_error_n801={max_potential_error:.6e}")
    print(f"max_rel_energy_error_n801={max_energy_error:.6e}")
    print("PASS")


if __name__ == "__main__":
    main()
