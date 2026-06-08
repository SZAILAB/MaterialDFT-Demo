from __future__ import annotations

from dataclasses import dataclass
import math

import mpmath as mp


PI = math.pi
MP_PI = mp.pi
DENSITY_FLOOR = 1.0e-8
AUTO_A = 0.529177249
RY_TO_EV = 13.605826


@dataclass(frozen=True)
class Jet2:
    value: float
    first: float = 0.0
    second: float = 0.0

    def __add__(self, other: float | Jet2) -> Jet2:
        rhs = to_jet(other)
        return Jet2(self.value + rhs.value, self.first + rhs.first, self.second + rhs.second)

    __radd__ = __add__

    def __sub__(self, other: float | Jet2) -> Jet2:
        rhs = to_jet(other)
        return Jet2(self.value - rhs.value, self.first - rhs.first, self.second - rhs.second)

    def __rsub__(self, other: float | Jet2) -> Jet2:
        return to_jet(other).__sub__(self)

    def __neg__(self) -> Jet2:
        return Jet2(-self.value, -self.first, -self.second)

    def __mul__(self, other: float | Jet2) -> Jet2:
        rhs = to_jet(other)
        return Jet2(
            self.value * rhs.value,
            self.first * rhs.value + self.value * rhs.first,
            self.second * rhs.value + 2.0 * self.first * rhs.first + self.value * rhs.second,
        )

    __rmul__ = __mul__

    def __truediv__(self, other: float | Jet2) -> Jet2:
        return self * reciprocal(to_jet(other))

    def __rtruediv__(self, other: float | Jet2) -> Jet2:
        return to_jet(other).__truediv__(self)


def to_jet(value: float | Jet2) -> Jet2:
    if isinstance(value, Jet2):
        return value
    return Jet2(float(value))


def reciprocal(arg: Jet2) -> Jet2:
    inv = 1.0 / arg.value
    inv2 = inv * inv
    return Jet2(inv, -arg.first * inv2, 2.0 * arg.first * arg.first * inv2 * inv - arg.second * inv2)


def jet_log(arg: Jet2) -> Jet2:
    return Jet2(
        math.log(arg.value),
        arg.first / arg.value,
        arg.second / arg.value - arg.first * arg.first / (arg.value * arg.value),
    )


def jet_pow(arg: Jet2, exponent: float) -> Jet2:
    slope = exponent * arg.value ** (exponent - 1.0)
    curvature = exponent * (exponent - 1.0) * arg.value ** (exponent - 2.0)
    return Jet2(arg.value**exponent, slope * arg.first, slope * arg.second + curvature * arg.first * arg.first)


def rho_jet(rho: float) -> Jet2:
    rho_abs = abs(rho)
    differentiable = rho_abs > DENSITY_FLOOR
    return Jet2(max(rho_abs, DENSITY_FLOOR), 1.0 if differentiable else 0.0, 0.0)


def gcor_double(rtrs: Jet2) -> tuple[Jet2, Jet2]:
    a = 0.0310907
    a1 = 0.21370
    b1 = 7.5957
    b2 = 3.5876
    b3 = 1.6382
    b4 = 0.49294
    q0 = -2.0 * a * (1.0 + a1 * rtrs * rtrs)
    q1 = 2.0 * a * rtrs * (b1 + rtrs * (b2 + rtrs * (b3 + b4 * rtrs)))
    q2 = jet_log(1.0 + 1.0 / q1)
    gg = q0 * q2
    q3 = a * (b1 / rtrs + 2.0 * b2 + rtrs * (3.0 * b3 + 4.0 * b4 * rtrs))
    ggrs = -2.0 * a * a1 * q2 - q0 * q3 / (q1 * (1.0 + q1))
    return gg, ggrs


def lda_double_terms(rho: float) -> tuple[float, float, float, float]:
    density = rho_jet(rho)
    rs = jet_pow((3.0 / (4.0 * PI)) / density, 1.0 / 3.0) / AUTO_A
    eu, eurs = gcor_double(jet_pow(rs, 0.5))
    ex = -0.9163305865663 / rs
    vx = -1.2217741154217 / rs
    ec = 2.0 * eu
    vc = 2.0 * (eu - rs * eurs / 3.0)
    energy_density = (ex + ec) * density * RY_TO_EV
    potential = (vx + vc) * RY_TO_EV
    return energy_density.value, potential.value, potential.first, potential.second


def mp_gcor(rtrs: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
    a = mp.mpf("0.0310907")
    a1 = mp.mpf("0.21370")
    b1 = mp.mpf("7.5957")
    b2 = mp.mpf("3.5876")
    b3 = mp.mpf("1.6382")
    b4 = mp.mpf("0.49294")
    q0 = -2 * a * (1 + a1 * rtrs * rtrs)
    q1 = 2 * a * rtrs * (b1 + rtrs * (b2 + rtrs * (b3 + b4 * rtrs)))
    q2 = mp.log(1 + 1 / q1)
    gg = q0 * q2
    q3 = a * (b1 / rtrs + 2 * b2 + rtrs * (3 * b3 + 4 * b4 * rtrs))
    ggrs = -2 * a * a1 * q2 - q0 * q3 / (q1 * (1 + q1))
    return gg, ggrs


def mp_energy_density_unclipped(rho: mp.mpf) -> mp.mpf:
    rs = ((mp.mpf("3") / (4 * MP_PI)) / rho) ** (mp.mpf(1) / 3) / mp.mpf(str(AUTO_A))
    eu, _ = mp_gcor(mp.sqrt(rs))
    ex = -mp.mpf("0.9163305865663") / rs
    return (ex + 2 * eu) * rho * mp.mpf(str(RY_TO_EV))


def mp_potential_unclipped(rho: mp.mpf) -> mp.mpf:
    rs = ((mp.mpf("3") / (4 * MP_PI)) / rho) ** (mp.mpf(1) / 3) / mp.mpf(str(AUTO_A))
    eu, eurs = mp_gcor(mp.sqrt(rs))
    vx = -mp.mpf("1.2217741154217") / rs
    vc = 2 * (eu - rs * eurs / 3)
    return (vx + vc) * mp.mpf(str(RY_TO_EV))


def mp_terms(rho: float) -> tuple[float, float, float, float]:
    if abs(rho) <= DENSITY_FLOOR:
        rho_floor = mp.mpf(str(DENSITY_FLOOR))
        return (
            float(mp_energy_density_unclipped(rho_floor)),
            float(mp_potential_unclipped(rho_floor)),
            0.0,
            0.0,
        )
    rho_mp = mp.mpf(str(abs(rho)))
    return (
        float(mp_energy_density_unclipped(rho_mp)),
        float(mp_potential_unclipped(rho_mp)),
        float(mp.diff(mp_potential_unclipped, rho_mp)),
        float(mp.diff(mp_potential_unclipped, rho_mp, 2)),
    )


def relative_error(actual: float, expected: float) -> float:
    scale = max(1.0, abs(expected))
    return abs(actual - expected) / scale


def main() -> None:
    mp.mp.dps = 90
    density_cases = [1.0e-10, 1.0e-8, 1.0001e-8, 3.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 0.1, 1.0, 5.0]
    max_energy_abs = 0.0
    max_potential_abs = 0.0
    max_dv_abs_well_conditioned = 0.0
    max_d2v_abs_well_conditioned = 0.0
    max_derivative_rel = 0.0
    floor_derivatives_zero = True

    for rho in density_cases:
        actual = lda_double_terms(rho)
        expected = mp_terms(rho)
        max_energy_abs = max(max_energy_abs, abs(actual[0] - expected[0]))
        max_potential_abs = max(max_potential_abs, abs(actual[1] - expected[1]))
        max_derivative_rel = max(
            max_derivative_rel,
            relative_error(actual[2], expected[2]),
            relative_error(actual[3], expected[3]),
        )
        if rho >= 1.0e-2:
            max_dv_abs_well_conditioned = max(max_dv_abs_well_conditioned, abs(actual[2] - expected[2]))
        if rho >= 1.0e-1:
            max_d2v_abs_well_conditioned = max(max_d2v_abs_well_conditioned, abs(actual[3] - expected[3]))
        if rho <= DENSITY_FLOOR:
            floor_derivatives_zero = floor_derivatives_zero and actual[2] == 0.0 and actual[3] == 0.0

    print("G013b LDA derivative verification")
    print(f"density_cases={density_cases}")
    print(f"max_abs_energy_density_ev_ang3={max_energy_abs:.17e}")
    print(f"max_abs_potential_ev={max_potential_abs:.17e}")
    print(f"max_abs_dv_drho_well_conditioned={max_dv_abs_well_conditioned:.17e}")
    print(f"max_abs_d2v_drho2_well_conditioned={max_d2v_abs_well_conditioned:.17e}")
    print(f"max_relative_derivative_all={max_derivative_rel:.17e}")
    print(f"floor_derivatives_zero={floor_derivatives_zero}")

    if max(max_energy_abs, max_potential_abs, max_dv_abs_well_conditioned, max_d2v_abs_well_conditioned) > 1.0e-12:
        raise SystemExit("FAIL absolute threshold")
    if max_derivative_rel > 1.0e-12:
        raise SystemExit("FAIL derivative relative threshold")
    if not floor_derivatives_zero:
        raise SystemExit("FAIL floor derivative guard")
    print("PASS abs_threshold=1e-12 derivative_relative_threshold=1e-12")


if __name__ == "__main__":
    main()
