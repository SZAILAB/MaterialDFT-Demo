#pragma once

#include "types.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace materialdft {

// Clean-room LDA kernel following the public Slater exchange + PW92
// unpolarized correlation surface archived under docs/kb_sources:
// libxc/lda_x.c, libxc/lda_c_pw.c, and the corresponding maple2c files.
constexpr double LDA_XC_DENSITY_FLOOR_ANG3 = 1.0e-8;

struct LdaPw92PointAng {
    double energy_density_ev_per_ang3 = 0.0;
    double potential_ev = 0.0;
    double d_potential_d_density_ev_ang3 = 0.0;
    double d2_potential_d_density2_ev_ang6 = 0.0;
    double density_eval_ang3 = 0.0;
};

namespace lda_xc_detail {

struct Jet2 {
    double value = 0.0;
    double first = 0.0;
    double second = 0.0;
};

inline Jet2 constant(double value) {
    return Jet2{value, 0.0, 0.0};
}

inline Jet2 operator+(const Jet2& a, const Jet2& b) {
    return Jet2{a.value + b.value, a.first + b.first, a.second + b.second};
}

inline Jet2 operator-(const Jet2& a, const Jet2& b) {
    return Jet2{a.value - b.value, a.first - b.first, a.second - b.second};
}

inline Jet2 operator-(const Jet2& a) {
    return Jet2{-a.value, -a.first, -a.second};
}

inline Jet2 operator*(const Jet2& a, const Jet2& b) {
    return Jet2{
        a.value * b.value,
        a.first * b.value + a.value * b.first,
        a.second * b.value + 2.0 * a.first * b.first + a.value * b.second};
}

inline Jet2 reciprocal(const Jet2& a) {
    const double inv = 1.0 / a.value;
    const double inv2 = inv * inv;
    return Jet2{
        inv,
        -a.first * inv2,
        2.0 * a.first * a.first * inv2 * inv - a.second * inv2};
}

inline Jet2 operator/(const Jet2& a, const Jet2& b) {
    return a * reciprocal(b);
}

inline Jet2 log(const Jet2& a) {
    return Jet2{
        std::log(a.value),
        a.first / a.value,
        a.second / a.value - a.first * a.first / (a.value * a.value)};
}

inline Jet2 pow(const Jet2& a, double exponent) {
    const double slope = exponent * std::pow(a.value, exponent - 1.0);
    const double curvature = exponent * (exponent - 1.0) * std::pow(a.value, exponent - 2.0);
    return Jet2{
        std::pow(a.value, exponent),
        slope * a.first,
        slope * a.second + curvature * a.first * a.first};
}

inline Jet2 density_variable_ang(double rho_ang3) {
    const double rho_abs = std::abs(rho_ang3);
    if (rho_abs <= LDA_XC_DENSITY_FLOOR_ANG3) {
        return Jet2{LDA_XC_DENSITY_FLOOR_ANG3, 0.0, 0.0};
    }
    return Jet2{rho_abs, 1.0, 0.0};
}

inline void pw92_gcor_unpolarized(const Jet2& rtrs, Jet2* gg, Jet2* ggrs) {
    const Jet2 a = constant(0.0310907);
    const Jet2 a1 = constant(0.21370);
    const Jet2 b1 = constant(7.5957);
    const Jet2 b2 = constant(3.5876);
    const Jet2 b3 = constant(1.6382);
    const Jet2 b4 = constant(0.49294);
    const Jet2 q0 = constant(-2.0) * a * (constant(1.0) + a1 * rtrs * rtrs);
    const Jet2 q1 =
        constant(2.0) * a * rtrs * (b1 + rtrs * (b2 + rtrs * (b3 + b4 * rtrs)));
    const Jet2 q2 = log(constant(1.0) + constant(1.0) / q1);
    *gg = q0 * q2;
    const Jet2 q3 =
        a * (b1 / rtrs + constant(2.0) * b2
             + rtrs * (constant(3.0) * b3 + constant(4.0) * b4 * rtrs));
    *ggrs = constant(-2.0) * a * a1 * q2 - q0 * q3 / (q1 * (constant(1.0) + q1));
}

} // namespace lda_xc_detail

inline LdaPw92PointAng evaluate_lda_pw92_unpolarized_ang(double rho_ang3) {
    using lda_xc_detail::Jet2;
    using lda_xc_detail::constant;
    using lda_xc_detail::density_variable_ang;
    using lda_xc_detail::pow;

    const Jet2 rho = density_variable_ang(rho_ang3);
    const Jet2 rs =
        pow((constant(3.0 / (4.0 * PI)) / rho), 1.0 / 3.0) / constant(BOHR_TO_ANG);
    Jet2 eu;
    Jet2 eurs;
    lda_xc_detail::pw92_gcor_unpolarized(pow(rs, 0.5), &eu, &eurs);

    const Jet2 ex = constant(-0.9163305865663) / rs;
    const Jet2 vx = constant(-1.2217741154217) / rs;
    const Jet2 ec = constant(2.0) * eu;
    const Jet2 vc = constant(2.0) * (eu - rs * eurs / constant(3.0));
    const Jet2 energy_density = (ex + ec) * rho * constant(RYDBERG_TO_EV);
    const Jet2 potential = (vx + vc) * constant(RYDBERG_TO_EV);

    return LdaPw92PointAng{
        energy_density.value,
        potential.value,
        potential.first,
        potential.second,
        rho.value};
}

inline void evaluate_lda_pw92_unpolarized_bohr(
    double rho_bohr3,
    double* eps_xc_ha,
    double* v_xc_ha
) {
    if (rho_bohr3 < 0.0) {
        throw std::invalid_argument("evaluate_lda_pw92_unpolarized_bohr: density must be non-negative");
    }
    const double bohr3_to_ang3 = BOHR_TO_ANG * BOHR_TO_ANG * BOHR_TO_ANG;
    const double rho_ang3 = rho_bohr3 / bohr3_to_ang3;
    const auto point = evaluate_lda_pw92_unpolarized_ang(rho_ang3);
    if (eps_xc_ha != nullptr) {
        *eps_xc_ha = (point.energy_density_ev_per_ang3 / point.density_eval_ang3) * EV_TO_HA;
    }
    if (v_xc_ha != nullptr) {
        *v_xc_ha = point.potential_ev * EV_TO_HA;
    }
}

} // namespace materialdft
