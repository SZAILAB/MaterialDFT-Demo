#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

#include <pybind11/complex.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "types.h"
#include "lattice.h"
#include "ewald.h"
#include "potential.h"

namespace py = pybind11;
using namespace pybind11::literals;

namespace {
constexpr double FORCE_HA_PER_BOHR_TO_EV_PER_ANG = materialdft::HA_TO_EV / materialdft::BOHR_TO_ANG;
constexpr double STRESS_HA_PER_BOHR3_TO_KBAR = 29421.02648438959;
}

// ---------------------------------------------------------------------------
// test_ewald_ion_ion: evaluate Ewald ion-ion energy, forces and optional stress.
// ---------------------------------------------------------------------------
py::dict test_ewald_ion_ion(
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    const py::list& ion_charges,
    bool compute_stress,
    double alpha_bohr_inv
) {
    if (py::len(atom_frac_positions) != py::len(ion_charges)) {
        throw std::invalid_argument("test_ewald_ion_ion: atom_frac_positions and ion_charges size mismatch");
    }

    materialdft::Mat3d R_ang;
    for (int r = 0; r < 3; ++r) {
        py::list row = py::cast<py::list>(lattice_ang[r]);
        for (int c = 0; c < 3; ++c) {
            R_ang[r][c] = py::cast<double>(row[c]);
        }
    }

    std::vector<materialdft::Vec3d> atoms_frac;
    atoms_frac.reserve(static_cast<std::size_t>(py::len(atom_frac_positions)));
    std::vector<double> charges;
    charges.reserve(static_cast<std::size_t>(py::len(ion_charges)));
    for (const auto& item : atom_frac_positions) {
        py::list p = py::cast<py::list>(item);
        atoms_frac.push_back(
            materialdft::Vec3d{
                py::cast<double>(p[0]),
                py::cast<double>(p[1]),
                py::cast<double>(p[2]),
            }
        );
    }
    for (const auto& item : ion_charges) {
        charges.push_back(py::cast<double>(item));
    }

    const materialdft::Lattice lattice = materialdft::Lattice::from_angstrom(R_ang);
    materialdft::EwaldOptions options;
    options.compute_stress = compute_stress;
    options.alpha_bohr_inv = alpha_bohr_inv;
    const auto ewald = materialdft::compute_ewald_ion_ion(lattice, atoms_frac, charges, options);

    py::list forces_ha_per_bohr;
    py::list forces_ev_per_a;
    for (const auto& f : ewald.forces_ha_per_bohr) {
        forces_ha_per_bohr.append(py::make_tuple(f[0], f[1], f[2]));
        forces_ev_per_a.append(py::make_tuple(
            f[0] * FORCE_HA_PER_BOHR_TO_EV_PER_ANG,
            f[1] * FORCE_HA_PER_BOHR_TO_EV_PER_ANG,
            f[2] * FORCE_HA_PER_BOHR_TO_EV_PER_ANG));
    }

    py::list stress_ha;
    py::list stress_kbar;
    for (int row = 0; row < 3; ++row) {
        py::list row_ha;
        py::list row_kbar;
        for (int col = 0; col < 3; ++col) {
            const double sigma = ewald.stress_ha_per_bohr3[col][row];
            row_ha.append(sigma);
            row_kbar.append(sigma * STRESS_HA_PER_BOHR3_TO_KBAR);
        }
        stress_ha.append(row_ha);
        stress_kbar.append(row_kbar);
    }

    py::dict result;
    result["energy_ha"] = ewald.energy_ha;
    result["energy_ev"] = ewald.energy_ha * materialdft::HA_TO_EV;
    result["alpha_bohr_inv"] = ewald.alpha_bohr_inv;
    result["n_real_terms"] = ewald.n_real_vectors;
    result["n_recip_terms"] = ewald.n_recip_vectors;
    result["forces_ha_per_bohr"] = forces_ha_per_bohr;
    result["forces_ev_per_a"] = forces_ev_per_a;
    result["stress_ha_per_bohr3"] = stress_ha;
    result["stress_kbar"] = stress_kbar;
    return result;
}

// ---------------------------------------------------------------------------
// test_hartree_kernel: apply V_H(G)=4πρ(G)/|G|² with G=0 convention
// ---------------------------------------------------------------------------
py::dict test_hartree_kernel(const py::list& rho_g_list, const py::list& g2_list) {
    std::vector<materialdft::Complex> rho_g;
    rho_g.reserve(static_cast<std::size_t>(py::len(rho_g_list)));
    for (const auto& item : rho_g_list) {
        rho_g.push_back(py::cast<std::complex<double>>(item));
    }

    std::vector<double> g2;
    g2.reserve(static_cast<std::size_t>(py::len(g2_list)));
    for (const auto& item : g2_list) {
        g2.push_back(py::cast<double>(item));
    }

    const auto v_h = materialdft::hartree_potential_g(rho_g, g2);

    py::list v_h_list;
    bool g0_zeroed = true;
    for (std::size_t i = 0; i < v_h.size(); ++i) {
        v_h_list.append(v_h[i]);
        if (g2[i] <= 1e-14 && std::abs(v_h[i]) > 1e-14) {
            g0_zeroed = false;
        }
    }

    py::dict result;
    result["v_h_g"] = v_h_list;
    result["g0_zeroed"] = g0_zeroed;
    return result;
}

// ---------------------------------------------------------------------------
// test_libxc_lda: evaluate LDA XC (if libxc enabled at build time)
// ---------------------------------------------------------------------------
py::dict test_libxc_lda(const py::list& rho_list) {
    py::dict result;
    const bool available = materialdft::libxc_available();
    result["available"] = available;
    if (!available) {
        result["reason"] = "MaterialDFT_USE_LIBXC=OFF at build time";
        return result;
    }

    std::vector<double> rho;
    rho.reserve(static_cast<std::size_t>(py::len(rho_list)));
    for (const auto& item : rho_list) {
        rho.push_back(py::cast<double>(item));
    }

    const auto xc = materialdft::evaluate_lda_xc_unpolarized(rho);
    result["functional"] = xc.functional_name;
    result["eps_xc_ha"] = xc.eps_xc_ha;
    result["v_xc_ha"] = xc.v_xc_ha;

    bool finite = true;
    for (double x : xc.eps_xc_ha) {
        if (!std::isfinite(x)) {
            finite = false;
            break;
        }
    }
    if (finite) {
        for (double x : xc.v_xc_ha) {
            if (!std::isfinite(x)) {
                finite = false;
                break;
            }
        }
    }
    result["all_finite"] = finite;
    result["n_points"] = static_cast<int>(rho.size());
    return result;
}
