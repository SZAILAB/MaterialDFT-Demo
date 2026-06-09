#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "types.h"
#include "lattice.h"
#include "pw_basis.h"
#include "kpoints.h"
#include "symmetry.h"
#include "fft3d.h"

namespace py = pybind11;
using namespace pybind11::literals;

py::dict core_info() {
  py::dict info;
  info["backend"] = "cpp_core";
  info["cpp_core_version"] = "0.1.0";
  return info;
}

// ---------------------------------------------------------------------------
// test_pw_basis: build a PW basis for given lattice + Ecut, return stats
// ---------------------------------------------------------------------------
py::dict test_pw_basis(const py::list& lattice_ang, double ecut_ev) {
    // Parse POSCAR-style rows into internal lattice-vector slots.
    materialdft::Mat3d R_ang;
    for (int r = 0; r < 3; ++r) {
        py::list row = py::cast<py::list>(lattice_ang[r]);
        for (int c = 0; c < 3; ++c) {
            R_ang[r][c] = py::cast<double>(row[c]);
        }
    }

    auto lat = materialdft::Lattice::from_angstrom(R_ang);
    double ecut_ha = ecut_ev * materialdft::EV_TO_HA;
    auto pw = materialdft::PlaneWaveBasis::build(lat, ecut_ha);

    py::dict result;
    result["n_pw"] = pw.n_pw;
    result["fft_size"] = py::make_tuple(pw.fft_size[0], pw.fft_size[1], pw.fft_size[2]);
    result["fft_size_soft"] = py::make_tuple(
        pw.fft_size_soft[0], pw.fft_size_soft[1], pw.fft_size_soft[2]);
    result["fft_size_fine"] = py::make_tuple(
        pw.fft_size_fine[0], pw.fft_size_fine[1], pw.fft_size_fine[2]);
    result["volume_bohr3"] = lat.volume;
    result["volume_ang3"] = lat.volume * materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG;
    result["ecut_ha"] = ecut_ha;

    // Return first few G-vectors for inspection
    int n_show = std::min(pw.n_pw, 10);
    py::list gvecs_sample;
    for (int i = 0; i < n_show; ++i) {
        auto& g = pw.gvecs[i];
        gvecs_sample.append(py::make_tuple(g[0], g[1], g[2]));
    }
    result["gvecs_sample"] = gvecs_sample;

    // Check if G=(0,0,0) is in the basis
    bool has_gamma = false;
    for (const auto& g : pw.gvecs) {
        if (g[0] == 0 && g[1] == 0 && g[2] == 0) {
            has_gamma = true;
            break;
        }
    }
    result["has_gamma"] = has_gamma;
    return result;
}

// ---------------------------------------------------------------------------
// test_pw_basis_superset: build superset PW basis for multiple k-points
// ---------------------------------------------------------------------------
py::dict test_pw_basis_superset(
    const py::list& lattice_ang,
    double ecut_ev,
    const py::list& kpoints_list
) {
    materialdft::Mat3d R_ang;
    for (int r = 0; r < 3; ++r) {
        py::list row = py::cast<py::list>(lattice_ang[r]);
        for (int c = 0; c < 3; ++c) {
            R_ang[r][c] = py::cast<double>(row[c]);
        }
    }
    const auto lattice = materialdft::Lattice::from_angstrom(R_ang);
    const double ecut_ha = ecut_ev * materialdft::EV_TO_HA;

    std::vector<materialdft::Vec3d> kpoints_frac;
    for (std::size_t i = 0; i < static_cast<std::size_t>(py::len(kpoints_list)); ++i) {
        py::list kp = py::cast<py::list>(kpoints_list[i]);
        kpoints_frac.push_back(materialdft::Vec3d{
            py::cast<double>(kp[0]),
            py::cast<double>(kp[1]),
            py::cast<double>(kp[2])
        });
    }

    const auto pw_standard = materialdft::PlaneWaveBasis::build(lattice, ecut_ha);
    const auto pw_super = materialdft::build_pw_basis_superset(lattice, ecut_ha, kpoints_frac);
    const auto mappings = materialdft::build_kpoint_pw_mappings(
        pw_super, kpoints_frac, pw_super.fft_size);

    bool all_within = true;
    for (std::size_t ik = 0; ik < kpoints_frac.size(); ++ik) {
        const materialdft::Vec3d k_cart = materialdft::matvec(lattice.G, kpoints_frac[ik]);
        for (int ic = 0; ic < mappings[ik].n_pw_k; ++ic) {
            const int ig = mappings[ik].compact_to_super[static_cast<std::size_t>(ic)];
            const materialdft::Vec3d g_cart = materialdft::matvec(
                lattice.G, pw_super.gvecs[static_cast<std::size_t>(ig)]);
            const materialdft::Vec3d gk{g_cart[0]+k_cart[0], g_cart[1]+k_cart[1], g_cart[2]+k_cart[2]};
            if (0.5 * materialdft::norm2(gk) > ecut_ha * (1.0 + 1e-12)) {
                all_within = false;
            }
        }
    }

    py::dict result;
    result["n_pw_standard"] = pw_standard.n_pw;
    result["n_pw_superset"] = pw_super.n_pw;
    py::list npwk;
    for (const auto& m : mappings) npwk.append(m.n_pw_k);
    result["n_pw_per_k"] = npwk;
    result["all_gk_within_cutoff"] = all_within;
    result["fft_size_standard"] = py::make_tuple(
        pw_standard.fft_size[0], pw_standard.fft_size[1], pw_standard.fft_size[2]);
    result["fft_size_superset"] = py::make_tuple(
        pw_super.fft_size[0], pw_super.fft_size[1], pw_super.fft_size[2]);
    return result;
}

// ---------------------------------------------------------------------------
// test_fft_roundtrip: random data → FFT → IFFT, return max error
// ---------------------------------------------------------------------------
py::dict test_fft_roundtrip(int nx, int ny, int nz) {
    int n = nx * ny * nz;
    materialdft::FFT3D fft(nx, ny, nz);

    // Generate random complex data
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<materialdft::Complex> orig(n), freq(n), recovered(n);
    for (int i = 0; i < n; ++i) {
        orig[i] = materialdft::Complex(dist(rng), dist(rng));
    }

    // Forward then backward
    fft.forward(orig.data(), freq.data());
    fft.backward(freq.data(), recovered.data());

    // Compute max error
    double max_err = 0.0;
    for (int i = 0; i < n; ++i) {
        double err = std::abs(orig[i] - recovered[i]);
        if (err > max_err) max_err = err;
    }

    py::dict result;
    result["nx"] = nx;
    result["ny"] = ny;
    result["nz"] = nz;
    result["n_total"] = n;
    result["max_error"] = max_err;
    result["passed"] = (max_err < 1e-12);
    return result;
}

// ---------------------------------------------------------------------------
// test_lattice: verify lattice construction + reciprocal lattice
// ---------------------------------------------------------------------------
py::dict test_lattice(const py::list& lattice_ang) {
    materialdft::Mat3d R_ang;
    for (int r = 0; r < 3; ++r) {
        py::list row = py::cast<py::list>(lattice_ang[r]);
        for (int c = 0; c < 3; ++c) {
            R_ang[r][c] = py::cast<double>(row[c]);
        }
    }

    auto lat = materialdft::Lattice::from_angstrom(R_ang);

    py::dict result;
    result["volume_bohr3"] = lat.volume;
    result["volume_ang3"] = lat.volume * materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG;

    // Return reciprocal lattice
    py::list recip;
    for (int r = 0; r < 3; ++r) {
        py::list row;
        for (int c = 0; c < 3; ++c) {
            row.append(lat.G[c][r]);
        }
        recip.append(row);
    }
    result["recip_lattice"] = recip;

    // Verify R^T G = 2π I (orthogonality)
    double max_ortho_err = 0.0;
    bool has_nan = false;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double dot = 0.0;
            for (int k = 0; k < 3; ++k) {
                dot += lat.R[i][k] * lat.G[j][k];
            }
            double expected = (i == j) ? materialdft::TWO_PI : 0.0;
            double err = std::abs(dot - expected);
            if (std::isnan(err) || std::isinf(err)) {
                has_nan = true;
            } else if (err > max_ortho_err) {
                max_ortho_err = err;
            }
        }
    }
    if (has_nan) max_ortho_err = std::numeric_limits<double>::infinity();
    result["ortho_error"] = max_ortho_err;
    result["ortho_passed"] = (!has_nan && max_ortho_err < 1e-12);
    return result;
}

// ---------------------------------------------------------------------------
// test_kpoint_monkhorst_pack:
// Build Monkhorst-Pack k-point grid and expose fractional coordinates.
// ---------------------------------------------------------------------------
py::dict test_kpoint_monkhorst_pack(
    const py::sequence& grid_list,
    const py::sequence& shift_list
) {
    if (py::len(grid_list) != 3) {
        throw std::invalid_argument("test_kpoint_monkhorst_pack: grid must contain 3 integers");
    }
    if (py::len(shift_list) != 3) {
        throw std::invalid_argument("test_kpoint_monkhorst_pack: shift must contain 3 numbers");
    }

    const std::array<int, 3> grid{
        py::cast<int>(grid_list[0]),
        py::cast<int>(grid_list[1]),
        py::cast<int>(grid_list[2]),
    };
    const materialdft::Vec3d shift{
        py::cast<double>(shift_list[0]),
        py::cast<double>(shift_list[1]),
        py::cast<double>(shift_list[2]),
    };

    const auto kpoints = materialdft::monkhorst_pack_grid(grid, shift);

    py::list points_frac;
    py::list weights;
    double weight_sum = 0.0;
    bool has_gamma = false;
    for (const auto& kp : kpoints) {
        points_frac.append(py::make_tuple(kp.frac[0], kp.frac[1], kp.frac[2]));
        weights.append(kp.weight);
        weight_sum += kp.weight;
        if (std::abs(kp.frac[0]) < 1e-12 && std::abs(kp.frac[1]) < 1e-12 && std::abs(kp.frac[2]) < 1e-12) {
            has_gamma = true;
        }
    }

    py::dict result;
    result["grid"] = py::make_tuple(grid[0], grid[1], grid[2]);
    result["shift"] = py::make_tuple(shift[0], shift[1], shift[2]);
    result["n_kpoints"] = static_cast<int>(kpoints.size());
    result["points_frac"] = points_frac;
    result["weights"] = weights;
    result["weight_sum"] = weight_sum;
    result["has_gamma"] = has_gamma;
    return result;
}

// ---------------------------------------------------------------------------
// test_kpoint_gamma_grid:
// Build Gamma-centered k-point grid and expose fractional coordinates.
// ---------------------------------------------------------------------------
py::dict test_kpoint_gamma_grid(
    const py::sequence& grid_list,
    const py::sequence& shift_list
) {
    if (py::len(grid_list) != 3) {
        throw std::invalid_argument("test_kpoint_gamma_grid: grid must contain 3 integers");
    }
    if (py::len(shift_list) != 3) {
        throw std::invalid_argument("test_kpoint_gamma_grid: shift must contain 3 numbers");
    }

    const std::array<int, 3> grid{
        py::cast<int>(grid_list[0]),
        py::cast<int>(grid_list[1]),
        py::cast<int>(grid_list[2]),
    };
    const materialdft::Vec3d shift{
        py::cast<double>(shift_list[0]),
        py::cast<double>(shift_list[1]),
        py::cast<double>(shift_list[2]),
    };

    const auto kpoints = materialdft::gamma_centered_grid(grid, shift);

    py::list points_frac;
    py::list weights;
    double weight_sum = 0.0;
    bool has_gamma = false;
    for (const auto& kp : kpoints) {
        points_frac.append(py::make_tuple(kp.frac[0], kp.frac[1], kp.frac[2]));
        weights.append(kp.weight);
        weight_sum += kp.weight;
        if (std::abs(kp.frac[0]) < 1e-12 && std::abs(kp.frac[1]) < 1e-12 && std::abs(kp.frac[2]) < 1e-12) {
            has_gamma = true;
        }
    }

    py::dict result;
    result["grid"] = py::make_tuple(grid[0], grid[1], grid[2]);
    result["shift"] = py::make_tuple(shift[0], shift[1], shift[2]);
    result["n_kpoints"] = static_cast<int>(kpoints.size());
    result["points_frac"] = points_frac;
    result["weights"] = weights;
    result["weight_sum"] = weight_sum;
    result["has_gamma"] = has_gamma;
    return result;
}

// ---------------------------------------------------------------------------
// test_detect_symmetry: Detect symmetry operations for a crystal structure.
// ---------------------------------------------------------------------------
py::dict test_detect_symmetry(
    const py::list& lattice_list,
    const py::list& elements_list,
    const py::list& frac_list
) {
    // Parse POSCAR-style rows into internal lattice-vector slots.
    materialdft::Mat3d lattice{};
    for (int row = 0; row < 3; ++row) {
        py::list r = py::cast<py::list>(lattice_list[row]);
        for (int col = 0; col < 3; ++col) {
            lattice[row][col] = py::cast<double>(r[col]);
        }
    }

    std::vector<std::string> elements;
    for (const auto& e : elements_list) {
        elements.push_back(py::cast<std::string>(e));
    }

    std::vector<materialdft::Vec3d> frac_positions;
    for (const auto& p : frac_list) {
        py::list pos = py::cast<py::list>(p);
        frac_positions.push_back(materialdft::Vec3d{
            py::cast<double>(pos[0]),
            py::cast<double>(pos[1]),
            py::cast<double>(pos[2]),
        });
    }

    auto sym = materialdft::detect_symmetry_operations(lattice, elements, frac_positions);

    // Check for identity
    bool has_identity = false;
    for (const auto& op : sym.operations) {
        bool is_id = true;
        for (int c = 0; c < 3 && is_id; ++c)
            for (int r = 0; r < 3 && is_id; ++r)
                if (op.rot_frac[c][r] != (c == r ? 1 : 0)) is_id = false;
        if (is_id) { has_identity = true; break; }
    }

    // Convert equivalent groups
    py::list groups;
    for (const auto& g : sym.equivalent_groups) {
        py::list pg;
        for (int idx : g) pg.append(idx);
        groups.append(pg);
    }

    py::dict result;
    result["n_operations"] = static_cast<int>(sym.operations.size());
    result["has_identity"] = has_identity;
    result["equivalent_groups"] = groups;
    return result;
}

// ---------------------------------------------------------------------------
// test_reduce_to_ibz: Detect symmetry then reduce k-mesh to IBZ.
// ---------------------------------------------------------------------------
py::dict test_reduce_to_ibz(
    const py::list& lattice_list,
    const py::list& elements_list,
    const py::list& frac_list,
    const py::list& kpoints_list,
    const py::list& weights_list,
    bool include_time_reversal,
    const py::list& grid_list,
    const py::str& scheme_obj,
    const py::list& shift_list
) {
    // Parse POSCAR-style rows into internal lattice-vector slots.
    materialdft::Mat3d lattice{};
    for (int row = 0; row < 3; ++row) {
        py::list r = py::cast<py::list>(lattice_list[row]);
        for (int col = 0; col < 3; ++col) {
            lattice[row][col] = py::cast<double>(r[col]);
        }
    }

    std::vector<std::string> elements;
    for (const auto& e : elements_list) elements.push_back(py::cast<std::string>(e));

    std::vector<materialdft::Vec3d> frac_positions;
    for (const auto& p : frac_list) {
        py::list pos = py::cast<py::list>(p);
        frac_positions.push_back(materialdft::Vec3d{
            py::cast<double>(pos[0]), py::cast<double>(pos[1]), py::cast<double>(pos[2])});
    }

    // Parse k-points
    std::vector<materialdft::KPoint> kpoints;
    for (std::size_t i = 0; i < static_cast<std::size_t>(py::len(kpoints_list)); ++i) {
        py::list kp = py::cast<py::list>(kpoints_list[i]);
        double w = py::cast<double>(weights_list[i]);
        kpoints.push_back(materialdft::KPoint{
            materialdft::Vec3d{py::cast<double>(kp[0]), py::cast<double>(kp[1]), py::cast<double>(kp[2])},
            w});
    }

    // Parse grid, scheme, shift
    std::array<int, 3> grid = {
        py::cast<int>(grid_list[0]), py::cast<int>(grid_list[1]), py::cast<int>(grid_list[2])};
    std::string scheme = py::cast<std::string>(scheme_obj);
    materialdft::Vec3d shift = {
        py::cast<double>(shift_list[0]), py::cast<double>(shift_list[1]), py::cast<double>(shift_list[2])};

    auto sym = materialdft::detect_symmetry_operations(lattice, elements, frac_positions);

    // Run compatibility checks (same as execute_case pipeline)
    if (scheme != "Explicit") {
        materialdft::check_klattice_basic(lattice, grid);
        materialdft::check_grid_rotation_compatibility(grid, scheme, shift, sym.operations);
    }

    auto ibz = materialdft::reduce_kmesh_to_ibz(
        kpoints, grid, scheme, shift, sym.operations, include_time_reversal);

    double ibz_weight_sum = 0.0;
    py::list ibz_pts, ibz_wts;
    for (const auto& kp : ibz.ibz_points) {
        ibz_pts.append(py::make_tuple(kp.frac[0], kp.frac[1], kp.frac[2]));
        ibz_wts.append(kp.weight);
        ibz_weight_sum += kp.weight;
    }

    py::dict result;
    result["n_full"] = static_cast<int>(kpoints.size());
    result["n_operations"] = static_cast<int>(sym.operations.size());
    result["n_ibz"] = static_cast<int>(ibz.ibz_points.size());
    result["ibz_points"] = ibz_pts;
    result["ibz_weights"] = ibz_wts;
    result["ibz_weight_sum"] = ibz_weight_sum;
    return result;
}

// ---------------------------------------------------------------------------
