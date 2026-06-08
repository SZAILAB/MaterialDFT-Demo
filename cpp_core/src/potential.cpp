#include "potential.h"
#include "fft3d.h"
#include "lda_xc_kernel.h"
#include "pw_index.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>

#ifdef MaterialDFT_HAS_LIBXC
#include <xc.h>
#endif

namespace materialdft {
namespace {

double sinc(double x) {
    if (std::abs(x) < 1e-10) {
        const double x2 = x * x;
        return 1.0 - x2 / 6.0;
    }
    return std::sin(x) / x;
}

} // namespace

std::vector<Complex> hartree_potential_g(
    const std::vector<Complex>& rho_g,
    const std::vector<double>& g2_bohr_inv2
) {
    if (rho_g.size() != g2_bohr_inv2.size()) {
        throw std::invalid_argument("hartree_potential_g: rho_g and g2 must have the same length");
    }

    // Compute in eV-Ang unit.
    constexpr double FOUR_PI_HA_TO_EV = 4.0 * PI * HA_TO_EV;

    std::vector<Complex> out(rho_g.size(), Complex{0.0, 0.0});
    for (std::size_t i = 0; i < rho_g.size(); ++i) {
        const double g2 = g2_bohr_inv2[i];
        if (g2 < 0.0) {
            throw std::invalid_argument("hartree_potential_g: g2 entries must be non-negative");
        }
        if (g2 <= 1e-14) {
            out[i] = Complex{0.0, 0.0};
            continue;
        }
        out[i] = (FOUR_PI_HA_TO_EV / g2) * rho_g[i];
    }
    return out;
}

bool libxc_available() {
#ifdef MaterialDFT_HAS_LIBXC
    return true;
#else
    return false;
#endif
}

double spherical_fourier_from_radial(
    const std::vector<double>& r_bohr,
    const std::vector<double>& values,
    double gnorm_bohr_inv
) {
    if (r_bohr.size() != values.size()) {
        throw std::invalid_argument("spherical_fourier_from_radial: r and values must have the same length");
    }
    if (r_bohr.size() < 2) {
        throw std::invalid_argument("spherical_fourier_from_radial: need at least two radial points");
    }
    if (gnorm_bohr_inv < 0.0) {
        throw std::invalid_argument("spherical_fourier_from_radial: gnorm must be non-negative");
    }

    double integral = 0.0;
    for (std::size_t i = 0; i + 1 < r_bohr.size(); ++i) {
        const double r0 = r_bohr[i];
        const double r1 = r_bohr[i + 1];
        if (r1 < r0) {
            throw std::invalid_argument("spherical_fourier_from_radial: radial grid must be non-decreasing");
        }

        const double dr = r1 - r0;
        const double kr0 = gnorm_bohr_inv * r0;
        const double kr1 = gnorm_bohr_inv * r1;

        const double f0 = r0 * r0 * values[i] * sinc(kr0);
        const double f1 = r1 * r1 * values[i + 1] * sinc(kr1);
        integral += 0.5 * (f0 + f1) * dr;
    }
    return 4.0 * PI * integral;
}

double local_potential_fourier_with_coulomb_tail_correction(
    const std::vector<double>& r_bohr,
    const std::vector<double>& v_local_ha,
    double z_ion,
    double gnorm_bohr_inv
) {
    if (r_bohr.size() != v_local_ha.size()) {
        throw std::invalid_argument(
            "local_potential_fourier_with_coulomb_tail_correction: r and v_local size mismatch"
        );
    }
    if (r_bohr.size() < 2) {
        throw std::invalid_argument(
            "local_potential_fourier_with_coulomb_tail_correction: need at least two radial points"
        );
    }
    if (gnorm_bohr_inv <= 1e-14) {
        // Compensating-background convention (G=0 set to zero).
        return 0.0;
    }

    double integral = 0.0;
    for (std::size_t i = 0; i + 1 < r_bohr.size(); ++i) {
        const double r0 = r_bohr[i];
        const double r1 = r_bohr[i + 1];
        if (r1 < r0) {
            throw std::invalid_argument(
                "local_potential_fourier_with_coulomb_tail_correction: radial grid must be non-decreasing"
            );
        }
        const double dr = r1 - r0;
        const double f0 = r0 * (r0 * v_local_ha[i] + z_ion * std::erf(r0)) * sinc(gnorm_bohr_inv * r0);
        const double f1 = r1 * (r1 * v_local_ha[i + 1] + z_ion * std::erf(r1)) * sinc(gnorm_bohr_inv * r1);
        integral += 0.5 * (f0 + f1) * dr;
    }
    const double tail = z_ion / (gnorm_bohr_inv * gnorm_bohr_inv) * std::exp(-0.25 * gnorm_bohr_inv * gnorm_bohr_inv);
    return 4.0 * PI * (integral - tail);
}

std::vector<Complex> local_potential_g_single_species(
    const UpfPseudoData& pseudo,
    const Lattice& lattice,
    const std::vector<Vec3i>& gvecs,
    const std::vector<Vec3d>& atom_frac_positions
) {
    std::vector<UpfPseudoData> pseudos{pseudo};
    std::vector<int> atom_species(atom_frac_positions.size(), 0);
    return local_potential_g_multi_species(pseudos, atom_species, lattice, gvecs, atom_frac_positions);
}

std::vector<Complex> local_potential_g_multi_species(
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const Lattice& lattice,
    const std::vector<Vec3i>& gvecs,
    const std::vector<Vec3d>& atom_frac_positions
) {
    if (atom_frac_positions.empty()) {
        throw std::invalid_argument("local_potential_g_multi_species: atom_frac_positions must not be empty");
    }
    if (atom_species.size() != atom_frac_positions.size()) {
        throw std::invalid_argument("local_potential_g_multi_species: atom_species size mismatch");
    }
    if (pseudos.empty()) {
        throw std::invalid_argument("local_potential_g_multi_species: pseudos must not be empty");
    }

    const int n_species = static_cast<int>(pseudos.size());
    for (int species : atom_species) {
        if (species < 0 || species >= n_species) {
            throw std::invalid_argument("local_potential_g_multi_species: atom species index out of range");
        }
    }

    std::vector<std::vector<double>> v_atom_g_by_species(
        pseudos.size(),
        std::vector<double>(gvecs.size(), 0.0)
    );
    for (std::size_t is = 0; is < pseudos.size(); ++is) {
        for (std::size_t ig = 0; ig < gvecs.size(); ++ig) {
            const Vec3d gcart = matvec(lattice.G, gvecs[ig]);
            const double gnorm = norm(gcart);
            v_atom_g_by_species[is][ig] = local_potential_fourier_with_coulomb_tail_correction(
                pseudos[is].radial_grid_bohr,
                pseudos[is].local_potential_ha,
                pseudos[is].z_valence,
                gnorm
            );
        }
    }

    std::vector<Complex> out(gvecs.size(), Complex{0.0, 0.0});
    for (std::size_t ig = 0; ig < gvecs.size(); ++ig) {
        Complex structure_factor{0.0, 0.0};
        for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
            const auto& tau = atom_frac_positions[ia];
            const double phase = TWO_PI * (
                static_cast<double>(gvecs[ig][0]) * tau[0]
                + static_cast<double>(gvecs[ig][1]) * tau[1]
                + static_cast<double>(gvecs[ig][2]) * tau[2]
            );
            const int is = atom_species[ia];
            structure_factor += v_atom_g_by_species[static_cast<std::size_t>(is)][ig]
                * Complex(std::cos(phase), -std::sin(phase));
        }
        out[ig] = structure_factor;
    }

    return out;
}

std::vector<double> local_potential_r_single_species(
    const UpfPseudoData& pseudo,
    const PlaneWaveBasis& pw,
    const std::vector<Vec3d>& atom_frac_positions
) {
    std::vector<UpfPseudoData> pseudos{pseudo};
    std::vector<int> atom_species(atom_frac_positions.size(), 0);
    return local_potential_r_multi_species(pseudos, atom_species, pw, atom_frac_positions);
}

std::vector<double> local_potential_r_multi_species(
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const PlaneWaveBasis& pw,
    const std::vector<Vec3d>& atom_frac_positions
) {
    if (atom_frac_positions.empty()) {
        throw std::invalid_argument("local_potential_r_multi_species: atom_frac_positions must not be empty");
    }
    if (atom_species.size() != atom_frac_positions.size()) {
        throw std::invalid_argument("local_potential_r_multi_species: atom_species size mismatch");
    }
    if (pseudos.empty()) {
        throw std::invalid_argument("local_potential_r_multi_species: pseudos must not be empty");
    }
    const int n_species = static_cast<int>(pseudos.size());
    for (int species : atom_species) {
        if (species < 0 || species >= n_species) {
            throw std::invalid_argument("local_potential_r_multi_species: atom species index out of range");
        }
    }

    const int nx = pw.fft_size[0];
    const int ny = pw.fft_size[1];
    const int nz = pw.fft_size[2];
    const int n_grid = nx * ny * nz;

    std::vector<std::vector<double>> v_atom_g_by_species(
        pseudos.size(),
        std::vector<double>(static_cast<std::size_t>(n_grid), 0.0)
    );
    for (int ix = 0; ix < nx; ++ix) {
        const int gx = signed_miller_from_fft_index(ix, nx);
        for (int iy = 0; iy < ny; ++iy) {
            const int gy = signed_miller_from_fft_index(iy, ny);
            for (int iz = 0; iz < nz; ++iz) {
                const int gz = signed_miller_from_fft_index(iz, nz);
                const int idx = flat_index_3d(ix, iy, iz, ny, nz);
                const Vec3i gvec{gx, gy, gz};
                const Vec3d gcart = matvec(pw.lattice.G, gvec);
                const double gnorm = norm(gcart);
                for (std::size_t is = 0; is < pseudos.size(); ++is) {
                    v_atom_g_by_species[is][static_cast<std::size_t>(idx)] =
                        local_potential_fourier_with_coulomb_tail_correction(
                            pseudos[is].radial_grid_bohr,
                            pseudos[is].local_potential_ha,
                            pseudos[is].z_valence,
                            gnorm
                        );
                }
            }
        }
    }

    std::vector<Complex> v_full_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    for (int ix = 0; ix < nx; ++ix) {
        const int gx = signed_miller_from_fft_index(ix, nx);
        for (int iy = 0; iy < ny; ++iy) {
            const int gy = signed_miller_from_fft_index(iy, ny);
            for (int iz = 0; iz < nz; ++iz) {
                const int gz = signed_miller_from_fft_index(iz, nz);
                const int idx = flat_index_3d(ix, iy, iz, ny, nz);
                Complex structure_factor{0.0, 0.0};
                for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
                    const auto& tau = atom_frac_positions[ia];
                    const double phase = TWO_PI * (
                        static_cast<double>(gx) * tau[0]
                        + static_cast<double>(gy) * tau[1]
                        + static_cast<double>(gz) * tau[2]
                    );
                    const int is = atom_species[ia];
                    structure_factor +=
                        v_atom_g_by_species[static_cast<std::size_t>(is)][static_cast<std::size_t>(idx)]
                        * Complex(std::cos(phase), -std::sin(phase));
                }
                v_full_g[static_cast<std::size_t>(idx)] = structure_factor;
            }
        }
    }

    FFT3D fft(nx, ny, nz);
    std::vector<Complex> v_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    fft.backward(v_full_g.data(), v_r_c.data());

    // Match DFTK's plane-wave normalization:
    // V(r) = (1/Ω) Σ_G V(G) e^{iG·r}. Our backward FFT returns (1/N) Σ_G ...,
    // so rescale by N/Ω.
    const double scale_n_over_omega = static_cast<double>(n_grid) / pw.lattice.volume;

    std::vector<double> v_r(static_cast<std::size_t>(n_grid), 0.0);
    for (int i = 0; i < n_grid; ++i) {
        v_r[static_cast<std::size_t>(i)] =
            std::real(v_r_c[static_cast<std::size_t>(i)]) * scale_n_over_omega;
    }
    return v_r;
}

LdaXcResult evaluate_lda_xc_unpolarized(const std::vector<double>& rho_per_bohr3) {
    if (rho_per_bohr3.empty()) {
        throw std::invalid_argument("evaluate_lda_xc_unpolarized: rho array must not be empty");
    }
    for (double rho : rho_per_bohr3) {
        if (rho < 0.0) {
            throw std::invalid_argument("evaluate_lda_xc_unpolarized: rho must be non-negative");
        }
    }

#ifdef MaterialDFT_HAS_LIBXC
    xc_func_type lda_x;
    xc_func_type lda_c;

    if (xc_func_init(&lda_x, XC_LDA_X, XC_UNPOLARIZED) != 0) {
        throw std::runtime_error("evaluate_lda_xc_unpolarized: failed to initialize XC_LDA_X");
    }
#ifdef XC_LDA_C_PW
    const int corr_id = XC_LDA_C_PW;
    const char* corr_name = "LDA_C_PW";
#elif defined(XC_LDA_C_PZ)
    const int corr_id = XC_LDA_C_PZ;
    const char* corr_name = "LDA_C_PZ";
#else
    xc_func_end(&lda_x);
    throw std::runtime_error("evaluate_lda_xc_unpolarized: no supported LDA correlation functional in Libxc headers");
#endif
    if (xc_func_init(&lda_c, corr_id, XC_UNPOLARIZED) != 0) {
        xc_func_end(&lda_x);
        throw std::runtime_error("evaluate_lda_xc_unpolarized: failed to initialize correlation functional");
    }

    const int n = static_cast<int>(rho_per_bohr3.size());
    std::vector<double> exc_x(static_cast<std::size_t>(n), 0.0);
    std::vector<double> vxc_x(static_cast<std::size_t>(n), 0.0);
    std::vector<double> exc_c(static_cast<std::size_t>(n), 0.0);
    std::vector<double> vxc_c(static_cast<std::size_t>(n), 0.0);
    xc_lda_exc_vxc(&lda_x, n, rho_per_bohr3.data(), exc_x.data(), vxc_x.data());
    xc_lda_exc_vxc(&lda_c, n, rho_per_bohr3.data(), exc_c.data(), vxc_c.data());
    xc_func_end(&lda_x);
    xc_func_end(&lda_c);

    LdaXcResult out;
    out.eps_xc_ha.resize(rho_per_bohr3.size());
    out.v_xc_ha.resize(rho_per_bohr3.size());
    for (std::size_t i = 0; i < rho_per_bohr3.size(); ++i) {
        out.eps_xc_ha[i] = exc_x[i] + exc_c[i];
        out.v_xc_ha[i] = vxc_x[i] + vxc_c[i];
    }
    out.functional_name = std::string("LDA_X+") + corr_name;
    return out;
#else
    LdaXcResult out;
    out.eps_xc_ha.resize(rho_per_bohr3.size());
    out.v_xc_ha.resize(rho_per_bohr3.size());
    for (std::size_t i = 0; i < rho_per_bohr3.size(); ++i) {
        evaluate_lda_pw92_unpolarized_bohr(
            rho_per_bohr3[i],
            &out.eps_xc_ha[i],
            &out.v_xc_ha[i]);
    }
    out.functional_name = "LDA_X+LDA_C_PW92_CLEAN_FALLBACK_NO_LIBXC";
    return out;
#endif
}

double interpolate_potcar_local_potential_q(
    const PotcarDataset& dataset,
    double gnorm_bohr_inv
) {
    // Returns ps_kernel in POTCAR native units (eV*Ang^3)
    const auto& table = dataset.local_potential;
    if (table.size() < 2) {
        throw std::invalid_argument(
            "interpolate_potcar_local_potential_q: local_potential table must have at least 2 entries");
    }
    if (dataset.local_potential_qmax_ang_inv <= 0.0) {
        throw std::invalid_argument(
            "interpolate_potcar_local_potential_q: local-potential q max must be positive");
    }

    if (gnorm_bohr_inv <= 1e-14) {
        return 0.0;
    }

    // Convert |G| from internal units (1/bohr) to POTCAR table units (1/Ang)
    const double gnorm_ang_inv = gnorm_bohr_inv / BOHR_TO_ANG;

    const int n = static_cast<int>(table.size());

    const double dq = dataset.local_potential_qmax_ang_inv / static_cast<double>(n);

    const double argsc = static_cast<double>(n) / dataset.local_potential_qmax_ang_inv;

    // Safety upper bound: only evaluate within trusted table range
    const double safe_q_upper_ang_inv = dataset.local_potential_qmax_ang_inv - dq;
    if (gnorm_ang_inv >= safe_q_upper_ang_inv) {
        const int last = n - 2;
        return table[static_cast<std::size_t>(last)];
    }

    const int idx = static_cast<int>(gnorm_ang_inv * argsc);
    if (idx < 0 || idx >= n - 1) {
        return table[static_cast<std::size_t>(n - 1)];
    }

    // Remainder for interpolation: rem = g_norm - PSP(i,1)
    const double q_at_idx = dq * static_cast<double>(idx);
    const double rem = gnorm_ang_inv - q_at_idx;

    // kernel = y[i] + rem*(b[i] + rem*(c[i] + rem*d[i]))
    const std::size_t si = static_cast<std::size_t>(idx);
    const double a = table[si];
    if (!dataset.local_potential_spline_b.empty()) {
        const double b = dataset.local_potential_spline_b[si];
        const double c = dataset.local_potential_spline_c[si];
        const double d = dataset.local_potential_spline_d[si];
        return a + rem * (b + rem * (c + rem * d));
    }
    // Fallback: linear interpolation
    const double v1 = table[si + 1];
    const double t = rem / dq;
    return a * (1.0 - t) + v1 * t;
}

std::vector<Complex> local_potential_g_from_potcar(
    const std::vector<PotcarDataset>& datasets,
    const std::vector<int>& atom_species,
    const Lattice& lattice,
    const std::vector<Vec3i>& gvecs,
    const std::vector<Vec3d>& atom_frac_positions
) {
    if (atom_frac_positions.empty()) {
        throw std::invalid_argument("local_potential_g_from_potcar: atom_frac_positions must not be empty");
    }
    if (atom_species.size() != atom_frac_positions.size()) {
        throw std::invalid_argument("local_potential_g_from_potcar: atom_species size mismatch");
    }
    if (datasets.empty()) {
        throw std::invalid_argument("local_potential_g_from_potcar: datasets must not be empty");
    }
    const int n_species = static_cast<int>(datasets.size());
    for (int species : atom_species) {
        if (species < 0 || species >= n_species) {
            throw std::invalid_argument("local_potential_g_from_potcar: atom species index out of range");
        }
    }

    // All computation in eV-Ang units.
    constexpr double COULOMB_EV_ANG = HA_TO_EV * BOHR_TO_ANG;
    // Volume in Ang^3 (lattice.volume is in bohr^3)
    constexpr double BOHR3_TO_ANG3 = BOHR_TO_ANG * BOHR_TO_ANG * BOHR_TO_ANG;
    const double omega_ang3 = lattice.volume * BOHR3_TO_ANG3;
    const double inv_omega_ang3 = 1.0 / omega_ang3;

    // Pre-compute summed_kernel(|G|) for each species at each G-vector:
    // ps_kernel is in eV*Ang^3, Coulomb kernel = 4*pi*e^2/G_ang^2 in eV*Ang^3
    // summed_kernel = ps_kernel - Zval * 4*pi*e^2/G_ang^2 (eV*Ang^3)
    std::vector<std::vector<double>> v_atom_g_by_species(
        datasets.size(),
        std::vector<double>(gvecs.size(), 0.0)
    );
    for (std::size_t is = 0; is < datasets.size(); ++is) {
        for (std::size_t ig = 0; ig < gvecs.size(); ++ig) {
            const Vec3d gcart = matvec(lattice.G, gvecs[ig]);
            const double gnorm_bohr = norm(gcart);
            const double ps_kernel = interpolate_potcar_local_potential_q(
                datasets[is], gnorm_bohr);
            if (gnorm_bohr <= 1e-14) {
                v_atom_g_by_species[is][ig] = 0.0;
            } else {
                const double gnorm_ang = gnorm_bohr / BOHR_TO_ANG;
                const double coulomb_kernel = 4.0 * PI * COULOMB_EV_ANG / (gnorm_ang * gnorm_ang);
                v_atom_g_by_species[is][ig] = ps_kernel - datasets[is].zval * coulomb_kernel;
            }
        }
    }

    // Multiply by structure factor, divide by Omega_Ang^3, and accumulate:
    // Vext(G) = (1/Omega_Ang^3) * sum_t summed_kernel_t(|G|) * S_t(G)  [eV]
    std::vector<Complex> out(gvecs.size(), Complex{0.0, 0.0});
    for (std::size_t ig = 0; ig < gvecs.size(); ++ig) {
        Complex acc{0.0, 0.0};
        for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
            const auto& tau = atom_frac_positions[ia];
            const double phase = TWO_PI * (
                static_cast<double>(gvecs[ig][0]) * tau[0]
                + static_cast<double>(gvecs[ig][1]) * tau[1]
                + static_cast<double>(gvecs[ig][2]) * tau[2]
            );
            const int is = atom_species[ia];
            acc += v_atom_g_by_species[static_cast<std::size_t>(is)][ig]
                * Complex(std::cos(phase), -std::sin(phase));
        }
        out[ig] = acc * inv_omega_ang3;
    }

    return out;
}

std::vector<double> local_potential_r_from_potcar(
    const std::vector<PotcarDataset>& datasets,
    const std::vector<int>& atom_species,
    const PlaneWaveBasis& pw,
    const std::vector<Vec3d>& atom_frac_positions
) {
    if (atom_frac_positions.empty()) {
        throw std::invalid_argument("local_potential_r_from_potcar: atom_frac_positions must not be empty");
    }
    if (atom_species.size() != atom_frac_positions.size()) {
        throw std::invalid_argument("local_potential_r_from_potcar: atom_species size mismatch");
    }
    if (datasets.empty()) {
        throw std::invalid_argument("local_potential_r_from_potcar: datasets must not be empty");
    }
    const int n_species = static_cast<int>(datasets.size());
    for (int species : atom_species) {
        if (species < 0 || species >= n_species) {
            throw std::invalid_argument("local_potential_r_from_potcar: atom species index out of range");
        }
    }

    const int nx = pw.fft_size[0];
    const int ny = pw.fft_size[1];
    const int nz = pw.fft_size[2];
    const int n_grid = nx * ny * nz;

    // All computation in eV-Ang units.
    constexpr double COULOMB_EV_ANG = HA_TO_EV * BOHR_TO_ANG;
    constexpr double BOHR3_TO_ANG3 = BOHR_TO_ANG * BOHR_TO_ANG * BOHR_TO_ANG;
    const double omega_ang3 = pw.lattice.volume * BOHR3_TO_ANG3;
    const double inv_omega_ang3 = 1.0 / omega_ang3;

    // Pre-compute summed_kernel(|G|) for each species at each FFT grid point:
    // ps_kernel in eV*Ang^3, Coulomb = 4*pi*e^2/G_ang^2 in eV*Ang^3
    // summed_kernel = ps_kernel - Zval * 4*pi*e^2/G_ang^2
    std::vector<std::vector<double>> v_atom_g_by_species(
        datasets.size(),
        std::vector<double>(static_cast<std::size_t>(n_grid), 0.0)
    );
    for (int ix = 0; ix < nx; ++ix) {
        const int gx = signed_miller_from_fft_index(ix, nx);
        for (int iy = 0; iy < ny; ++iy) {
            const int gy = signed_miller_from_fft_index(iy, ny);
            for (int iz = 0; iz < nz; ++iz) {
                const int gz = signed_miller_from_fft_index(iz, nz);
                const int idx = flat_index_3d(ix, iy, iz, ny, nz);
                const Vec3i gvec{gx, gy, gz};
                const Vec3d gcart = matvec(pw.lattice.G, gvec);
                const double gnorm_bohr = norm(gcart);
                for (std::size_t is = 0; is < datasets.size(); ++is) {
                    const double ps_kernel = interpolate_potcar_local_potential_q(
                        datasets[is], gnorm_bohr);
                    if (gnorm_bohr <= 1e-14) {
                        v_atom_g_by_species[is][static_cast<std::size_t>(idx)] = 0.0;
                    } else {
                        const double gnorm_ang = gnorm_bohr / BOHR_TO_ANG;
                        const double coulomb_kernel = 4.0 * PI * COULOMB_EV_ANG / (gnorm_ang * gnorm_ang);
                        v_atom_g_by_species[is][static_cast<std::size_t>(idx)] =
                            ps_kernel - datasets[is].zval * coulomb_kernel;
                    }
                }
            }
        }
    }

    // Multiply by structure factor, divide by Omega_Ang^3, accumulate on full FFT grid:
    // Vext(G) = (1/Omega_Ang^3) * sum_t summed_kernel_t * S_t(G)  [eV]
    std::vector<Complex> v_full_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    for (int ix = 0; ix < nx; ++ix) {
        const int gx = signed_miller_from_fft_index(ix, nx);
        for (int iy = 0; iy < ny; ++iy) {
            const int gy = signed_miller_from_fft_index(iy, ny);
            for (int iz = 0; iz < nz; ++iz) {
                const int gz = signed_miller_from_fft_index(iz, nz);
                const int idx = flat_index_3d(ix, iy, iz, ny, nz);
                Complex acc{0.0, 0.0};
                for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
                    const auto& tau = atom_frac_positions[ia];
                    const double phase = TWO_PI * (
                        static_cast<double>(gx) * tau[0]
                        + static_cast<double>(gy) * tau[1]
                        + static_cast<double>(gz) * tau[2]
                    );
                    const int is = atom_species[ia];
                    acc +=
                        v_atom_g_by_species[static_cast<std::size_t>(is)][static_cast<std::size_t>(idx)]
                        * Complex(std::cos(phase), -std::sin(phase));
                }
                v_full_g[static_cast<std::size_t>(idx)] = acc * inv_omega_ang3;
            }
        }
    }

    // Inverse FFT to real space
    // Vext(G) already contains 1/Omega and is in eV, so V(r) will be in eV.
    // backward FFT returns (1/N) * sum, multiply by N to get V(r) = sum_G Vext(G) exp(iGr)
    FFT3D fft(nx, ny, nz);
    std::vector<Complex> v_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    fft.backward(v_full_g.data(), v_r_c.data());

    const double scale_n = static_cast<double>(n_grid);

    std::vector<double> v_r(static_cast<std::size_t>(n_grid), 0.0);
    for (int i = 0; i < n_grid; ++i) {
        v_r[static_cast<std::size_t>(i)] =
            std::real(v_r_c[static_cast<std::size_t>(i)]) * scale_n;
    }
    return v_r;
}

} // namespace materialdft
