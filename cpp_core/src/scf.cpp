#include "scf.h"

#include "davidson.h"
#include "eigensolver.h"
#include "fft3d.h"
#include "hamiltonian.h"
#include "mixing.h"
#include "nonlocal.h"
#include "occupations.h"
#include "oszicar_io.h"
#include "paw_one_center.h"
#include "potential.h"
#include "pw_index.h"
#include "rmmdiis.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <cstdint>
#include <utility>

#ifdef MaterialDFT_HAS_OPENMP
#include <omp.h>
#endif

#ifdef MaterialDFT_HAS_LIBXC
#include <xc.h>
#endif

namespace materialdft {
namespace {

struct EnergyComponents {
    double e_kin_ha = 0.0;
    // Stored in Hartree (divided by HA_TO_EV at computation).
    double e_ext_ha = 0.0;
    double e_hartree_ha = 0.0;
    double e_xc_ha = 0.0;
    double e_nl_ha = 0.0;
    double e_vh_rho_ha = 0.0;
    double e_vxc_rho_ha = 0.0;
    double e_band_ha = 0.0;
    double e_band_raw_ha = 0.0;
    double e_band_xc_shift_ha = 0.0;
    double e_band_xc_shift_correction_ha = 0.0;
    double e_band_occupied_electron_sum = 0.0;
    double e_double_count_ha = 0.0;
    double e_total_band_dc_ha = 0.0;
    double e_nl_matrix_ha = 0.0;
    double e_nl_residual_ha = 0.0;
    double e_nl_mismatch_ha = 0.0;
};

struct OverlapNormMetrics {
    double weighted_euclid_norm_sum = 0.0;
    double weighted_s_norm_sum = 0.0;
    double weighted_s_minus_euclid_sum = 0.0;
    double max_abs_s_minus_one = 0.0;
    double max_abs_euclid_minus_one = 0.0;
    double max_abs_s_minus_euclid = 0.0;
};

class VaspDefaultRandomGenerator {
public:
    VaspDefaultRandomGenerator(int seed1, int seed2, int seed3) {
        int ij = positive_mod(seed1, 31328);
        int kl = positive_mod(seed2, 30081);
        if (ij == 0 && kl == 0) {
            ij = 1802;
            kl = 9373;
        }

        int i = positive_mod(ij / 177, 177) + 2;
        int j = positive_mod(ij, 177) + 2;
        int k = positive_mod(kl / 169, 178) + 1;
        int l = positive_mod(kl, 169);

        for (int ii = 0; ii < 97; ++ii) {
            double s = 0.0;
            double t = 0.5;
            for (int jj = 0; jj < 24; ++jj) {
                const int m = positive_mod(positive_mod(i * j, 179) * k, 179);
                i = j;
                j = k;
                k = m;
                l = positive_mod(53 * l + 1, 169);
                if (positive_mod(l * m, 64) >= 32) {
                    s += t;
                }
                t *= 0.5;
            }
            u_[static_cast<std::size_t>(ii)] = s;
        }
        c_ = 362436.0 / 16777216.0;
        cd_ = 7654321.0 / 16777216.0;
        cm_ = 16777213.0 / 16777216.0;
        i97_ = 96;
        j97_ = 32;

        const int warmup = positive_mod(seed3, 997);
        for (int n = 0; n < warmup; ++n) {
            (void)next();
        }
    }

    double next() {
        double uni = u_[static_cast<std::size_t>(i97_)] - u_[static_cast<std::size_t>(j97_)];
        if (uni < 0.0) {
            uni += 1.0;
        }
        u_[static_cast<std::size_t>(i97_)] = uni;
        --i97_;
        if (i97_ < 0) {
            i97_ = 96;
        }
        --j97_;
        if (j97_ < 0) {
            j97_ = 96;
        }
        c_ -= cd_;
        if (c_ < 0.0) {
            c_ += cm_;
        }
        uni -= c_;
        if (uni < 0.0) {
            uni += 1.0;
        }
        return uni;
    }

private:
    static int positive_mod(int value, int modulus) {
        int out = value % modulus;
        if (out < 0) {
            out += modulus;
        }
        return out;
    }

    std::array<double, 97> u_{};
    double c_ = 0.0;
    double cd_ = 0.0;
    double cm_ = 0.0;
    int i97_ = 96;
    int j97_ = 32;
};

void orthonormalize_wavefunction_guess(
    std::vector<Complex>* guess,
    int n_pw,
    int n_bands
) {
    if (guess == nullptr) {
        throw std::invalid_argument("orthonormalize_wavefunction_guess: null guess");
    }
    if (static_cast<int>(guess->size()) != n_pw * n_bands) {
        throw std::invalid_argument("orthonormalize_wavefunction_guess: size mismatch");
    }
    int n_good = 0;
    for (int j = 0; j < n_bands; ++j) {
        Complex* col_j = guess->data() + static_cast<std::ptrdiff_t>(j) * n_pw;
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < n_good; ++k) {
                const Complex* col_k = guess->data() + static_cast<std::ptrdiff_t>(k) * n_pw;
                Complex dot{0.0, 0.0};
                for (int ig = 0; ig < n_pw; ++ig) {
                    dot += std::conj(col_k[ig]) * col_j[ig];
                }
                for (int ig = 0; ig < n_pw; ++ig) {
                    col_j[ig] -= dot * col_k[ig];
                }
            }
        }
        double nrm2 = 0.0;
        for (int ig = 0; ig < n_pw; ++ig) {
            nrm2 += std::norm(col_j[ig]);
        }
        if (!(nrm2 > 1e-28)) {
            continue;
        }
        const double inv_nrm = 1.0 / std::sqrt(nrm2);
        for (int ig = 0; ig < n_pw; ++ig) {
            col_j[ig] *= inv_nrm;
        }
        if (j != n_good) {
            Complex* col_good = guess->data() + static_cast<std::ptrdiff_t>(n_good) * n_pw;
            for (int ig = 0; ig < n_pw; ++ig) {
                std::swap(col_good[ig], col_j[ig]);
            }
        }
        ++n_good;
    }
    if (n_good < n_bands) {
        throw std::runtime_error("orthonormalize_wavefunction_guess: could not form enough independent vectors");
    }
}

std::array<int, 3> resolve_random_seed_triplet(const ScfSettings& settings) {
    if (settings.random_seed.size() >= 3) {
        return {
            settings.random_seed[0],
            settings.random_seed[1],
            settings.random_seed[2],
        };
    }
    // VASP documents a clock-based default RANDOM_SEED.  MaterialDFT keeps the
    // scratch-start default reproducible unless the user supplies RANDOM_SEED.
    return {248489752, 0, 0};
}

std::vector<Complex> build_vasp_iniwav_guess_for_kpoint(
    int iniwav,
    int spin_index,
    int ik,
    int n_pw_k,
    int n_bands,
    const std::vector<double>& kin_k,
    double random_kinetic_damping,
    VaspDefaultRandomGenerator* rng
) {
    if (n_pw_k <= 0 || n_bands <= 0 || n_bands > n_pw_k) {
        throw std::invalid_argument("build_vasp_iniwav_guess_for_kpoint: invalid dimensions");
    }
    std::vector<Complex> guess(static_cast<std::size_t>(n_pw_k) * n_bands, Complex{0.0, 0.0});
    if (iniwav == 0) {
        std::vector<int> order(static_cast<std::size_t>(n_pw_k));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const double ka = kin_k[static_cast<std::size_t>(a)];
            const double kb = kin_k[static_cast<std::size_t>(b)];
            if (ka == kb) {
                return a < b;
            }
            return ka < kb;
        });
        for (int band = 0; band < n_bands; ++band) {
            guess[static_cast<std::size_t>(order[static_cast<std::size_t>(band)] + n_pw_k * band)] =
                Complex{1.0, 0.0};
        }
        return guess;
    }
    if (iniwav != 1) {
        throw std::invalid_argument("build_vasp_iniwav_guess_for_kpoint: INIWAV must be 0 or 1");
    }
    if (rng == nullptr) {
        throw std::invalid_argument("build_vasp_iniwav_guess_for_kpoint: null RNG");
    }
    double max_kin = 0.0;
    if (random_kinetic_damping > 0.0) {
        for (double kin : kin_k) {
            max_kin = std::max(max_kin, kin);
        }
    }
    (void)spin_index;
    (void)ik;
    for (int band = 0; band < n_bands; ++band) {
        for (int ig = 0; ig < n_pw_k; ++ig) {
            const double re = rng->next() - 0.5;
            const double im = rng->next() - 0.5;
            double envelope = 1.0;
            if (random_kinetic_damping > 0.0 && max_kin > 0.0) {
                envelope = std::exp(
                    -random_kinetic_damping * kin_k[static_cast<std::size_t>(ig)] / max_kin);
            }
            guess[static_cast<std::size_t>(ig + n_pw_k * band)] =
                envelope * Complex{re, im};
        }
    }
    orthonormalize_wavefunction_guess(&guess, n_pw_k, n_bands);
    return guess;
}

double oszicar_total_no_entropy_ha(
    const PlaneWaveBasis& pw,
    const ScfSettings& settings,
    const std::vector<double>& rho_total_in,
    double e_band_raw_ha,
    double e_hartree_ha,
    double e_vh_rho_ha,
    double e_xc_ha,
    double e_vxc_rho_ha,
    double e_band_xc_shift_ha,
    double e_band_occupied_electron_sum,
    double paw_dc_left_ha,
    double paw_dc_right_ha) {
    const double e_denc_ha = e_hartree_ha - e_vh_rho_ha;
    const double e_vxc_unshifted_ha =
        e_vxc_rho_ha + e_band_xc_shift_ha * e_band_occupied_electron_sum;
    double e_xcenc_ha = e_xc_ha - e_vxc_unshifted_ha;
    const std::size_t fft_size =
        static_cast<std::size_t>(pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2]);
    if (settings.oszicar_use_smooth_pbe_xcenc
        && rho_total_in.size() == fft_size) {
        e_xcenc_ha = smooth_pbe_xcenc_unpolarized(
            pw,
            rho_total_in,
            settings.rho_core_r,
            "SCF incremental OSZICAR smooth PBE XCENC").total_ha;
    }
    return e_band_raw_ha
        + settings.oszicar_static_energy_shift_ha
        + e_denc_ha
        + e_xcenc_ha
        + paw_dc_left_ha
        + paw_dc_right_ha;
}

std::vector<double> hartree_potential_r_from_density(
    const PlaneWaveBasis& pw,
    const std::vector<double>& rho_r
);

std::vector<double> kerker_precondition_residual_r(
    const PlaneWaveBasis& pw,
    FFT3D& fft,
    const std::vector<double>& residual_r,
    double k_tf_bohr_inv
);

double density_weighted_average_unpolarized(
    const std::vector<double>& rho_r,
    const std::vector<double>& v_r,
    double dv
);

double integrate_real_space_density(
    const std::vector<double>& rho_r,
    double dv
) {
    double integral = 0.0;
    for (double value : rho_r) {
        integral += value * dv;
    }
    return integral;
}

std::vector<double> restrict_real_grid_to_fft_size(
    const std::vector<double>& values,
    const std::array<int, 3>& from_fft_size,
    const std::array<int, 3>& to_fft_size,
    const char* context
) {
    const int from_nx = from_fft_size[0];
    const int from_ny = from_fft_size[1];
    const int from_nz = from_fft_size[2];
    const int to_nx = to_fft_size[0];
    const int to_ny = to_fft_size[1];
    const int to_nz = to_fft_size[2];
    if (from_nx <= 0 || from_ny <= 0 || from_nz <= 0
        || to_nx <= 0 || to_ny <= 0 || to_nz <= 0) {
        throw std::invalid_argument(std::string(context) + ": invalid FFT dimensions");
    }
    const int from_grid = from_nx * from_ny * from_nz;
    const int to_grid = to_nx * to_ny * to_nz;
    if (static_cast<int>(values.size()) != from_grid) {
        throw std::invalid_argument(std::string(context) + ": source grid size mismatch");
    }
    if (from_fft_size == to_fft_size) {
        return values;
    }
    if ((from_nx % to_nx) != 0 || (from_ny % to_ny) != 0 || (from_nz % to_nz) != 0) {
        throw std::invalid_argument(
            std::string(context) + ": target FFT grid must divide source FFT grid");
    }

    FFT3D fft_from(from_nx, from_ny, from_nz);
    FFT3D fft_to(to_nx, to_ny, to_nz);
    std::vector<Complex> from_r(static_cast<std::size_t>(from_grid), Complex{0.0, 0.0});
    std::vector<Complex> from_g(static_cast<std::size_t>(from_grid), Complex{0.0, 0.0});
    std::vector<Complex> to_g(static_cast<std::size_t>(to_grid), Complex{0.0, 0.0});
    std::vector<Complex> to_r(static_cast<std::size_t>(to_grid), Complex{0.0, 0.0});
    for (int i = 0; i < from_grid; ++i) {
        from_r[static_cast<std::size_t>(i)] = Complex{values[static_cast<std::size_t>(i)], 0.0};
    }

    fft_from.forward(from_r.data(), from_g.data());
    const double fft_coeff_scale = static_cast<double>(to_grid) / static_cast<double>(from_grid);
    for (int ix = 0; ix < to_nx; ++ix) {
        if (to_nx % 2 == 0 && ix == to_nx / 2) {
            continue;
        }
        const int gx = signed_miller_from_fft_index(ix, to_nx);
        const int src_ix = wrap_index(gx, from_nx);
        for (int iy = 0; iy < to_ny; ++iy) {
            if (to_ny % 2 == 0 && iy == to_ny / 2) {
                continue;
            }
            const int gy = signed_miller_from_fft_index(iy, to_ny);
            const int src_iy = wrap_index(gy, from_ny);
            for (int iz = 0; iz < to_nz; ++iz) {
                if (to_nz % 2 == 0 && iz == to_nz / 2) {
                    continue;
                }
                const int gz = signed_miller_from_fft_index(iz, to_nz);
                const int src_iz = wrap_index(gz, from_nz);
                const int dst = flat_index_3d(ix, iy, iz, to_ny, to_nz);
                const int src = flat_index_3d(src_ix, src_iy, src_iz, from_ny, from_nz);
                to_g[static_cast<std::size_t>(dst)] =
                    fft_coeff_scale * from_g[static_cast<std::size_t>(src)];
            }
        }
    }
    fft_to.backward(to_g.data(), to_r.data());

    std::vector<double> restricted(static_cast<std::size_t>(to_grid), 0.0);
    for (int i = 0; i < to_grid; ++i) {
        restricted[static_cast<std::size_t>(i)] = std::real(to_r[static_cast<std::size_t>(i)]);
    }
    return restricted;
}

std::string normalize_xc_label(const std::string& xc_raw) {
    std::string normalized;
    normalized.reserve(xc_raw.size());
    for (char ch : xc_raw) {
        if (std::isalnum(static_cast<unsigned char>(ch)) != 0) {
            normalized.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
        }
    }
    if (normalized == "LI") {
        return "LIBXC";
    }
    return normalized;
}

std::string normalize_algo_label(const std::string& algo_raw) {
    std::string normalized;
    normalized.reserve(algo_raw.size());
    for (char ch : algo_raw) {
        if (std::isalnum(static_cast<unsigned char>(ch)) != 0) {
            normalized.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
        }
    }
    if (normalized.empty()) {
        return "NORMAL";
    }
    return normalized;
}

void maybe_dump_libxc_gga_unpolarized_csv(
    const std::string& functional,
    const std::vector<double>& rho,
    const std::vector<double>& sigma,
    const std::vector<double>& exc_x,
    const std::vector<double>& exc_c,
    const std::vector<double>& exc_total,
    const std::vector<double>& vrho_x,
    const std::vector<double>& vrho_c,
    const std::vector<double>& vrho_total,
    const std::vector<double>& v_xc,
    const std::vector<double>& vsigma_x,
    const std::vector<double>& vsigma_c,
    const std::vector<double>& vsigma_total
) {
    const char* csv_path = std::getenv("MaterialDFT_LIBXC_GGA_UNPOL_CSV");
    if (csv_path == nullptr || csv_path[0] == '\0') {
        return;
    }

    const std::size_t n = rho.size();
    if (sigma.size() != n
        || exc_x.size() != n
        || exc_c.size() != n
        || exc_total.size() != n
        || vrho_x.size() != n
        || vrho_c.size() != n
        || vrho_total.size() != n
        || v_xc.size() != n
        || vsigma_x.size() != n
        || vsigma_c.size() != n
        || vsigma_total.size() != n) {
        return;
    }

    static std::atomic<long long> call_counter{0};
    static std::mutex io_mutex;
    const long long call_id = 1LL + call_counter.fetch_add(1, std::memory_order_relaxed);

    std::lock_guard<std::mutex> lock(io_mutex);
    std::FILE* handle = std::fopen(csv_path, "a");
    if (handle == nullptr) {
        return;
    }

    if (std::ftell(handle) == 0) {
        std::fprintf(
            handle,
            "call_id,functional,grid_index,"
            "rho,sigma,"
            "exc_x,exc_c,exc_total,"
            "vrho_x,vrho_c,vrho_total,"
            "v_xc,"
            "vsigma_x,vsigma_c,vsigma_total\n"
        );
    }

    for (std::size_t i = 0; i < n; ++i) {
        std::fprintf(
            handle,
            "%lld,%s,%zu,"
            "%.17e,%.17e,"
            "%.17e,%.17e,%.17e,"
            "%.17e,%.17e,%.17e,"
            "%.17e,"
            "%.17e,%.17e,%.17e\n",
            call_id,
            functional.c_str(),
            i,
            rho[i],
            sigma[i],
            exc_x[i],
            exc_c[i],
            exc_total[i],
            vrho_x[i],
            vrho_c[i],
            vrho_total[i],
            2.0 * v_xc[i],
            vsigma_x[i],
            vsigma_c[i],
            vsigma_total[i]
        );
    }
    std::fclose(handle);
}

enum class DensityMixingMode {
    Linear,
    Pulay,
    Broyden2,
};

struct DensityMixingConfig {
    DensityMixingMode mode = DensityMixingMode::Linear;
    std::string scheme_label = "linear";
    int imix_effective = 0;
    double amix = 0.5;
    double bmix_ang_inv = 1.5;
    bool kerker_enabled = true;
    bool adaptive_linear_mixing = true;
    double kerker_q0_bohr_inv = 1.5 * BOHR_TO_ANG;
};

DensityMixingConfig resolve_density_mixing_config(const ScfSettings& settings) {
    DensityMixingConfig cfg;
    cfg.amix = (settings.amix > 0.0) ? settings.amix : settings.mix_beta;
    if (!(cfg.amix > 0.0 && cfg.amix <= 1.0)) {
        throw std::invalid_argument("run_scf_kpoints_hartree: AMIX/mix_beta must be in (0, 1]");
    }

    const int imix = settings.imix;
    if (imix < -1) {
        throw std::invalid_argument("run_scf_kpoints_hartree: IMIX must be -1 or a supported non-negative code");
    }
    if (imix < 0) {
        if (settings.use_anderson) {
            cfg.mode = DensityMixingMode::Broyden2;
            cfg.scheme_label = "broyden2";
            cfg.imix_effective = 4;
        } else {
            cfg.mode = DensityMixingMode::Linear;
            cfg.scheme_label = "linear";
            cfg.imix_effective = 0;
        }
    } else if (imix == 0) {
        cfg.mode = DensityMixingMode::Linear;
        cfg.scheme_label = "linear";
        cfg.imix_effective = 0;
    } else if (imix == 1) {
        cfg.mode = DensityMixingMode::Linear;
        cfg.scheme_label = "kerker";
        cfg.imix_effective = imix;
        cfg.adaptive_linear_mixing = false;
    } else if (imix == 4) {
        cfg.mode = DensityMixingMode::Broyden2;
        cfg.scheme_label = "broyden2";
        cfg.imix_effective = imix;
    } else if (imix == 2 || imix == 5) {
        cfg.mode = DensityMixingMode::Broyden2;
        cfg.scheme_label = "broyden2";
        cfg.imix_effective = imix;
    } else {
        throw std::invalid_argument(
            "run_scf_kpoints_hartree: unsupported IMIX; supported values are 0, 1, 2, 4, 5"
        );
    }

    double bmix_ang_inv = settings.bmix;
    if (bmix_ang_inv < 0.0) {
        bmix_ang_inv = 1.0;
    }
    if (!(bmix_ang_inv >= 0.0)) {
        throw std::invalid_argument("run_scf_kpoints_hartree: BMIX must be non-negative");
    }
    cfg.bmix_ang_inv = bmix_ang_inv;
    cfg.kerker_enabled = (bmix_ang_inv > 0.0);
    cfg.kerker_q0_bohr_inv = cfg.kerker_enabled ? bmix_ang_inv * BOHR_TO_ANG : 0.0;
    return cfg;
}

// Formula: w_norm = w_raw / sum_k(w_raw_k)
// Example input: w_raw=2.0, sum=5.0
// Example output: w_norm=0.4
double normalized_kpoint_weight(double raw_weight, double weight_sum) {
    return raw_weight / weight_sum;
}

std::vector<double> normalize_kpoint_weights_checked(const std::vector<double>& kpoint_weights) {
    std::vector<double> norm_weights = kpoint_weights;
    double weight_sum = 0.0;
    for (double wk : norm_weights) {
        if (!std::isfinite(wk) || wk < 0.0) {
            throw std::invalid_argument(
                "run_scf_kpoints_hartree: k-point weights must be finite and non-negative");
        }
        weight_sum += wk;
    }
    if (weight_sum <= 0.0) {
        throw std::invalid_argument(
            "run_scf_kpoints_hartree: at least one k-point weight must be positive");
    }
    for (double& wk : norm_weights) {
        wk = normalized_kpoint_weight(wk, weight_sum);
    }
    return norm_weights;
}

// select_effective_nbands moved outside anonymous namespace (defined after line 2310)

// Formula: half = 0.5 * x
// Example input: x=3.2
// Example output: half=1.6
double half_value(double value) {
    return 0.5 * value;
}

// Formula: avg = 0.5 * (a + b)
// Example input: a=2.0, b=6.0
// Example output: avg=4.0
double average_pair(double a, double b) {
    return half_value(a + b);
}

// Formula: v_sum = a + b + c
// Example input: a=1.0, b=2.0, c=3.0
// Example output: v_sum=6.0
double sum_three_terms(double a, double b, double c) {
    return a + b + c;
}

// Formula: m = max(m_old, |x|)
// Example input: m_old=0.7, x=-1.2
// Example output: m=1.2
double running_max_abs(double current_max, double value) {
    return std::max(current_max, std::abs(value));
}

// Formula: beta_{n+1} =
//   max(0.05, 0.5*beta_n), if r_n > 1.02*r_{n-1}
//   min(beta_max, 1.2*beta_n), if r_n < 0.7*r_{n-1}
//   beta_n, otherwise
// Example input: beta_n=0.4, r_n=0.03, r_{n-1}=0.05, beta_max=0.6
// Example output: beta_{n+1}=0.48
double adaptive_linear_mixing_beta(
    double beta_dynamic,
    double residual_inf,
    double prev_residual_inf,
    double beta_max
) {
    if (!std::isfinite(prev_residual_inf)) {
        return beta_dynamic;
    }
    if (residual_inf > 1.02 * prev_residual_inf) {
        return std::max(0.05, 0.5 * beta_dynamic);
    }
    if (residual_inf < 0.7 * prev_residual_inf) {
        return std::min(beta_max, 1.2 * beta_dynamic);
    }
    return beta_dynamic;
}

// Formula: rho_new = rho_old + beta * residual
// Example input: rho_old=0.50, beta=0.20, residual=-0.10
// Example output: rho_new=0.48
double linear_density_mix_update(
    double rho_old,
    double beta_dynamic,
    double residual
) {
    return rho_old + beta_dynamic * residual;
}

// Formula: n_up = 0.5 * (n_total + m)
// Example input: n_total=10, m=2
// Example output: n_up=6
double spin_up_target_from_total_and_magnetization(double n_total, double magnetization) {
    return half_value(n_total + magnetization);
}

// Formula: n_dn = n_total - n_up
// Example input: n_total=10, n_up=6
// Example output: n_dn=4
double spin_dn_target_from_total_and_up(double n_total, double n_up_target) {
    return n_total - n_up_target;
}

// Formula: ratio = n_spin_target / n_total, fallback=0.5 when n_total~0
// Example input: n_spin_target=3, n_total=10
// Example output: ratio=0.3
double spin_channel_ratio_from_target(double n_spin_target, double n_total) {
    return (n_total > 1e-12) ? (n_spin_target / n_total) : 0.5;
}

// Formula: rho_spin = ratio * rho_total
// Example input: ratio=0.3, rho_total=2.0
// Example output: rho_spin=0.6
double spin_channel_density_from_total(double ratio, double rho_total) {
    return ratio * rho_total;
}

// Formula: n_target = n_occ - 0.5 * int rho_aug(r) dr
// Example input: n_occ=5.4, rho_aug_integral=0.8
// Example output: n_target=5.0
double spin_target_from_occupancy_and_aug_integral(
    double n_occupied,
    double rho_aug_integral
) {
    return n_occupied - half_value(rho_aug_integral);
}

// Formula: n_tilde_target = n_total - int rho_aug(r) dr
// Example input: n_total=8.0, rho_aug_integral=1.2
// Example output: n_tilde_target=6.8
double tilde_target_electrons_from_total_and_aug(
    double n_total,
    double rho_aug_integral
) {
    return n_total - rho_aug_integral;
}

// Formula: n_tilde_target = (n_tilde_raw > floor) ? n_tilde_raw : n_total_fallback
// Example input: n_tilde_raw=-0.2, n_total_fallback=8.0, floor=1e-8
// Example output: n_tilde_target=8.0
double sanitize_tilde_target_electrons(
    double n_tilde_raw,
    double n_total_fallback,
    double floor = 1e-8
) {
    return (n_tilde_raw > floor) ? n_tilde_raw : n_total_fallback;
}

struct SpinTargetElectrons {
    double n_up_target = 0.0;
    double n_dn_target = 0.0;
};

// Formula:
//   n_up_target = n_up_occ - 0.5 * int rho_aug(r)dr
//   n_dn_target = n_dn_occ - 0.5 * int rho_aug(r)dr
//   fallback: if either target <= floor, use n_up_occ/n_dn_occ directly
// Example input: n_up_occ=4.1, n_dn_occ=3.9, aug_int=0.2
// Example output: n_up_target=4.0, n_dn_target=3.8
SpinTargetElectrons spin_targets_from_occupation_and_aug_integral(
    double n_up_occupied,
    double n_dn_occupied,
    double rho_aug_integral,
    double floor = 1e-8
) {
    SpinTargetElectrons out;
    out.n_up_target = spin_target_from_occupancy_and_aug_integral(n_up_occupied, rho_aug_integral);
    out.n_dn_target = spin_target_from_occupancy_and_aug_integral(n_dn_occupied, rho_aug_integral);
    if (!(out.n_up_target > floor) || !(out.n_dn_target > floor)) {
        out.n_up_target = n_up_occupied;
        out.n_dn_target = n_dn_occupied;
    }
    return out;
}

// Formula: rho_total = rho_tilde + rho_aug
// Example input: rho_tilde=1.2, rho_aug=0.3
// Example output: rho_total=1.5
double total_density_from_tilde_and_aug(double rho_tilde, double rho_aug) {
    return rho_tilde + rho_aug;
}

// Formula: rho_eff_spin = rho_tilde_spin + 0.5 * rho_aug
// Example input: rho_tilde_spin=0.7, rho_aug=0.4
// Example output: rho_eff_spin=0.9
double spin_effective_density_with_half_aug(double rho_tilde_spin, double rho_aug) {
    return rho_tilde_spin + half_value(rho_aug);
}

// Formula: residual = rho_new - rho_old
// Example input: rho_new=1.05, rho_old=1.00
// Example output: residual=0.05
double density_residual(double rho_new, double rho_old) {
    return rho_new - rho_old;
}

// Formula: m_contrib = (rho_up - rho_dn) * dV
// Example input: rho_up=0.8, rho_dn=0.3, dV=0.2
// Example output: m_contrib=0.1
double magnetization_integrand_contribution(double rho_up, double rho_dn, double dv) {
    return (rho_up - rho_dn) * dv;
}

// Formula: N_occ = sum_{k,b} f_{k,b}
// Example input: [[2.0, 1.0], [2.0, 0.5]]
// Example output: N_occ=5.5
double total_occupied_electrons_from_occupations(
    const std::vector<std::vector<double>>& occupations_by_k
) {
    double sum = 0.0;
    for (const auto& occ_k : occupations_by_k) {
        for (double occ : occ_k) {
            sum += occ;
        }
    }
    return sum;
}

double signed_weighted_eigenvalue_change(
    const std::vector<std::vector<double>>& old_eigenvalues_by_k,
    const std::vector<std::vector<double>>& new_eigenvalues_by_k,
    const std::vector<std::vector<double>>& occupations_by_k,
    double fallback_ha
) {
    if (old_eigenvalues_by_k.size() != new_eigenvalues_by_k.size()
        || old_eigenvalues_by_k.size() != occupations_by_k.size()) {
        return fallback_ha;
    }
    double sum = 0.0;
    for (std::size_t ik = 0; ik < new_eigenvalues_by_k.size(); ++ik) {
        if (old_eigenvalues_by_k[ik].size() != new_eigenvalues_by_k[ik].size()
            || occupations_by_k[ik].size() != new_eigenvalues_by_k[ik].size()) {
            return fallback_ha;
        }
        for (std::size_t band = 0; band < new_eigenvalues_by_k[ik].size(); ++band) {
            sum += occupations_by_k[ik][band]
                * (new_eigenvalues_by_k[ik][band] - old_eigenvalues_by_k[ik][band]);
        }
    }
    return sum;
}

double abs_weighted_eigenvalue_change(
    const std::vector<std::vector<double>>& old_eigenvalues_by_k,
    const std::vector<std::vector<double>>& new_eigenvalues_by_k,
    const std::vector<std::vector<double>>& occupations_by_k,
    double fallback_ha
) {
    if (old_eigenvalues_by_k.size() != new_eigenvalues_by_k.size()
        || old_eigenvalues_by_k.size() != occupations_by_k.size()) {
        return fallback_ha;
    }
    double sum = 0.0;
    for (std::size_t ik = 0; ik < new_eigenvalues_by_k.size(); ++ik) {
        if (old_eigenvalues_by_k[ik].size() != new_eigenvalues_by_k[ik].size()
            || occupations_by_k[ik].size() != new_eigenvalues_by_k[ik].size()) {
            return fallback_ha;
        }
        for (std::size_t band = 0; band < new_eigenvalues_by_k[ik].size(); ++band) {
            sum += occupations_by_k[ik][band]
                * std::abs(new_eigenvalues_by_k[ik][band] - old_eigenvalues_by_k[ik][band]);
        }
    }
    return sum;
}

double weighted_kpoint_eigensolver_change(
    const std::vector<double>& raw_change_by_k_ha,
    const std::vector<double>& kpoint_weights,
    double max_occupation_per_state,
    double fallback_ha
) {
    if (raw_change_by_k_ha.size() != kpoint_weights.size()) {
        return fallback_ha;
    }
    double sum = 0.0;
    for (std::size_t ik = 0; ik < raw_change_by_k_ha.size(); ++ik) {
        if (!std::isfinite(raw_change_by_k_ha[ik])) {
            return fallback_ha;
        }
        sum += kpoint_weights[ik] * max_occupation_per_state * raw_change_by_k_ha[ik];
    }
    return sum;
}

double weighted_band_eigensolver_change(
    const std::vector<std::vector<double>>& band_change_by_k_ha,
    const std::vector<std::vector<double>>& raw_occupations_by_k,
    const std::vector<double>& kpoint_weights,
    double max_occupation_per_state,
    double fallback_ha
) {
    if (band_change_by_k_ha.size() != raw_occupations_by_k.size()
        || band_change_by_k_ha.size() != kpoint_weights.size()) {
        return fallback_ha;
    }
    double sum = 0.0;
    for (std::size_t ik = 0; ik < band_change_by_k_ha.size(); ++ik) {
        if (band_change_by_k_ha[ik].size() != raw_occupations_by_k[ik].size()) {
            return fallback_ha;
        }
        for (std::size_t band = 0; band < band_change_by_k_ha[ik].size(); ++band) {
            if (!std::isfinite(band_change_by_k_ha[ik][band])) {
                return fallback_ha;
            }
            const double bounded_occ =
                std::clamp(raw_occupations_by_k[ik][band], 0.0, 1.0);
            sum += kpoint_weights[ik] * max_occupation_per_state
                * bounded_occ * band_change_by_k_ha[ik][band];
        }
    }
    return sum;
}

double weighted_wave_residual_rms(
    const std::vector<std::vector<double>>& residual_norms_by_k,
    const std::vector<std::vector<double>>& occupations_by_k,
    int n_bands
) {
    if (n_bands <= 0 || residual_norms_by_k.size() != occupations_by_k.size()) {
        return 0.0;
    }
    double sum = 0.0;
    for (std::size_t ik = 0; ik < residual_norms_by_k.size(); ++ik) {
        if (residual_norms_by_k[ik].size() != occupations_by_k[ik].size()) {
            return 0.0;
        }
        for (std::size_t band = 0; band < residual_norms_by_k[ik].size(); ++band) {
            sum += occupations_by_k[ik][band] * residual_norms_by_k[ik][band];
        }
    }
    return sum / static_cast<double>(n_bands);
}

double real_space_density_l2_norm(const std::vector<double>& residual_r, double dv) {
    if (!(dv > 0.0)) {
        return 0.0;
    }
    double norm_sq = 0.0;
    for (double value : residual_r) {
        norm_sq += value * value * dv;
    }
    return std::sqrt(std::max(0.0, norm_sq));
}

bool should_reset_convergence_for_nonlocal_mismatch(
    bool has_nonlocal,
    double smearing_sigma_ha,
    bool converged_now,
    double nl_mismatch_ha
) {
    return has_nonlocal
        && smearing_sigma_ha <= 1e-12
        && converged_now
        && nl_mismatch_ha > 1e-8;
}

bool should_throw_for_nonlocal_mismatch(
    bool has_nonlocal,
    double smearing_sigma_ha,
    double rho_tol_inf,
    bool converged_now,
    double nl_mismatch_ha
) {
    return has_nonlocal
        && smearing_sigma_ha <= 1e-12
        && rho_tol_inf <= 1e-8
        && converged_now
        && nl_mismatch_ha > 1e-8;
}

std::string nonlocal_mismatch_error_message(const EnergyComponents& energy) {
    return
        "run_scf_kpoints_hartree: converged nonlocal energy mismatch exceeds tolerance; "
        "e_nl_matrix=" + std::to_string(energy.e_nl_matrix_ha) +
        " Ha, e_nl_residual=" + std::to_string(energy.e_nl_residual_ha) +
        " Ha, |delta|=" + std::to_string(energy.e_nl_mismatch_ha) + " Ha";
}

struct UnpolarizedPotentialFields {
    std::vector<double> v_eff_r;
    std::vector<double> v_smooth_electro_r;
};

struct SpinPotentialFields {
    std::vector<double> v_eff_up_r;
    std::vector<double> v_eff_dn_r;
    std::vector<double> v_eff_avg_r;
    std::vector<double> v_smooth_electro_r;
};

struct SpinEffectiveDensityFields {
    std::vector<double> rho_total_r;
    std::vector<double> rho_up_effective_r;
    std::vector<double> rho_dn_effective_r;
};

struct SpinOccupationChannels {
    std::vector<std::vector<double>> occupations_up_by_k;
    std::vector<std::vector<double>> occupations_dn_by_k;
};

struct ChannelSolveWithOverlapFallbackResult {
    std::vector<std::vector<double>> eigenvalues_by_k;
    std::vector<std::vector<double>> initial_eigenvalues_by_k;
    std::vector<std::vector<double>> initial_residual_norms_by_k;
    std::vector<std::vector<double>> residual_norms_by_k;
    std::vector<double> eigensolver_eval_change_by_k_ha;
    std::vector<std::vector<double>> eigensolver_band_eval_change_by_k_ha;
    std::vector<std::vector<Complex>> eigenvectors_by_k;
    bool davidson_nonconverged = false;
    bool rmm_nonconverged = false;
    bool overlap_fallback_triggered = false;
    double generalized_residual_raw = 0.0;
    double generalized_residual_final = 0.0;
    int ncg = 0;
};

struct SingleChannelPawAugmentationSummary {
    std::vector<double> rho_aug_r;
    double rho_aug_integral = 0.0;
    double rho_aug_abs_max = 0.0;
    double projector_overlap_abs_max = 0.0;
    double rho_matrix_abs_max = 0.0;
    double onsite_total_ha = 0.0;
    double onsite_kin_ha = 0.0;
    double onsite_hartree_ha = 0.0;
    double onsite_xc_ha = 0.0;
    double onsite_rho_matrix_delta_norm = 0.0;
};

struct SpinPawAugmentationSummary {
    std::vector<double> rho_aug_r;
    double rho_aug_integral = 0.0;
    double rho_aug_abs_max = 0.0;
    double projector_overlap_abs_max = 0.0;
    double rho_matrix_abs_max = 0.0;
    double onsite_total_ha = 0.0;
    double onsite_kin_ha = 0.0;
    double onsite_hartree_ha = 0.0;
    double onsite_xc_ha = 0.0;
    double onsite_rho_matrix_delta_norm = 0.0;
};

std::vector<double> spin_tilde_density_sum(
    const std::vector<double>& rho_up_tilde_r,
    const std::vector<double>& rho_dn_tilde_r
) {
    if (rho_up_tilde_r.size() != rho_dn_tilde_r.size()) {
        throw std::invalid_argument("spin_tilde_density_sum: spin density size mismatch");
    }
    std::vector<double> rho_tilde_r(rho_up_tilde_r.size(), 0.0);
    for (std::size_t i = 0; i < rho_tilde_r.size(); ++i) {
        rho_tilde_r[i] = rho_up_tilde_r[i] + rho_dn_tilde_r[i];
    }
    return rho_tilde_r;
}

// Formula:
//   evals_combined = [evals_up(k0..kN-1), evals_dn(k0..kN-1)]
//   weights_combined = [w(k0..kN-1), w(k0..kN-1)]
// Example input: evals_up=[[1],[2]], evals_dn=[[3],[4]], w=[0.6,0.4]
// Example output: evals_combined=[[1],[2],[3],[4]], weights_combined=[0.6,0.4,0.6,0.4]
std::pair<std::vector<std::vector<double>>, std::vector<double>>
pack_spin_eigenvalues_and_weights_for_occupation(
    const std::vector<std::vector<double>>& eigenvalues_up_by_k,
    const std::vector<std::vector<double>>& eigenvalues_dn_by_k,
    const std::vector<double>& kpoint_weights
) {
    const int n_k = static_cast<int>(kpoint_weights.size());
    if (static_cast<int>(eigenvalues_up_by_k.size()) != n_k
        || static_cast<int>(eigenvalues_dn_by_k.size()) != n_k) {
        throw std::invalid_argument("pack_spin_eigenvalues_and_weights_for_occupation: k-point size mismatch");
    }
    std::vector<std::vector<double>> combined_evals;
    std::vector<double> combined_weights;
    combined_evals.reserve(static_cast<std::size_t>(2 * n_k));
    combined_weights.reserve(static_cast<std::size_t>(2 * n_k));
    for (int ik = 0; ik < n_k; ++ik) {
        combined_evals.push_back(eigenvalues_up_by_k[static_cast<std::size_t>(ik)]);
        combined_weights.push_back(kpoint_weights[static_cast<std::size_t>(ik)]);
    }
    for (int ik = 0; ik < n_k; ++ik) {
        combined_evals.push_back(eigenvalues_dn_by_k[static_cast<std::size_t>(ik)]);
        combined_weights.push_back(kpoint_weights[static_cast<std::size_t>(ik)]);
    }
    return std::make_pair(std::move(combined_evals), std::move(combined_weights));
}

// Formula:
//   occ_up(k) = occ_combined(k)
//   occ_dn(k) = occ_combined(k + n_k)
// Example input: occ_combined=[[0.9],[0.8],[0.7],[0.6]], n_k=2
// Example output: occ_up=[[0.9],[0.8]], occ_dn=[[0.7],[0.6]]
SpinOccupationChannels unpack_spin_occupations_from_combined(
    const std::vector<std::vector<double>>& occupations_combined_by_k,
    int n_k
) {
    if (n_k <= 0 || static_cast<int>(occupations_combined_by_k.size()) != 2 * n_k) {
        throw std::invalid_argument("unpack_spin_occupations_from_combined: combined occupation size mismatch");
    }
    SpinOccupationChannels out;
    out.occupations_up_by_k.resize(static_cast<std::size_t>(n_k));
    out.occupations_dn_by_k.resize(static_cast<std::size_t>(n_k));
    for (int ik = 0; ik < n_k; ++ik) {
        out.occupations_up_by_k[static_cast<std::size_t>(ik)] =
            occupations_combined_by_k[static_cast<std::size_t>(ik)];
        out.occupations_dn_by_k[static_cast<std::size_t>(ik)] =
            occupations_combined_by_k[static_cast<std::size_t>(ik + n_k)];
    }
    return out;
}

// Formula: rho_total(r) = rho_tilde(r) + rho_aug(r)
// Example input: rho_tilde=[1.0, 0.8], rho_aug=[0.2, -0.1]
// Example output: rho_total=[1.2, 0.7]
std::vector<double> total_density_from_tilde_and_aug_grid(
    const std::vector<double>& rho_tilde_r,
    const std::vector<double>& rho_aug_r
) {
    if (rho_tilde_r.size() != rho_aug_r.size()) {
        throw std::invalid_argument("total_density_from_tilde_and_aug_grid: size mismatch");
    }
    std::vector<double> rho_total_r(rho_tilde_r.size(), 0.0);
    for (std::size_t i = 0; i < rho_total_r.size(); ++i) {
        rho_total_r[i] = total_density_from_tilde_and_aug(rho_tilde_r[i], rho_aug_r[i]);
    }
    return rho_total_r;
}

void clear_unbalanced_fft_components_inplace(
    const PlaneWaveBasis& pw,
    std::vector<double>* rho_r
) {
    if (rho_r == nullptr) {
        throw std::invalid_argument("clear_unbalanced_fft_components_inplace: null density");
    }
    const int nx = pw.fft_size[0];
    const int ny = pw.fft_size[1];
    const int nz = pw.fft_size[2];
    const int n_grid = nx * ny * nz;
    if (static_cast<int>(rho_r->size()) != n_grid) {
        throw std::invalid_argument(
            "clear_unbalanced_fft_components_inplace: density size mismatch with FFT grid");
    }
    if (nx % 2 != 0 || ny % 2 != 0 || nz % 2 != 0) {
        return;
    }

    FFT3D fft(nx, ny, nz);
    std::vector<Complex> rho_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> rho_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    for (int i = 0; i < n_grid; ++i) {
        rho_c[static_cast<std::size_t>(i)] =
            Complex{(*rho_r)[static_cast<std::size_t>(i)], 0.0};
    }
    fft.forward(rho_c.data(), rho_g.data());
    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int iz = 0; iz < nz; ++iz) {
                if (ix == nx / 2 || iy == ny / 2 || iz == nz / 2) {
                    rho_g[static_cast<std::size_t>(flat_index_3d(ix, iy, iz, ny, nz))] =
                        Complex{0.0, 0.0};
                }
            }
        }
    }
    fft.backward(rho_g.data(), rho_c.data());
    for (int i = 0; i < n_grid; ++i) {
        (*rho_r)[static_cast<std::size_t>(i)] =
            std::real(rho_c[static_cast<std::size_t>(i)]);
    }
}

// Add partial core correction (PCC/NLCC) density to valence density for XC evaluation.
// Returns rho_val + rho_core if core is non-empty, otherwise returns rho_val unchanged.
std::vector<double> add_core_density_for_xc(
    const std::vector<double>& rho_val_r,
    const std::vector<double>& rho_core_r
) {
    if (rho_core_r.empty()) {
        return rho_val_r;
    }
    if (rho_val_r.size() != rho_core_r.size()) {
        throw std::invalid_argument("add_core_density_for_xc: size mismatch");
    }
    std::vector<double> rho_xc_r(rho_val_r.size());
    for (std::size_t i = 0; i < rho_val_r.size(); ++i) {
        rho_xc_r[i] = rho_val_r[i] + rho_core_r[i];
    }
    return rho_xc_r;
}

std::vector<double> convert_potential_ha_to_ev(const std::vector<double>& potential_r_ha) {
    std::vector<double> potential_r_ev(potential_r_ha.size(), 0.0);
    for (std::size_t i = 0; i < potential_r_ha.size(); ++i) {
        potential_r_ev[i] = potential_r_ha[i] * HA_TO_EV;
    }
    return potential_r_ev;
}

std::vector<double> convert_potential_ev_to_ha(const std::vector<double>& potential_r_ev) {
    std::vector<double> potential_r_ha(potential_r_ev.size(), 0.0);
    for (std::size_t i = 0; i < potential_r_ev.size(); ++i) {
        potential_r_ha[i] = potential_r_ev[i] / HA_TO_EV;
    }
    return potential_r_ha;
}

// Formula:
//   v_eff(r) = v_ext(r) + v_h(r) + v_xc(r)
//   v_smooth(r) = v_ext(r) + v_h(r)
// Example input: v_ext=1.0 eV, v_h=0.2 eV, v_xc=-2.7211652 eV
// Example output: v_eff=-1.5211652 eV, v_smooth=1.2 eV
UnpolarizedPotentialFields build_unpolarized_potentials(
    const std::vector<double>& v_ext_r_ev,
    const std::vector<double>& v_h_r_ev,
    const std::vector<double>& v_xc_r_ev
) {
    if (v_ext_r_ev.size() != v_h_r_ev.size() || v_ext_r_ev.size() != v_xc_r_ev.size()) {
        throw std::invalid_argument("build_unpolarized_potentials: size mismatch");
    }
    UnpolarizedPotentialFields out;
    out.v_eff_r.resize(v_ext_r_ev.size(), 0.0);
    out.v_smooth_electro_r.resize(v_ext_r_ev.size(), 0.0);
    for (std::size_t i = 0; i < v_ext_r_ev.size(); ++i) {
        out.v_eff_r[i] = sum_three_terms(v_ext_r_ev[i], v_h_r_ev[i], v_xc_r_ev[i]);
        out.v_smooth_electro_r[i] = v_ext_r_ev[i] + v_h_r_ev[i];
    }
    return out;
}

// Formula:
//   v_eff_up(r) = v_ext(r) + v_h(r) + v_xc_up(r)
//   v_eff_dn(r) = v_ext(r) + v_h(r) + v_xc_dn(r)
//   v_eff_avg(r) = 0.5 * (v_eff_up(r) + v_eff_dn(r))
// Example input: v_ext=1.0 eV, v_h=0.2 eV, v_xc_up=-2.7211652 eV, v_xc_dn=-8.1634956 eV
// Example output: v_eff_up=-1.5211652 eV, v_eff_dn=-6.9634956 eV, v_eff_avg=-4.2423304 eV
SpinPotentialFields build_spin_potentials(
    const std::vector<double>& v_ext_r_ev,
    const std::vector<double>& v_h_r_ev,
    const std::vector<double>& v_xc_up_r_ev,
    const std::vector<double>& v_xc_dn_r_ev
) {
    if (v_ext_r_ev.size() != v_h_r_ev.size()
        || v_ext_r_ev.size() != v_xc_up_r_ev.size()
        || v_ext_r_ev.size() != v_xc_dn_r_ev.size()) {
        throw std::invalid_argument("build_spin_potentials: size mismatch");
    }
    SpinPotentialFields out;
    out.v_eff_up_r.resize(v_ext_r_ev.size(), 0.0);
    out.v_eff_dn_r.resize(v_ext_r_ev.size(), 0.0);
    out.v_eff_avg_r.resize(v_ext_r_ev.size(), 0.0);
    out.v_smooth_electro_r.resize(v_ext_r_ev.size(), 0.0);
    for (std::size_t i = 0; i < v_ext_r_ev.size(); ++i) {
        out.v_eff_up_r[i] = sum_three_terms(v_ext_r_ev[i], v_h_r_ev[i], v_xc_up_r_ev[i]);
        out.v_eff_dn_r[i] = sum_three_terms(v_ext_r_ev[i], v_h_r_ev[i], v_xc_dn_r_ev[i]);
        out.v_eff_avg_r[i] = average_pair(out.v_eff_up_r[i], out.v_eff_dn_r[i]);
        out.v_smooth_electro_r[i] = v_ext_r_ev[i] + v_h_r_ev[i];
    }
    return out;
}

// Formula:
//   rho_total(r) = rho_up_tilde(r) + rho_dn_tilde(r) + rho_aug(r)
//   rho_up_eff(r) = rho_up_tilde(r) + 0.5 * rho_aug(r)
//   rho_dn_eff(r) = rho_dn_tilde(r) + 0.5 * rho_aug(r)
// Example input: rho_up_tilde=0.6, rho_dn_tilde=0.2, rho_aug=0.4
// Example output: rho_total=1.2, rho_up_eff=0.8, rho_dn_eff=0.4
SpinEffectiveDensityFields build_spin_effective_densities(
    const std::vector<double>& rho_up_tilde_r,
    const std::vector<double>& rho_dn_tilde_r,
    const std::vector<double>& rho_aug_r
) {
    if (rho_up_tilde_r.size() != rho_dn_tilde_r.size()
        || rho_up_tilde_r.size() != rho_aug_r.size()) {
        throw std::invalid_argument("build_spin_effective_densities: size mismatch");
    }
    SpinEffectiveDensityFields out;
    out.rho_total_r.resize(rho_up_tilde_r.size(), 0.0);
    out.rho_up_effective_r.resize(rho_up_tilde_r.size(), 0.0);
    out.rho_dn_effective_r.resize(rho_up_tilde_r.size(), 0.0);
    for (std::size_t i = 0; i < rho_up_tilde_r.size(); ++i) {
        const double rho_tilde_sum = rho_up_tilde_r[i] + rho_dn_tilde_r[i];
        out.rho_total_r[i] = total_density_from_tilde_and_aug(rho_tilde_sum, rho_aug_r[i]);
        out.rho_up_effective_r[i] = spin_effective_density_with_half_aug(rho_up_tilde_r[i], rho_aug_r[i]);
        out.rho_dn_effective_r[i] = spin_effective_density_with_half_aug(rho_dn_tilde_r[i], rho_aug_r[i]);
    }
    return out;
}

// Formula:
//   residual(r) = [rho_tilde_new(r) + rho_aug_new(r)] - rho_total_old(r)
//   residual_inf = max_r |residual(r)|
// Example input: rho_tilde_new=1.1, rho_aug_new=0.2, rho_total_old=1.0
// Example output: residual=0.3, residual_inf>=0.3
double compute_unpolarized_density_residual(
    const std::vector<double>& rho_tilde_new_r,
    const std::vector<double>& rho_aug_new_r,
    const std::vector<double>& rho_total_old_r,
    std::vector<double>* rho_total_new_r,
    std::vector<double>* residual_total_r
) {
    if (rho_total_new_r == nullptr || residual_total_r == nullptr) {
        throw std::invalid_argument("compute_unpolarized_density_residual: output buffer is null");
    }
    if (rho_tilde_new_r.size() != rho_aug_new_r.size()
        || rho_tilde_new_r.size() != rho_total_old_r.size()) {
        throw std::invalid_argument("compute_unpolarized_density_residual: size mismatch");
    }
    rho_total_new_r->assign(rho_tilde_new_r.size(), 0.0);
    residual_total_r->assign(rho_tilde_new_r.size(), 0.0);
    double residual_inf = 0.0;
    for (std::size_t i = 0; i < rho_tilde_new_r.size(); ++i) {
        (*rho_total_new_r)[i] = total_density_from_tilde_and_aug(rho_tilde_new_r[i], rho_aug_new_r[i]);
        (*residual_total_r)[i] = density_residual((*rho_total_new_r)[i], rho_total_old_r[i]);
        residual_inf = running_max_abs(residual_inf, (*residual_total_r)[i]);
    }
    return residual_inf;
}

// Formula:
//   residual_up(r) = [rho_up_tilde_new(r) + 0.5*rho_aug_new(r)] - [rho_up_tilde_old(r) + 0.5*rho_aug_old(r)]
//   residual_dn(r) = [rho_dn_tilde_new(r) + 0.5*rho_aug_new(r)] - [rho_dn_tilde_old(r) + 0.5*rho_aug_old(r)]
//   residual_total(r) = [rho_up_eff_new(r)+rho_dn_eff_new(r)] - rho_total_old(r)
//   residual_inf = max_r(|residual_up|, |residual_dn|, |residual_total|)
// Example input: rho_up_new=0.8, rho_up_old=0.7, rho_dn_new=0.4, rho_dn_old=0.5
// Example output: residual_inf>=0.1
double compute_spin_density_residual(
    const std::vector<double>& rho_up_tilde_new_r,
    const std::vector<double>& rho_dn_tilde_new_r,
    const std::vector<double>& rho_aug_new_r,
    const std::vector<double>& rho_up_tilde_old_r,
    const std::vector<double>& rho_dn_tilde_old_r,
    const std::vector<double>& rho_aug_old_r,
    const std::vector<double>& rho_total_old_r,
    std::vector<double>* rho_up_effective_new_r,
    std::vector<double>* rho_dn_effective_new_r,
    std::vector<double>* rho_total_new_r,
    std::vector<double>* residual_up_r,
    std::vector<double>* residual_dn_r,
    std::vector<double>* residual_total_r
) {
    if (rho_up_effective_new_r == nullptr
        || rho_dn_effective_new_r == nullptr
        || rho_total_new_r == nullptr
        || residual_up_r == nullptr
        || residual_dn_r == nullptr
        || residual_total_r == nullptr) {
        throw std::invalid_argument("compute_spin_density_residual: output buffer is null");
    }
    const std::size_t n_grid = rho_up_tilde_new_r.size();
    if (rho_dn_tilde_new_r.size() != n_grid
        || rho_aug_new_r.size() != n_grid
        || rho_up_tilde_old_r.size() != n_grid
        || rho_dn_tilde_old_r.size() != n_grid
        || rho_aug_old_r.size() != n_grid
        || rho_total_old_r.size() != n_grid) {
        throw std::invalid_argument("compute_spin_density_residual: size mismatch");
    }
    rho_up_effective_new_r->assign(n_grid, 0.0);
    rho_dn_effective_new_r->assign(n_grid, 0.0);
    rho_total_new_r->assign(n_grid, 0.0);
    residual_up_r->assign(n_grid, 0.0);
    residual_dn_r->assign(n_grid, 0.0);
    residual_total_r->assign(n_grid, 0.0);
    double residual_inf = 0.0;
    for (std::size_t i = 0; i < n_grid; ++i) {
        const double rho_up_new = spin_effective_density_with_half_aug(rho_up_tilde_new_r[i], rho_aug_new_r[i]);
        const double rho_dn_new = spin_effective_density_with_half_aug(rho_dn_tilde_new_r[i], rho_aug_new_r[i]);
        const double rho_up_old = spin_effective_density_with_half_aug(rho_up_tilde_old_r[i], rho_aug_old_r[i]);
        const double rho_dn_old = spin_effective_density_with_half_aug(rho_dn_tilde_old_r[i], rho_aug_old_r[i]);
        (*rho_up_effective_new_r)[i] = rho_up_new;
        (*rho_dn_effective_new_r)[i] = rho_dn_new;
        (*rho_total_new_r)[i] = rho_up_new + rho_dn_new;
        (*residual_up_r)[i] = density_residual(rho_up_new, rho_up_old);
        (*residual_dn_r)[i] = density_residual(rho_dn_new, rho_dn_old);
        (*residual_total_r)[i] = density_residual((*rho_total_new_r)[i], rho_total_old_r[i]);
        residual_inf = running_max_abs(residual_inf, (*residual_up_r)[i]);
        residual_inf = running_max_abs(residual_inf, (*residual_dn_r)[i]);
        residual_inf = running_max_abs(residual_inf, (*residual_total_r)[i]);
    }
    return residual_inf;
}

double spin_magnetization_from_densities(
    const std::vector<double>& rho_up_r,
    const std::vector<double>& rho_dn_r,
    double dv
) {
    if (rho_up_r.size() != rho_dn_r.size()) {
        throw std::invalid_argument("spin_magnetization_from_densities: size mismatch");
    }
    double magnetization = 0.0;
    for (std::size_t i = 0; i < rho_up_r.size(); ++i) {
        magnetization += magnetization_integrand_contribution(rho_up_r[i], rho_dn_r[i], dv);
    }
    return magnetization;
}

struct ElectronicConvergenceState {
    bool converged_now = false;
    bool energy_converged = false;
    bool density_converged = false;
    bool ediff_met = false;
    bool mixing_gate_open = true;
    bool nelmdl_gate_open = true;
    bool nelmin_gate_open = true;
    bool nelm_gate_hit = false;
    bool abort_without_conv = false;
    std::string stop_reason = "other";
};

ElectronicConvergenceState resolve_electronic_convergence(
    double delta_e_ha,
    double eval_change_abs_ha,
    double residual_inf,
    int electronic_step,
    bool density_update_delayed,
    int imix_effective,
    const ScfSettings& settings,
    bool has_nonlocal,
    const EnergyComponents& energy
) {
    ElectronicConvergenceState state;
    const bool use_ediff = settings.ediff_ha > 0.0 && !settings.use_rho_tol_primary;
    // The primary SCF stop metric is exclusive: contract-facing calls use ediff,
    // while explicit rho_tol_inf requests opt into the MaterialDFT density criterion.
    const bool use_rho_tol = settings.rho_tol_inf > 0.0 && !use_ediff;
    state.ediff_met = use_ediff
        && std::isfinite(delta_e_ha)
        && std::isfinite(eval_change_abs_ha)
        && std::max(delta_e_ha, eval_change_abs_ha) < settings.ediff_ha;
    state.energy_converged = state.ediff_met;
    state.density_converged = use_rho_tol && residual_inf < settings.rho_tol_inf;
    bool candidate_converged = state.energy_converged || state.density_converged;
    if (should_reset_convergence_for_nonlocal_mismatch(
            has_nonlocal,
            settings.smearing_sigma_ha,
            candidate_converged,
            energy.e_nl_mismatch_ha)) {
        state = ElectronicConvergenceState{};
        candidate_converged = false;
    }
    if (should_throw_for_nonlocal_mismatch(
            has_nonlocal,
            settings.smearing_sigma_ha,
            settings.rho_tol_inf,
            candidate_converged,
            energy.e_nl_mismatch_ha)) {
        throw std::runtime_error(nonlocal_mismatch_error_message(energy));
    }
    state.mixing_gate_open = !density_update_delayed || imix_effective == 0;
    const int requested_nelmdl_delay_steps = settings.nelmdl == std::numeric_limits<int>::min()
        ? std::numeric_limits<int>::max()
        : std::abs(settings.nelmdl);
    state.nelmdl_gate_open = electronic_step > requested_nelmdl_delay_steps;
    const int effective_nelmin = std::min(std::max(1, settings.nelmin), settings.max_iter);
    state.nelmin_gate_open = electronic_step >= effective_nelmin;
    state.nelm_gate_hit = electronic_step >= settings.max_iter;
    state.converged_now = candidate_converged
        && state.mixing_gate_open
        && state.nelmdl_gate_open
        && state.nelmin_gate_open;
    if (state.nelm_gate_hit && !state.converged_now) {
        state.abort_without_conv = settings.max_iter > 1;
        state.stop_reason = "nelm_reached_unconverged";
        return state;
    }
    if (state.converged_now) {
        state.stop_reason = state.energy_converged
            ? "ediff_reached"
            : "rho_tol_inf_reached";
    }
    return state;
}

int nelmdl_delay_steps_requested(const ScfSettings& settings) {
    if (settings.nelmdl == std::numeric_limits<int>::min()) {
        return std::numeric_limits<int>::max();
    }
    return std::abs(settings.nelmdl);
}

std::vector<double> maybe_kerker_precondition_residual(
    const PlaneWaveBasis& pw,
    FFT3D& fft,
    const std::vector<double>& residual_r,
    const DensityMixingConfig& mixing_cfg
) {
    // Formula:
    //   residual_pre = K(residual), when Kerker is enabled
    //   residual_pre = residual,   when Kerker is disabled
    // where K(q) damps long-wavelength components in reciprocal space.
    // Example input: residual=[0.2,-0.1], kerker_enabled=false
    // Example output: residual_pre=[0.2,-0.1]
    if (!mixing_cfg.kerker_enabled) {
        return residual_r;
    }
    return kerker_precondition_residual_r(
        pw,
        fft,
        residual_r,
        mixing_cfg.kerker_q0_bohr_inv
    );
}

double vasp_like_reciprocal_mixing_alpha(
    double g2_bohr_inv2,
    double amix,
    double bmix_ang_inv,
    double amin
) {
    if (g2_bohr_inv2 <= 1e-14) {
        return 1.0;
    }
    const double bmix_bohr_inv = bmix_ang_inv * BOHR_TO_ANG;
    const double bmix2 = bmix_bohr_inv * bmix_bohr_inv;
    const double raw = (bmix2 > 0.0)
        ? (amix * g2_bohr_inv2 / (g2_bohr_inv2 + bmix2))
        : amix;
    return std::max(raw, amin);
}

std::array<int, 3> vasp_like_broyden_mixing_grid_size(const PlaneWaveBasis& pw) {
    const int nx = pw.fft_size[0];
    const int ny = pw.fft_size[1];
    const int nz = pw.fft_size[2];
    int max_abs_gx = 0;
    int max_abs_gy = 0;
    int max_abs_gz = 0;
    const double g2_cutoff = 2.0 * pw.ecut_ha;
    for (int ix = 0; ix < nx; ++ix) {
        const int gx = signed_miller_from_fft_index(ix, nx);
        for (int iy = 0; iy < ny; ++iy) {
            const int gy = signed_miller_from_fft_index(iy, ny);
            for (int iz = 0; iz < nz; ++iz) {
                const int gz = signed_miller_from_fft_index(iz, nz);
                const Vec3d gcart = matvec(pw.lattice.G, Vec3i{gx, gy, gz});
                if (norm2(gcart) <= g2_cutoff) {
                    max_abs_gx = std::max(max_abs_gx, std::abs(gx));
                    max_abs_gy = std::max(max_abs_gy, std::abs(gy));
                    max_abs_gz = std::max(max_abs_gz, std::abs(gz));
                }
            }
        }
    }
    return {
        std::min(2 * max_abs_gx + 1, nx),
        std::min(2 * max_abs_gy + 1, ny),
        std::min(2 * max_abs_gz + 1, nz),
    };
}

int reciprocal_mixing_point_count(const std::array<int, 3>& grid) {
    return grid[0] * grid[1] * (grid[2] / 2 + 1);
}

double reciprocal_mixing_g2(
    int point,
    const std::array<int, 3>& grid,
    const Lattice& lattice) {
    const int x = point % grid[0];
    const int yz = point / grid[0];
    const int y = yz % grid[1];
    const int z = yz / grid[1];
    const int gx = signed_miller_from_fft_index(x, grid[0]);
    const int gy = signed_miller_from_fft_index(y, grid[1]);
    const Vec3d gcart = matvec(lattice.G, Vec3i{gx, gy, z});
    return norm2(gcart);
}

double kerker_preconditioner_weight(double g2_bohr_inv2, double q0_bohr_inv) {
    if (g2_bohr_inv2 <= 1.0e-14 || q0_bohr_inv <= 0.0) {
        return 1.0;
    }
    const double q02 = q0_bohr_inv * q0_bohr_inv;
    return g2_bohr_inv2 / (g2_bohr_inv2 + q02);
}

double inverse_kerker_metric_weight(
    double g2_bohr_inv2,
    double q0_bohr_inv,
    double positive_g2_floor,
    double metric_cap) {
    if (g2_bohr_inv2 <= 1.0e-14 || q0_bohr_inv <= 0.0) {
        return 1.0;
    }
    const double q02 = q0_bohr_inv * q0_bohr_inv;
    const double g2_eff = std::max(g2_bohr_inv2, positive_g2_floor);
    const double raw = (g2_eff + q02) / g2_eff;
    return metric_cap > 0.0 ? std::min(metric_cap, raw) : raw;
}

std::vector<double> build_reciprocal_charge_paw_metric_surface_values(
    const Lattice& lattice,
    const std::array<int, 3>& mix_grid,
    int n_paw,
    double q0_bohr_inv,
    double metric_cap) {
    if (mix_grid[0] <= 0 || mix_grid[1] <= 0 || mix_grid[2] <= 0) {
        throw std::invalid_argument(
            "build_reciprocal_charge_paw_metric_surface_values: mix grid must be positive");
    }
    if (n_paw < 0) {
        throw std::invalid_argument(
            "build_reciprocal_charge_paw_metric_surface_values: n_paw must be non-negative");
    }
    if (!(q0_bohr_inv >= 0.0) || !(metric_cap >= 0.0)) {
        throw std::invalid_argument(
            "build_reciprocal_charge_paw_metric_surface_values: invalid metric parameters");
    }

    const int ncharge = reciprocal_mixing_point_count(mix_grid);
    double min_positive_g2 = std::numeric_limits<double>::infinity();
    for (int point = 0; point < ncharge; ++point) {
        const double g2 = reciprocal_mixing_g2(point, mix_grid, lattice);
        if (g2 > 1.0e-14) {
            min_positive_g2 = std::min(min_positive_g2, g2);
        }
    }
    if (!std::isfinite(min_positive_g2)) {
        min_positive_g2 = 1.0;
    }

    std::vector<double> values;
    values.reserve(static_cast<std::size_t>(5 + 3 * ncharge + n_paw));
    values.push_back(static_cast<double>(ncharge));
    values.push_back(static_cast<double>(n_paw));
    values.push_back(q0_bohr_inv);
    values.push_back(metric_cap);
    values.push_back(min_positive_g2);
    for (int point = 0; point < ncharge; ++point) {
        const double g2 = reciprocal_mixing_g2(point, mix_grid, lattice);
        values.push_back(g2);
        values.push_back(kerker_preconditioner_weight(g2, q0_bohr_inv));
        values.push_back(inverse_kerker_metric_weight(
            g2, q0_bohr_inv, min_positive_g2, metric_cap));
    }
    for (int i = 0; i < n_paw; ++i) {
        values.push_back(1.0);
    }
    return values;
}

std::string broyden_runtime_update_note() {
    return (
        "A.1 Broyden runtime update is implemented as a clean-room finite-history "
        "modified Broyden/Pulay update.  The SCF residual is rho_out-rho_in; "
        "Kerker preconditioning is applied to reciprocal-space charge residuals, "
        "and available PAW compact one-center variables are appended to the same "
        "linear mixing vector.  Ill-conditioned history solves fall back to a "
        "generic linear step; invalid dimensions or non-finite vectors are rejected."
    );
}

// Formula: rho_next = rho_prev + beta * residual_preconditioned
// Example input: rho_prev=[0.5], beta=0.2, residual=[-0.1]
// Example output: rho_next=[0.48]
void apply_linear_mixing_inplace(
    std::vector<double>* rho_r,
    const std::vector<double>& residual_preconditioned_r,
    double beta_dynamic
) {
    if (rho_r == nullptr) {
        throw std::invalid_argument("apply_linear_mixing_inplace: rho pointer is null");
    }
    if (rho_r->size() != residual_preconditioned_r.size()) {
        throw std::invalid_argument("apply_linear_mixing_inplace: size mismatch");
    }
    for (std::size_t i = 0; i < rho_r->size(); ++i) {
        (*rho_r)[i] = linear_density_mix_update((*rho_r)[i], beta_dynamic, residual_preconditioned_r[i]);
    }
}

int mix_single_density_channel(
    DensityMixingMode mixing_mode,
    PulayMixer* pulay_mixer,
    Broyden2Mixer* broyden2_mixer,
    std::vector<double>* rho_r,
    const std::vector<double>& residual_preconditioned_r,
    const std::vector<double>& metric_weights,
    double* beta_dynamic,
    double residual_inf,
    double prev_residual_inf,
    double beta_max,
    bool adaptive_linear_mixing
) {
    // Formula:
    //   Pulay/Broyden2: rho_next = Mixer(rho_prev, residual_pre)
    //   Linear: rho_next = rho_prev + beta_dynamic * residual_pre
    // Example input (linear): rho_prev=[0.5], beta=0.2, residual_pre=[-0.1]
    // Example output: rho_next=[0.48]
    if (rho_r == nullptr || beta_dynamic == nullptr) {
        throw std::invalid_argument("mix_single_density_channel: output pointer is null");
    }
    if (!metric_weights.empty() && metric_weights.size() != rho_r->size()) {
        throw std::invalid_argument("mix_single_density_channel: metric size mismatch");
    }
    if (mixing_mode == DensityMixingMode::Pulay) {
        if (pulay_mixer == nullptr) {
            throw std::invalid_argument("mix_single_density_channel: Pulay mixer is null");
        }
        *rho_r = pulay_mixer->mix(*rho_r, residual_preconditioned_r, metric_weights);
        return pulay_mixer->last_step_used_pulay() ? 1 : 0;
    }
    if (mixing_mode == DensityMixingMode::Broyden2) {
        if (broyden2_mixer == nullptr) {
            throw std::invalid_argument("mix_single_density_channel: Broyden2 mixer is null");
        }
        *rho_r = broyden2_mixer->mix(*rho_r, residual_preconditioned_r, metric_weights);
        return broyden2_mixer->last_step_used_broyden2() ? 1 : 0;
    }
    if (adaptive_linear_mixing) {
        *beta_dynamic = adaptive_linear_mixing_beta(
            *beta_dynamic, residual_inf, prev_residual_inf, beta_max);
    }
    apply_linear_mixing_inplace(rho_r, residual_preconditioned_r, *beta_dynamic);
    return 0;
}

int mix_density_with_optional_paw_side_channel(
    DensityMixingMode mixing_mode,
    PulayMixer* pulay_mixer,
    Broyden2Mixer* broyden2_mixer,
    const PawOneCenterMixPackCallback& paw_pack_callback,
    const PawOneCenterMixApplyCallback& paw_apply_callback,
    bool paw_pair_mixing_enabled,
    const std::vector<double>& paw_mix_metric,
    std::vector<double>* rho_total_mixed_r,
    std::vector<double>* rho_aug_r,
    const std::vector<double>& residual_preconditioned_r,
    double paw_apply_alpha,
    double* beta_dynamic,
    double residual_inf,
    double prev_residual_inf,
    double beta_max,
    bool adaptive_linear_mixing,
    bool* used_paw_side_channel
) {
    if (rho_total_mixed_r == nullptr || rho_aug_r == nullptr
        || beta_dynamic == nullptr || used_paw_side_channel == nullptr) {
        throw std::invalid_argument(
            "mix_density_with_optional_paw_side_channel: output pointer is null");
    }
    *used_paw_side_channel = false;

    const bool can_try_paw_side_channel =
        paw_pair_mixing_enabled
        && static_cast<bool>(paw_pack_callback)
        && static_cast<bool>(paw_apply_callback)
        && mixing_mode != DensityMixingMode::Linear;
    if (!can_try_paw_side_channel) {
        return mix_single_density_channel(
            mixing_mode,
            pulay_mixer,
            broyden2_mixer,
            rho_total_mixed_r,
            residual_preconditioned_r,
            {},
            beta_dynamic,
            residual_inf,
            prev_residual_inf,
            beta_max,
            adaptive_linear_mixing);
    }

    std::vector<double> paw_previous_mixed;
    std::vector<double> paw_current_out;
    const bool paw_available =
        paw_pack_callback(&paw_previous_mixed, &paw_current_out);
    if (!paw_available || paw_previous_mixed.empty()) {
        return mix_single_density_channel(
            mixing_mode,
            pulay_mixer,
            broyden2_mixer,
            rho_total_mixed_r,
            residual_preconditioned_r,
            {},
            beta_dynamic,
            residual_inf,
            prev_residual_inf,
            beta_max,
            adaptive_linear_mixing);
    }
    if (paw_previous_mixed.size() != paw_current_out.size()) {
        throw std::runtime_error(
            "mix_density_with_optional_paw_side_channel: PAW side-channel dimension mismatch");
    }
    if (rho_total_mixed_r->size() != residual_preconditioned_r.size()) {
        throw std::invalid_argument(
            "mix_density_with_optional_paw_side_channel: density/residual size mismatch");
    }

    const std::size_t n_grid = rho_total_mixed_r->size();
    std::vector<double> combined_state;
    std::vector<double> combined_residual;
    std::vector<double> combined_metric;
    combined_state.reserve(n_grid + paw_previous_mixed.size());
    combined_residual.reserve(n_grid + paw_previous_mixed.size());
    combined_metric.reserve(n_grid + paw_previous_mixed.size());
    combined_state.insert(
        combined_state.end(),
        rho_total_mixed_r->begin(),
        rho_total_mixed_r->end());
    combined_residual.insert(
        combined_residual.end(),
        residual_preconditioned_r.begin(),
        residual_preconditioned_r.end());
    combined_metric.insert(combined_metric.end(), n_grid, 1.0);
    for (std::size_t i = 0; i < paw_previous_mixed.size(); ++i) {
        combined_state.push_back(paw_previous_mixed[i]);
        combined_residual.push_back(paw_current_out[i] - paw_previous_mixed[i]);
        const double weight =
            (paw_mix_metric.size() == paw_previous_mixed.size())
                ? paw_mix_metric[i]
                : 1.0;
        combined_metric.push_back(weight);
    }

    const int used_history = mix_single_density_channel(
        mixing_mode,
        pulay_mixer,
        broyden2_mixer,
        &combined_state,
        combined_residual,
        combined_metric,
        beta_dynamic,
        residual_inf,
        prev_residual_inf,
        beta_max,
        adaptive_linear_mixing);
    if (combined_state.size() != n_grid + paw_previous_mixed.size()) {
        throw std::runtime_error(
            "mix_density_with_optional_paw_side_channel: combined mixer changed vector size");
    }

    std::copy(
        combined_state.begin(),
        combined_state.begin() + static_cast<std::ptrdiff_t>(n_grid),
        rho_total_mixed_r->begin());
    std::vector<double> paw_mixed(
        combined_state.begin() + static_cast<std::ptrdiff_t>(n_grid),
        combined_state.end());
    paw_apply_callback(paw_apply_alpha, paw_mixed, rho_aug_r);
    *used_paw_side_channel = true;
    return used_history;
}

int mix_spin_density_channels(
    DensityMixingMode mixing_mode,
    PulayMixer* pulay_up_mixer,
    PulayMixer* pulay_dn_mixer,
    Broyden2Mixer* broyden2_up_mixer,
    Broyden2Mixer* broyden2_dn_mixer,
    std::vector<double>* rho_up_r,
    std::vector<double>* rho_dn_r,
    const std::vector<double>& residual_up_pre_r,
    const std::vector<double>& residual_dn_pre_r,
    double* beta_dynamic,
    double residual_inf,
    double prev_residual_inf,
    double beta_max,
    bool adaptive_linear_mixing
) {
    // Formula:
    //   Apply the same mixing operator independently on up/down channels:
    //   rho_up_next = Mix(rho_up_prev, residual_up_pre)
    //   rho_dn_next = Mix(rho_dn_prev, residual_dn_pre)
    // Example input (linear): rho_up=[0.6], rho_dn=[0.4], beta=0.25, residuals=[-0.08],[+0.04]
    // Example output: rho_up=[0.58], rho_dn=[0.41]
    if (rho_up_r == nullptr || rho_dn_r == nullptr || beta_dynamic == nullptr) {
        throw std::invalid_argument("mix_spin_density_channels: output pointer is null");
    }
    if (mixing_mode == DensityMixingMode::Pulay) {
        if (pulay_up_mixer == nullptr || pulay_dn_mixer == nullptr) {
            throw std::invalid_argument("mix_spin_density_channels: Pulay mixer is null");
        }
        *rho_up_r = pulay_up_mixer->mix(*rho_up_r, residual_up_pre_r);
        *rho_dn_r = pulay_dn_mixer->mix(*rho_dn_r, residual_dn_pre_r);
        return (pulay_up_mixer->last_step_used_pulay() || pulay_dn_mixer->last_step_used_pulay()) ? 1 : 0;
    }
    if (mixing_mode == DensityMixingMode::Broyden2) {
        if (broyden2_up_mixer == nullptr || broyden2_dn_mixer == nullptr) {
            throw std::invalid_argument("mix_spin_density_channels: Broyden2 mixer is null");
        }
        *rho_up_r = broyden2_up_mixer->mix(*rho_up_r, residual_up_pre_r);
        *rho_dn_r = broyden2_dn_mixer->mix(*rho_dn_r, residual_dn_pre_r);
        return (broyden2_up_mixer->last_step_used_broyden2()
                || broyden2_dn_mixer->last_step_used_broyden2()) ? 1 : 0;
    }
    if (adaptive_linear_mixing) {
        *beta_dynamic = adaptive_linear_mixing_beta(
            *beta_dynamic, residual_inf, prev_residual_inf, beta_max);
    }
    apply_linear_mixing_inplace(rho_up_r, residual_up_pre_r, *beta_dynamic);
    apply_linear_mixing_inplace(rho_dn_r, residual_dn_pre_r, *beta_dynamic);
    return 0;
}

void write_energy_components_to_result(
    const EnergyComponents& energy,
    double entropy_ha,
    ScfResult* result
) {
    if (result == nullptr) {
        throw std::invalid_argument("write_energy_components_to_result: result is null");
    }
    result->e_kin_ha = energy.e_kin_ha;
    result->e_ext_ha = energy.e_ext_ha;
    result->e_hartree_ha = energy.e_hartree_ha;
    result->e_xc_ha = energy.e_xc_ha;
    result->e_nl_ha = energy.e_nl_ha;
    result->e_vh_rho_ha = energy.e_vh_rho_ha;
    result->e_vxc_rho_ha = energy.e_vxc_rho_ha;
    result->e_band_ha = energy.e_band_ha;
    result->e_band_raw_ha = energy.e_band_raw_ha;
    result->e_band_xc_shift_ha = energy.e_band_xc_shift_ha;
    result->e_band_xc_shift_correction_ha = energy.e_band_xc_shift_correction_ha;
    result->e_band_occupied_electron_sum = energy.e_band_occupied_electron_sum;
    result->e_double_count_ha = energy.e_double_count_ha;
    result->e_total_band_dc_ha = energy.e_total_band_dc_ha;
    result->e_total_ha =
        result->e_kin_ha + result->e_ext_ha + result->e_hartree_ha + result->e_xc_ha + result->e_nl_ha;
    result->e_entropy_ha = entropy_ha;
    result->e_free_ha = result->e_total_ha - result->e_entropy_ha;
    result->e_energy_closure_diff_ha = result->e_total_ha - result->e_total_band_dc_ha;
}

OverlapNormMetrics combine_overlap_metrics(
    const OverlapNormMetrics& lhs,
    const OverlapNormMetrics& rhs
) {
    OverlapNormMetrics out;
    out.weighted_euclid_norm_sum = lhs.weighted_euclid_norm_sum + rhs.weighted_euclid_norm_sum;
    out.weighted_s_norm_sum = lhs.weighted_s_norm_sum + rhs.weighted_s_norm_sum;
    out.weighted_s_minus_euclid_sum = lhs.weighted_s_minus_euclid_sum + rhs.weighted_s_minus_euclid_sum;
    out.max_abs_s_minus_one = std::max(lhs.max_abs_s_minus_one, rhs.max_abs_s_minus_one);
    out.max_abs_euclid_minus_one = std::max(lhs.max_abs_euclid_minus_one, rhs.max_abs_euclid_minus_one);
    out.max_abs_s_minus_euclid = std::max(lhs.max_abs_s_minus_euclid, rhs.max_abs_s_minus_euclid);
    return out;
}

void write_overlap_metrics_to_result(
    const OverlapNormMetrics& metrics,
    ScfResult* result
) {
    if (result == nullptr) {
        throw std::invalid_argument("write_overlap_metrics_to_result: result is null");
    }
    result->paw_overlap_snorm_weighted_sum = metrics.weighted_s_norm_sum;
    result->paw_overlap_euclid_norm_weighted_sum = metrics.weighted_euclid_norm_sum;
    result->paw_overlap_snorm_weighted_delta = metrics.weighted_s_minus_euclid_sum;
    result->paw_overlap_snorm_max_abs_minus_one = metrics.max_abs_s_minus_one;
    result->paw_overlap_euclid_norm_max_abs_minus_one = metrics.max_abs_euclid_minus_one;
    result->paw_overlap_snorm_minus_euclid_max_abs = metrics.max_abs_s_minus_euclid;
    result->paw_overlap_snorm_weighted_delta_history.push_back(metrics.weighted_s_minus_euclid_sum);
    result->paw_overlap_snorm_max_abs_minus_one_history.push_back(metrics.max_abs_s_minus_one);
    result->paw_overlap_snorm_minus_euclid_max_abs_history.push_back(metrics.max_abs_s_minus_euclid);
}

// Formula:
//   rho_aug(r) = sum_{k,b} f_{k,b} * rho_aug_{k,b}(r)
//   E_onsite = E_kin + E_hartree + E_xc   (callback decomposes and returns each term)
// Example input: callback returns rho_aug=[0.1,0.2], E_onsite=1.5
// Example output: rho_aug=[0.1,0.2], onsite_total_ha=1.5
SingleChannelPawAugmentationSummary compute_single_channel_paw_augmentation(
    const PlaneWaveBasis& pw,
    const PawAugmentationCallback& paw_augmentation_callback,
    const std::vector<std::vector<Complex>>& eigenvectors_by_k,
    const std::vector<std::vector<double>>& occupations_by_k,
    const std::vector<double>& v_smooth_electro_r_ev
) {
    const int n_grid = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
    SingleChannelPawAugmentationSummary out;
    out.rho_aug_r.assign(static_cast<std::size_t>(n_grid), 0.0);
    if (!paw_augmentation_callback) {
        return out;
    }
    paw_augmentation_callback(
        eigenvectors_by_k,
        occupations_by_k,
        v_smooth_electro_r_ev,
        &out.rho_aug_r,
        &out.rho_aug_integral,
        &out.rho_aug_abs_max,
        &out.projector_overlap_abs_max,
        &out.rho_matrix_abs_max,
        &out.onsite_total_ha,
        &out.onsite_kin_ha,
        &out.onsite_hartree_ha,
        &out.onsite_xc_ha,
        &out.onsite_rho_matrix_delta_norm
    );
    const double dv = pw.lattice.volume / static_cast<double>(n_grid);
    out.rho_aug_integral = integrate_real_space_density(out.rho_aug_r, dv);
    out.rho_aug_abs_max = 0.0;
    for (double value : out.rho_aug_r) {
        out.rho_aug_abs_max = std::max(out.rho_aug_abs_max, std::abs(value));
    }
    return out;
}

SpinPawAugmentationSummary compute_spin_paw_augmentation(
    const PlaneWaveBasis& pw,
    const PawAugmentationCallback& paw_augmentation_callback,
    const std::vector<std::vector<Complex>>& eigenvectors_up_by_k,
    const std::vector<std::vector<double>>& occupations_up_by_k,
    const std::vector<std::vector<Complex>>& eigenvectors_dn_by_k,
    const std::vector<std::vector<double>>& occupations_dn_by_k,
    const std::vector<double>& v_smooth_electro_r_ev
) {
    const int n_grid = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
    // Formula:
    //   rho_aug = rho_aug_up + rho_aug_dn
    //   E_onsite = E_up + E_dn   (and the same additive rule for each onsite component)
    // Example input: rho_aug_up=[0.1,0.2], rho_aug_dn=[0.3,0.4], E_up=1.2, E_dn=0.8
    // Example output: rho_aug=[0.4,0.6], E_onsite=2.0
    SpinPawAugmentationSummary out;
    out.rho_aug_r.assign(static_cast<std::size_t>(n_grid), 0.0);
    const auto up = compute_single_channel_paw_augmentation(
        pw,
        paw_augmentation_callback,
        eigenvectors_up_by_k,
        occupations_up_by_k,
        v_smooth_electro_r_ev
    );
    const auto dn = compute_single_channel_paw_augmentation(
        pw,
        paw_augmentation_callback,
        eigenvectors_dn_by_k,
        occupations_dn_by_k,
        v_smooth_electro_r_ev
    );
    for (int i = 0; i < n_grid; ++i) {
        out.rho_aug_r[static_cast<std::size_t>(i)] =
            up.rho_aug_r[static_cast<std::size_t>(i)] + dn.rho_aug_r[static_cast<std::size_t>(i)];
    }
    out.rho_aug_integral = up.rho_aug_integral + dn.rho_aug_integral;
    out.rho_aug_abs_max = std::max(up.rho_aug_abs_max, dn.rho_aug_abs_max);
    out.projector_overlap_abs_max = std::max(up.projector_overlap_abs_max, dn.projector_overlap_abs_max);
    out.rho_matrix_abs_max = std::max(up.rho_matrix_abs_max, dn.rho_matrix_abs_max);
    out.onsite_total_ha = up.onsite_total_ha + dn.onsite_total_ha;
    out.onsite_kin_ha = up.onsite_kin_ha + dn.onsite_kin_ha;
    out.onsite_hartree_ha = up.onsite_hartree_ha + dn.onsite_hartree_ha;
    out.onsite_xc_ha = up.onsite_xc_ha + dn.onsite_xc_ha;
    out.onsite_rho_matrix_delta_norm = std::sqrt(
        up.onsite_rho_matrix_delta_norm * up.onsite_rho_matrix_delta_norm
        + dn.onsite_rho_matrix_delta_norm * dn.onsite_rho_matrix_delta_norm);
    return out;
}

void apply_channel_solve_metrics_to_result(
    int scf_iter,
    const ChannelSolveWithOverlapFallbackResult& primary_channel,
    const ChannelSolveWithOverlapFallbackResult* secondary_channel,
    ScfResult* result,
    bool* davidson_nonconverged_last_iter,
    bool* rmm_nonconverged_last_iter
) {
    // Formula:
    //   residual_raw_max = max(residual_raw_primary, residual_raw_secondary?)
    //   davidson_nonconverged = OR(channel flags)
    //   rmm_nonconverged = OR(channel flags)
    //   fallback_count += number of channels with overlap_fallback_triggered=true
    // Example input: residual_raw=[2e-3,1e-3], fallback=[true,false]
    // Example output: residual_history append 2e-3, fallback_count += 1
    if (result == nullptr
        || davidson_nonconverged_last_iter == nullptr
        || rmm_nonconverged_last_iter == nullptr) {
        throw std::invalid_argument("apply_channel_solve_metrics_to_result: output pointer is null");
    }
    const bool secondary_present = (secondary_channel != nullptr);
    const bool dav_any = primary_channel.davidson_nonconverged
        || (secondary_present && secondary_channel->davidson_nonconverged);
    const bool rmm_any = primary_channel.rmm_nonconverged
        || (secondary_present && secondary_channel->rmm_nonconverged);
    const double residual_raw_max = secondary_present
        ? std::max(primary_channel.generalized_residual_raw, secondary_channel->generalized_residual_raw)
        : primary_channel.generalized_residual_raw;
    *davidson_nonconverged_last_iter = dav_any;
    *rmm_nonconverged_last_iter = rmm_any;
    result->paw_overlap_residual_max = std::max(result->paw_overlap_residual_max, residual_raw_max);
    result->paw_overlap_residual_history.push_back(residual_raw_max);

    if (primary_channel.overlap_fallback_triggered) {
        ++result->paw_overlap_fallback_count;
        result->paw_overlap_fallback_event_iterations.push_back(scf_iter);
    }
    if (secondary_present && secondary_channel->overlap_fallback_triggered) {
        ++result->paw_overlap_fallback_count;
        result->paw_overlap_fallback_event_iterations.push_back(scf_iter);
    }
}

struct XcEvaluation {
    std::vector<double> eps_xc_ha;
    std::vector<double> v_xc_ha;
    std::string functional_name;
};

struct XcEvaluationSpin {
    std::vector<double> eps_xc_ha;
    std::vector<double> v_xc_up_ha;
    std::vector<double> v_xc_dn_ha;
    std::string functional_name;
};

struct DensityGradient {
    std::vector<Vec3d> grad;
    std::vector<Vec3d> gcart_by_idx;
};

DensityGradient compute_density_gradient(
    const PlaneWaveBasis& pw,
    const std::vector<double>& rho_r
) {
    const int nx = pw.fft_size[0];
    const int ny = pw.fft_size[1];
    const int nz = pw.fft_size[2];
    const int n_grid = nx * ny * nz;
    if (static_cast<int>(rho_r.size()) != n_grid) {
        throw std::invalid_argument("compute_density_gradient: rho_r size mismatch with FFT grid");
    }

    FFT3D fft(nx, ny, nz);
    std::vector<Vec3d> gcart_by_idx(static_cast<std::size_t>(n_grid), Vec3d{0.0, 0.0, 0.0});
    for (int ix = 0; ix < nx; ++ix) {
        const int gx = signed_miller_from_fft_index(ix, nx);
        for (int iy = 0; iy < ny; ++iy) {
            const int gy = signed_miller_from_fft_index(iy, ny);
            for (int iz = 0; iz < nz; ++iz) {
                const int gz = signed_miller_from_fft_index(iz, nz);
                const int idx = flat_index_3d(ix, iy, iz, ny, nz);
                gcart_by_idx[static_cast<std::size_t>(idx)] = matvec(pw.lattice.G, Vec3i{gx, gy, gz});
            }
        }
    }

    std::vector<Complex> rho_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> rho_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    for (int i = 0; i < n_grid; ++i) {
        rho_c[static_cast<std::size_t>(i)] = Complex{rho_r[static_cast<std::size_t>(i)], 0.0};
    }
    fft.forward(rho_c.data(), rho_g.data());

    const Complex imag_unit{0.0, 1.0};
    std::vector<Complex> grad_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> grad_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Vec3d> grad(static_cast<std::size_t>(n_grid), Vec3d{0.0, 0.0, 0.0});
    for (int comp = 0; comp < 3; ++comp) {
        for (int idx = 0; idx < n_grid; ++idx) {
            const double g_comp = gcart_by_idx[static_cast<std::size_t>(idx)][comp];
            grad_g[static_cast<std::size_t>(idx)] = imag_unit * g_comp * rho_g[static_cast<std::size_t>(idx)];
        }
        fft.backward(grad_g.data(), grad_r_c.data());
        for (int idx = 0; idx < n_grid; ++idx) {
            grad[static_cast<std::size_t>(idx)][comp] = std::real(grad_r_c[static_cast<std::size_t>(idx)]);
        }
    }

    DensityGradient out;
    out.grad = std::move(grad);
    out.gcart_by_idx = std::move(gcart_by_idx);
    return out;
}

XcEvaluation evaluate_gga_xc_unpolarized(
    const PlaneWaveBasis& pw,
    const std::vector<double>& rho_r,
    const std::string& xc_kind
) {
#ifndef MaterialDFT_HAS_LIBXC
    (void)pw;
    (void)rho_r;
    (void)xc_kind;
    throw std::runtime_error("evaluate_gga_xc_unpolarized: Libxc support is disabled (MaterialDFT_USE_LIBXC=OFF)");
#else
    const int n_grid = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
    if (static_cast<int>(rho_r.size()) != n_grid) {
        throw std::invalid_argument("evaluate_gga_xc_unpolarized: rho_r size mismatch with FFT grid");
    }

    int x_id = -1;
    int c_id = -1;
    std::string functional_name;
    if (xc_kind == "PBE" || xc_kind == "LIBXC") {
        x_id = XC_GGA_X_PBE;
        c_id = XC_GGA_C_PBE;
        functional_name = "GGA_X_PBE+GGA_C_PBE";
    } else if (xc_kind == "PBESOL") {
#ifdef XC_GGA_X_PBE_SOL
#ifdef XC_GGA_C_PBE_SOL
        x_id = XC_GGA_X_PBE_SOL;
        c_id = XC_GGA_C_PBE_SOL;
        functional_name = "GGA_X_PBE_SOL+GGA_C_PBE_SOL";
#else
        throw std::runtime_error("evaluate_gga_xc_unpolarized: XC_GGA_C_PBE_SOL is unavailable in Libxc headers");
#endif
#else
        throw std::runtime_error("evaluate_gga_xc_unpolarized: XC_GGA_X_PBE_SOL is unavailable in Libxc headers");
#endif
    } else {
        throw std::invalid_argument("evaluate_gga_xc_unpolarized: unsupported GGA functional");
    }

    std::vector<double> rho_clamped(static_cast<std::size_t>(n_grid), 0.0);
    for (int i = 0; i < n_grid; ++i) {
        rho_clamped[static_cast<std::size_t>(i)] = std::max(0.0, rho_r[static_cast<std::size_t>(i)]);
    }

    const int nx = pw.fft_size[0];
    const int ny = pw.fft_size[1];
    const int nz = pw.fft_size[2];
    FFT3D fft(nx, ny, nz);
    std::vector<Vec3d> gcart_by_idx(static_cast<std::size_t>(n_grid), Vec3d{0.0, 0.0, 0.0});
    for (int ix = 0; ix < nx; ++ix) {
        const int gx = signed_miller_from_fft_index(ix, nx);
        for (int iy = 0; iy < ny; ++iy) {
            const int gy = signed_miller_from_fft_index(iy, ny);
            for (int iz = 0; iz < nz; ++iz) {
                const int gz = signed_miller_from_fft_index(iz, nz);
                const int idx = flat_index_3d(ix, iy, iz, ny, nz);
                gcart_by_idx[static_cast<std::size_t>(idx)] = matvec(pw.lattice.G, Vec3i{gx, gy, gz});
            }
        }
    }

    std::vector<Complex> rho_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> rho_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    for (int i = 0; i < n_grid; ++i) {
        rho_c[static_cast<std::size_t>(i)] = Complex{rho_clamped[static_cast<std::size_t>(i)], 0.0};
    }
    fft.forward(rho_c.data(), rho_g.data());

    const Complex imag_unit{0.0, 1.0};
    std::vector<Complex> grad_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> grad_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<double> grad_x(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> grad_y(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> grad_z(static_cast<std::size_t>(n_grid), 0.0);
    for (int comp = 0; comp < 3; ++comp) {
        for (int idx = 0; idx < n_grid; ++idx) {
            const double g_comp = gcart_by_idx[static_cast<std::size_t>(idx)][comp];
            grad_g[static_cast<std::size_t>(idx)] = imag_unit * g_comp * rho_g[static_cast<std::size_t>(idx)];
        }
        fft.backward(grad_g.data(), grad_r_c.data());
        for (int idx = 0; idx < n_grid; ++idx) {
            const double value = std::real(grad_r_c[static_cast<std::size_t>(idx)]);
            if (comp == 0) {
                grad_x[static_cast<std::size_t>(idx)] = value;
            } else if (comp == 1) {
                grad_y[static_cast<std::size_t>(idx)] = value;
            } else {
                grad_z[static_cast<std::size_t>(idx)] = value;
            }
        }
    }

    std::vector<double> sigma(static_cast<std::size_t>(n_grid), 0.0);
    for (int i = 0; i < n_grid; ++i) {
        const double gx = grad_x[static_cast<std::size_t>(i)];
        const double gy = grad_y[static_cast<std::size_t>(i)];
        const double gz = grad_z[static_cast<std::size_t>(i)];
        sigma[static_cast<std::size_t>(i)] = gx * gx + gy * gy + gz * gz;
    }

    xc_func_type gga_x;
    xc_func_type gga_c;
    if (xc_func_init(&gga_x, x_id, XC_UNPOLARIZED) != 0) {
        throw std::runtime_error("evaluate_gga_xc_unpolarized: failed to initialize exchange functional");
    }
    if (xc_func_init(&gga_c, c_id, XC_UNPOLARIZED) != 0) {
        xc_func_end(&gga_x);
        throw std::runtime_error("evaluate_gga_xc_unpolarized: failed to initialize correlation functional");
    }

    std::vector<double> exc_x(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> vrho_x(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> vsigma_x(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> exc_c(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> vrho_c(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> vsigma_c(static_cast<std::size_t>(n_grid), 0.0);
    xc_gga_exc_vxc(&gga_x, n_grid, rho_clamped.data(), sigma.data(), exc_x.data(), vrho_x.data(), vsigma_x.data());
    xc_gga_exc_vxc(&gga_c, n_grid, rho_clamped.data(), sigma.data(), exc_c.data(), vrho_c.data(), vsigma_c.data());
    xc_func_end(&gga_x);
    xc_func_end(&gga_c);

    std::vector<double> exc(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> vrho(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> vsigma(static_cast<std::size_t>(n_grid), 0.0);
    for (int i = 0; i < n_grid; ++i) {
        exc[static_cast<std::size_t>(i)] = exc_x[static_cast<std::size_t>(i)] + exc_c[static_cast<std::size_t>(i)];
        vrho[static_cast<std::size_t>(i)] = vrho_x[static_cast<std::size_t>(i)] + vrho_c[static_cast<std::size_t>(i)];
        vsigma[static_cast<std::size_t>(i)] =
            vsigma_x[static_cast<std::size_t>(i)] + vsigma_c[static_cast<std::size_t>(i)];
    }

    std::vector<Complex> fgx_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> fgy_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> fgz_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> fgx_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> fgy_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> fgz_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    for (int i = 0; i < n_grid; ++i) {
        const double factor = vsigma[static_cast<std::size_t>(i)];
        fgx_r_c[static_cast<std::size_t>(i)] = Complex{factor * grad_x[static_cast<std::size_t>(i)], 0.0};
        fgy_r_c[static_cast<std::size_t>(i)] = Complex{factor * grad_y[static_cast<std::size_t>(i)], 0.0};
        fgz_r_c[static_cast<std::size_t>(i)] = Complex{factor * grad_z[static_cast<std::size_t>(i)], 0.0};
    }
    fft.forward(fgx_r_c.data(), fgx_g.data());
    fft.forward(fgy_r_c.data(), fgy_g.data());
    fft.forward(fgz_r_c.data(), fgz_g.data());

    std::vector<Complex> div_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> div_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    for (int idx = 0; idx < n_grid; ++idx) {
        const auto& g = gcart_by_idx[static_cast<std::size_t>(idx)];
        const Complex sum =
            g[0] * fgx_g[static_cast<std::size_t>(idx)]
            + g[1] * fgy_g[static_cast<std::size_t>(idx)]
            + g[2] * fgz_g[static_cast<std::size_t>(idx)];
        div_g[static_cast<std::size_t>(idx)] = imag_unit * sum;
    }
    fft.backward(div_g.data(), div_r_c.data());

    XcEvaluation out;
    out.eps_xc_ha = std::move(exc);
    out.v_xc_ha.resize(static_cast<std::size_t>(n_grid), 0.0);
    for (int i = 0; i < n_grid; ++i) {
        out.v_xc_ha[static_cast<std::size_t>(i)] =
            vrho[static_cast<std::size_t>(i)] - 2.0 * std::real(div_r_c[static_cast<std::size_t>(i)]);
    }
    maybe_dump_libxc_gga_unpolarized_csv(
        xc_kind,
        rho_clamped,
        sigma,
        exc_x,
        exc_c,
        out.eps_xc_ha,
        vrho_x,
        vrho_c,
        vrho,
        out.v_xc_ha,
        vsigma_x,
        vsigma_c,
        vsigma
    );
    out.functional_name = std::move(functional_name);
    return out;
#endif
}

XcEvaluation evaluate_xc_unpolarized(
    const PlaneWaveBasis& pw,
    const std::vector<double>& rho_r,
    const std::string& xc_label
) {
    const std::string xc_kind = normalize_xc_label(xc_label);
    if (xc_kind.empty() || xc_kind == "NONE" || xc_kind == "NOXC" || xc_kind == "NOX" || xc_kind == "HARTREE") {
        XcEvaluation out;
        out.eps_xc_ha.assign(rho_r.size(), 0.0);
        out.v_xc_ha.assign(rho_r.size(), 0.0);
        out.functional_name = "none";
        return out;
    }

    std::vector<double> rho_clamped(rho_r.size(), 0.0);
    for (std::size_t i = 0; i < rho_r.size(); ++i) {
        rho_clamped[i] = std::max(0.0, rho_r[i]);
    }

    if (xc_kind.rfind("LDA", 0) == 0) {
        const auto lda = evaluate_lda_xc_unpolarized(rho_clamped);
        XcEvaluation out;
        out.eps_xc_ha = lda.eps_xc_ha;
        out.v_xc_ha = lda.v_xc_ha;
        out.functional_name = lda.functional_name;
        return out;
    }
    if (xc_kind == "PBE" || xc_kind == "PBESOL" || xc_kind == "LIBXC") {
        return evaluate_gga_xc_unpolarized(pw, rho_clamped, xc_kind);
    }

    throw std::invalid_argument("evaluate_xc_unpolarized: unsupported XC functional label");
}

XcEvaluationSpin evaluate_xc_spin_polarized(
    const PlaneWaveBasis& pw,
    const std::vector<double>& rho_up_r,
    const std::vector<double>& rho_dn_r,
    const std::string& xc_label
) {
    const int n_grid = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
    if (static_cast<int>(rho_up_r.size()) != n_grid || static_cast<int>(rho_dn_r.size()) != n_grid) {
        throw std::invalid_argument("evaluate_xc_spin_polarized: rho size mismatch with FFT grid");
    }

    const std::string xc_kind = normalize_xc_label(xc_label);
    XcEvaluationSpin out;
    out.eps_xc_ha.assign(static_cast<std::size_t>(n_grid), 0.0);
    out.v_xc_up_ha.assign(static_cast<std::size_t>(n_grid), 0.0);
    out.v_xc_dn_ha.assign(static_cast<std::size_t>(n_grid), 0.0);

    if (xc_kind.empty() || xc_kind == "NONE" || xc_kind == "NOXC" || xc_kind == "NOX" || xc_kind == "HARTREE") {
        out.functional_name = "none";
        return out;
    }

#ifndef MaterialDFT_HAS_LIBXC
    (void)pw;
    (void)rho_up_r;
    (void)rho_dn_r;
    (void)xc_label;
    throw std::runtime_error("evaluate_xc_spin_polarized: Libxc support is disabled (MaterialDFT_USE_LIBXC=OFF)");
#else
    std::vector<double> rho_up_clamped(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> rho_dn_clamped(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> rho_pair(static_cast<std::size_t>(2 * n_grid), 0.0);
    for (int i = 0; i < n_grid; ++i) {
        const double up = std::max(0.0, rho_up_r[static_cast<std::size_t>(i)]);
        const double dn = std::max(0.0, rho_dn_r[static_cast<std::size_t>(i)]);
        rho_up_clamped[static_cast<std::size_t>(i)] = up;
        rho_dn_clamped[static_cast<std::size_t>(i)] = dn;
        rho_pair[static_cast<std::size_t>(2 * i)] = up;
        rho_pair[static_cast<std::size_t>(2 * i + 1)] = dn;
    }

    if (xc_kind.rfind("LDA", 0) == 0) {
        xc_func_type lda_x;
        if (xc_func_init(&lda_x, XC_LDA_X, XC_POLARIZED) != 0) {
            throw std::runtime_error("evaluate_xc_spin_polarized: failed to initialize LDA exchange");
        }
        xc_func_type lda_c;
#ifdef XC_LDA_C_PW
        const int corr_id = XC_LDA_C_PW;
        const char* corr_name = "LDA_C_PW";
#elif defined(XC_LDA_C_PZ)
        const int corr_id = XC_LDA_C_PZ;
        const char* corr_name = "LDA_C_PZ";
#else
        xc_func_end(&lda_x);
        throw std::runtime_error("evaluate_xc_spin_polarized: no supported LDA correlation functional");
#endif
        if (xc_func_init(&lda_c, corr_id, XC_POLARIZED) != 0) {
            xc_func_end(&lda_x);
            throw std::runtime_error("evaluate_xc_spin_polarized: failed to initialize LDA correlation");
        }

        std::vector<double> exc_x(static_cast<std::size_t>(n_grid), 0.0);
        std::vector<double> vrho_x(static_cast<std::size_t>(2 * n_grid), 0.0);
        std::vector<double> exc_c(static_cast<std::size_t>(n_grid), 0.0);
        std::vector<double> vrho_c(static_cast<std::size_t>(2 * n_grid), 0.0);
        xc_lda_exc_vxc(&lda_x, n_grid, rho_pair.data(), exc_x.data(), vrho_x.data());
        xc_lda_exc_vxc(&lda_c, n_grid, rho_pair.data(), exc_c.data(), vrho_c.data());
        xc_func_end(&lda_x);
        xc_func_end(&lda_c);

        for (int i = 0; i < n_grid; ++i) {
            out.eps_xc_ha[static_cast<std::size_t>(i)] =
                exc_x[static_cast<std::size_t>(i)] + exc_c[static_cast<std::size_t>(i)];
            out.v_xc_up_ha[static_cast<std::size_t>(i)] =
                vrho_x[static_cast<std::size_t>(2 * i)] + vrho_c[static_cast<std::size_t>(2 * i)];
            out.v_xc_dn_ha[static_cast<std::size_t>(i)] =
                vrho_x[static_cast<std::size_t>(2 * i + 1)] + vrho_c[static_cast<std::size_t>(2 * i + 1)];
        }
        out.functional_name = std::string("LDA_X+") + corr_name;
        return out;
    }

    int x_id = -1;
    int c_id = -1;
    if (xc_kind == "PBE" || xc_kind == "LIBXC") {
        x_id = XC_GGA_X_PBE;
        c_id = XC_GGA_C_PBE;
        out.functional_name = "GGA_X_PBE+GGA_C_PBE";
    } else if (xc_kind == "PBESOL") {
#ifdef XC_GGA_X_PBE_SOL
#ifdef XC_GGA_C_PBE_SOL
        x_id = XC_GGA_X_PBE_SOL;
        c_id = XC_GGA_C_PBE_SOL;
        out.functional_name = "GGA_X_PBE_SOL+GGA_C_PBE_SOL";
#else
        throw std::runtime_error("evaluate_xc_spin_polarized: XC_GGA_C_PBE_SOL unavailable");
#endif
#else
        throw std::runtime_error("evaluate_xc_spin_polarized: XC_GGA_X_PBE_SOL unavailable");
#endif
    } else {
        throw std::invalid_argument("evaluate_xc_spin_polarized: unsupported XC functional label");
    }

    const auto grad_up = compute_density_gradient(pw, rho_up_clamped);
    const auto grad_dn = compute_density_gradient(pw, rho_dn_clamped);
    std::vector<double> sigma_pair(static_cast<std::size_t>(3 * n_grid), 0.0);
    for (int i = 0; i < n_grid; ++i) {
        const auto& gu = grad_up.grad[static_cast<std::size_t>(i)];
        const auto& gd = grad_dn.grad[static_cast<std::size_t>(i)];
        sigma_pair[static_cast<std::size_t>(3 * i)] = gu[0] * gu[0] + gu[1] * gu[1] + gu[2] * gu[2];
        sigma_pair[static_cast<std::size_t>(3 * i + 1)] = gu[0] * gd[0] + gu[1] * gd[1] + gu[2] * gd[2];
        sigma_pair[static_cast<std::size_t>(3 * i + 2)] = gd[0] * gd[0] + gd[1] * gd[1] + gd[2] * gd[2];
    }

    xc_func_type gga_x;
    xc_func_type gga_c;
    if (xc_func_init(&gga_x, x_id, XC_POLARIZED) != 0) {
        throw std::runtime_error("evaluate_xc_spin_polarized: failed to initialize GGA exchange");
    }
    if (xc_func_init(&gga_c, c_id, XC_POLARIZED) != 0) {
        xc_func_end(&gga_x);
        throw std::runtime_error("evaluate_xc_spin_polarized: failed to initialize GGA correlation");
    }

    std::vector<double> exc_x(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> vrho_x(static_cast<std::size_t>(2 * n_grid), 0.0);
    std::vector<double> vsigma_x(static_cast<std::size_t>(3 * n_grid), 0.0);
    std::vector<double> exc_c(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> vrho_c(static_cast<std::size_t>(2 * n_grid), 0.0);
    std::vector<double> vsigma_c(static_cast<std::size_t>(3 * n_grid), 0.0);
    xc_gga_exc_vxc(
        &gga_x,
        n_grid,
        rho_pair.data(),
        sigma_pair.data(),
        exc_x.data(),
        vrho_x.data(),
        vsigma_x.data()
    );
    xc_gga_exc_vxc(
        &gga_c,
        n_grid,
        rho_pair.data(),
        sigma_pair.data(),
        exc_c.data(),
        vrho_c.data(),
        vsigma_c.data()
    );
    xc_func_end(&gga_x);
    xc_func_end(&gga_c);

    std::vector<double> vrho_up(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> vrho_dn(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> vs_uu(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> vs_ud(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> vs_dd(static_cast<std::size_t>(n_grid), 0.0);
    for (int i = 0; i < n_grid; ++i) {
        out.eps_xc_ha[static_cast<std::size_t>(i)] =
            exc_x[static_cast<std::size_t>(i)] + exc_c[static_cast<std::size_t>(i)];
        vrho_up[static_cast<std::size_t>(i)] =
            vrho_x[static_cast<std::size_t>(2 * i)] + vrho_c[static_cast<std::size_t>(2 * i)];
        vrho_dn[static_cast<std::size_t>(i)] =
            vrho_x[static_cast<std::size_t>(2 * i + 1)] + vrho_c[static_cast<std::size_t>(2 * i + 1)];
        vs_uu[static_cast<std::size_t>(i)] =
            vsigma_x[static_cast<std::size_t>(3 * i)] + vsigma_c[static_cast<std::size_t>(3 * i)];
        vs_ud[static_cast<std::size_t>(i)] =
            vsigma_x[static_cast<std::size_t>(3 * i + 1)] + vsigma_c[static_cast<std::size_t>(3 * i + 1)];
        vs_dd[static_cast<std::size_t>(i)] =
            vsigma_x[static_cast<std::size_t>(3 * i + 2)] + vsigma_c[static_cast<std::size_t>(3 * i + 2)];
    }

    const int nx = pw.fft_size[0];
    const int ny = pw.fft_size[1];
    const int nz = pw.fft_size[2];
    FFT3D fft(nx, ny, nz);
    auto divergence_of_weighted_gradient = [&](const std::vector<Vec3d>& grad_a,
                                               const std::vector<Vec3d>& grad_b,
                                               const std::vector<double>& fac_a,
                                               const std::vector<double>& fac_b) {
        std::vector<Complex> fx_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
        std::vector<Complex> fy_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
        std::vector<Complex> fz_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
        for (int i = 0; i < n_grid; ++i) {
            const auto& ga = grad_a[static_cast<std::size_t>(i)];
            const auto& gb = grad_b[static_cast<std::size_t>(i)];
            const double fx =
                fac_a[static_cast<std::size_t>(i)] * ga[0] + fac_b[static_cast<std::size_t>(i)] * gb[0];
            const double fy =
                fac_a[static_cast<std::size_t>(i)] * ga[1] + fac_b[static_cast<std::size_t>(i)] * gb[1];
            const double fz =
                fac_a[static_cast<std::size_t>(i)] * ga[2] + fac_b[static_cast<std::size_t>(i)] * gb[2];
            fx_r_c[static_cast<std::size_t>(i)] = Complex{fx, 0.0};
            fy_r_c[static_cast<std::size_t>(i)] = Complex{fy, 0.0};
            fz_r_c[static_cast<std::size_t>(i)] = Complex{fz, 0.0};
        }
        std::vector<Complex> fx_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
        std::vector<Complex> fy_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
        std::vector<Complex> fz_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
        fft.forward(fx_r_c.data(), fx_g.data());
        fft.forward(fy_r_c.data(), fy_g.data());
        fft.forward(fz_r_c.data(), fz_g.data());

        const Complex imag_unit{0.0, 1.0};
        std::vector<Complex> div_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
        std::vector<Complex> div_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
        for (int idx = 0; idx < n_grid; ++idx) {
            const auto& g = grad_up.gcart_by_idx[static_cast<std::size_t>(idx)];
            div_g[static_cast<std::size_t>(idx)] = imag_unit * (
                g[0] * fx_g[static_cast<std::size_t>(idx)]
                + g[1] * fy_g[static_cast<std::size_t>(idx)]
                + g[2] * fz_g[static_cast<std::size_t>(idx)]
            );
        }
        fft.backward(div_g.data(), div_r_c.data());
        std::vector<double> div(static_cast<std::size_t>(n_grid), 0.0);
        for (int idx = 0; idx < n_grid; ++idx) {
            div[static_cast<std::size_t>(idx)] = std::real(div_r_c[static_cast<std::size_t>(idx)]);
        }
        return div;
    };

    std::vector<double> fac_up_uu(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> fac_up_ud(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> fac_dn_dd(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> fac_dn_ud(static_cast<std::size_t>(n_grid), 0.0);
    for (int i = 0; i < n_grid; ++i) {
        fac_up_uu[static_cast<std::size_t>(i)] = 2.0 * vs_uu[static_cast<std::size_t>(i)];
        fac_up_ud[static_cast<std::size_t>(i)] = vs_ud[static_cast<std::size_t>(i)];
        fac_dn_dd[static_cast<std::size_t>(i)] = 2.0 * vs_dd[static_cast<std::size_t>(i)];
        fac_dn_ud[static_cast<std::size_t>(i)] = vs_ud[static_cast<std::size_t>(i)];
    }

    const auto div_up = divergence_of_weighted_gradient(
        grad_up.grad,
        grad_dn.grad,
        fac_up_uu,
        fac_up_ud
    );
    const auto div_dn = divergence_of_weighted_gradient(
        grad_dn.grad,
        grad_up.grad,
        fac_dn_dd,
        fac_dn_ud
    );
    for (int i = 0; i < n_grid; ++i) {
        out.v_xc_up_ha[static_cast<std::size_t>(i)] =
            vrho_up[static_cast<std::size_t>(i)] - div_up[static_cast<std::size_t>(i)];
        out.v_xc_dn_ha[static_cast<std::size_t>(i)] =
            vrho_dn[static_cast<std::size_t>(i)] - div_dn[static_cast<std::size_t>(i)];
    }
    return out;
#endif
}

DensityFunctionalComponents evaluate_density_functional_components_unpolarized_impl(
    const PlaneWaveBasis& pw,
    const std::vector<double>& rho_r,
    const std::string& xc_functional_label,
    bool xc_potential_zero_mean_by_density
) {
    const int n_grid = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
    if (static_cast<int>(rho_r.size()) != n_grid) {
        throw std::invalid_argument(
            "evaluate_density_functional_components_unpolarized: rho size mismatch with FFT grid");
    }

    DensityFunctionalComponents out;
    const double dv = pw.lattice.volume / static_cast<double>(n_grid);
    const auto v_h_r = hartree_potential_r_from_density(pw, rho_r);
    for (int i = 0; i < n_grid; ++i) {
        const double vh_rho = rho_r[static_cast<std::size_t>(i)] * v_h_r[static_cast<std::size_t>(i)];
        // V_H is in eV; divide by HA_TO_EV to store in Hartree.
        out.e_vh_rho_ha += vh_rho * dv / HA_TO_EV;
        out.e_hartree_ha += 0.5 * vh_rho * dv / HA_TO_EV;
    }

    const auto xc = evaluate_xc_unpolarized(pw, rho_r, xc_functional_label);
    const double vxc_shift_ha = xc_potential_zero_mean_by_density
        ? density_weighted_average_unpolarized(rho_r, xc.v_xc_ha, dv)
        : 0.0;
    out.e_xc_shift_ha = vxc_shift_ha;
    for (int i = 0; i < n_grid; ++i) {
        const double rho = std::max(0.0, rho_r[static_cast<std::size_t>(i)]);
        out.e_xc_ha += rho * xc.eps_xc_ha[static_cast<std::size_t>(i)] * dv;
        out.e_vxc_rho_ha += rho * (xc.v_xc_ha[static_cast<std::size_t>(i)] - vxc_shift_ha) * dv;
    }
    return out;
}

std::vector<double> hartree_potential_r_from_density(
    const PlaneWaveBasis& pw,
    const std::vector<double>& rho_r
) {
    const int nx = pw.fft_size[0];
    const int ny = pw.fft_size[1];
    const int nz = pw.fft_size[2];
    const int n_grid = nx * ny * nz;
    if (static_cast<int>(rho_r.size()) != n_grid) {
        throw std::invalid_argument("hartree_potential_r_from_density: rho_r size mismatch with FFT grid");
    }

    FFT3D fft(nx, ny, nz);
    std::vector<Complex> rho_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> rho_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> v_h_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> v_h_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});

    for (int i = 0; i < n_grid; ++i) {
        rho_c[static_cast<std::size_t>(i)] = Complex{rho_r[static_cast<std::size_t>(i)], 0.0};
    }
    fft.forward(rho_c.data(), rho_g.data());

    // Compute in eV-Ang unit system matching the target convention.
    // e^2 in eV*Ang = HA_TO_EV * BOHR_TO_ANG
    // Coulomb kernel in eV*Ang^3: 4*pi*e^2 / |G_ang|^2
    // Density FFT from e/Bohr^3 grid -> e/Ang^3: divide by BOHR_TO_ANG^3
    // Combined: 4*pi*HA_TO_EV / |G_bohr|^2   [eV]
    constexpr double FOUR_PI_HA_TO_EV = 4.0 * PI * HA_TO_EV;

    for (int ix = 0; ix < nx; ++ix) {
        const int gx = signed_miller_from_fft_index(ix, nx);
        for (int iy = 0; iy < ny; ++iy) {
            const int gy = signed_miller_from_fft_index(iy, ny);
            for (int iz = 0; iz < nz; ++iz) {
                const int gz = signed_miller_from_fft_index(iz, nz);
                const int idx = flat_index_3d(ix, iy, iz, ny, nz);
                const Vec3d gcart = matvec(pw.lattice.G, Vec3i{gx, gy, gz});
                const double g2 = norm2(gcart);
                if (g2 <= 1e-14) {
                    v_h_g[static_cast<std::size_t>(idx)] = Complex{0.0, 0.0};
                } else {
                    v_h_g[static_cast<std::size_t>(idx)] = (FOUR_PI_HA_TO_EV / g2) * rho_g[static_cast<std::size_t>(idx)];
                }
            }
        }
    }
    fft.backward(v_h_g.data(), v_h_r_c.data());

    std::vector<double> out(static_cast<std::size_t>(n_grid), 0.0);
    for (int i = 0; i < n_grid; ++i) {
        out[static_cast<std::size_t>(i)] = std::real(v_h_r_c[static_cast<std::size_t>(i)]);
    }
    return out;
}

std::vector<double> kerker_precondition_residual_r(
    const PlaneWaveBasis& pw,
    FFT3D& fft,
    const std::vector<double>& residual_r,
    double k_tf_bohr_inv
) {
    const int nx = pw.fft_size[0];
    const int ny = pw.fft_size[1];
    const int nz = pw.fft_size[2];
    const int n_grid = nx * ny * nz;
    if (static_cast<int>(residual_r.size()) != n_grid) {
        throw std::invalid_argument("kerker_precondition_residual_r: residual size mismatch with FFT grid");
    }
    if (!(k_tf_bohr_inv >= 0.0)) {
        throw std::invalid_argument("kerker_precondition_residual_r: k_tf must be non-negative");
    }

    std::vector<Complex> res_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> res_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> pre_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});

    for (int i = 0; i < n_grid; ++i) {
        res_r_c[static_cast<std::size_t>(i)] = Complex{residual_r[static_cast<std::size_t>(i)], 0.0};
    }
    fft.forward(res_r_c.data(), res_g.data());

    const double k_tf2 = k_tf_bohr_inv * k_tf_bohr_inv;
    for (int ix = 0; ix < nx; ++ix) {
        const int gx = signed_miller_from_fft_index(ix, nx);
        for (int iy = 0; iy < ny; ++iy) {
            const int gy = signed_miller_from_fft_index(iy, ny);
            for (int iz = 0; iz < nz; ++iz) {
                const int gz = signed_miller_from_fft_index(iz, nz);
                const int idx = flat_index_3d(ix, iy, iz, ny, nz);
                const Vec3d gcart = matvec(pw.lattice.G, Vec3i{gx, gy, gz});
                const double g2 = norm2(gcart);
                const double factor = (g2 <= 1e-14) ? 1.0 : (g2 / (g2 + k_tf2));
                res_g[static_cast<std::size_t>(idx)] *= factor;
            }
        }
    }

    fft.backward(res_g.data(), pre_r_c.data());
    std::vector<double> out(static_cast<std::size_t>(n_grid), 0.0);
    for (int i = 0; i < n_grid; ++i) {
        out[static_cast<std::size_t>(i)] = std::real(pre_r_c[static_cast<std::size_t>(i)]);
    }
    return out;
}

std::vector<double> kinetic_diagonal_kpoint(
    const PlaneWaveBasis& pw,
    const Vec3d& k_frac
) {
    std::vector<double> kinetic(static_cast<std::size_t>(pw.gvecs.size()), 0.0);
    const Vec3d k_cart = matvec(pw.lattice.G, k_frac);
    for (std::size_t ig = 0; ig < pw.gvecs.size(); ++ig) {
        const Vec3d g_cart = matvec(pw.lattice.G, pw.gvecs[ig]);
        const Vec3d gk_cart{g_cart[0] + k_cart[0], g_cart[1] + k_cart[1], g_cart[2] + k_cart[2]};
        kinetic[ig] = 0.5 * norm2(gk_cart);
    }
    return kinetic;
}

std::vector<Complex> dense_matvec_col_major(
    const std::vector<Complex>& a_col_major,
    int n,
    const std::vector<Complex>& x
) {
    if (static_cast<int>(a_col_major.size()) != n * n || static_cast<int>(x.size()) != n) {
        throw std::invalid_argument("dense_matvec_col_major: size mismatch");
    }
    std::vector<Complex> y(static_cast<std::size_t>(n), Complex{0.0, 0.0});
    for (int row = 0; row < n; ++row) {
        Complex sum{0.0, 0.0};
        for (int col = 0; col < n; ++col) {
            sum += a_col_major[static_cast<std::size_t>(row + n * col)] * x[static_cast<std::size_t>(col)];
        }
        y[static_cast<std::size_t>(row)] = sum;
    }
    return y;
}

double l2_norm_complex(const std::vector<Complex>& x) {
    double sum = 0.0;
    for (const auto& v : x) {
        sum += std::norm(v);
    }
    return std::sqrt(sum);
}

double max_generalized_residual_norm(
    const std::vector<Complex>& h_col_major,
    const std::vector<Complex>& s_col_major,
    int n,
    const std::vector<Complex>& eigenvectors_col_major,
    const std::vector<double>& eigenvalues_ha
) {
    const int n_bands = static_cast<int>(eigenvalues_ha.size());
    if (static_cast<int>(eigenvectors_col_major.size()) != n * n_bands) {
        throw std::invalid_argument("max_generalized_residual_norm: eigenvector size mismatch");
    }
    if (static_cast<int>(h_col_major.size()) != n * n || static_cast<int>(s_col_major.size()) != n * n) {
        throw std::invalid_argument("max_generalized_residual_norm: matrix size mismatch");
    }
    double max_res = 0.0;
    for (int band = 0; band < n_bands; ++band) {
        std::vector<Complex> x(static_cast<std::size_t>(n), Complex{0.0, 0.0});
        for (int i = 0; i < n; ++i) {
            x[static_cast<std::size_t>(i)] = eigenvectors_col_major[static_cast<std::size_t>(i + n * band)];
        }
        const auto hx = dense_matvec_col_major(h_col_major, n, x);
        const auto sx = dense_matvec_col_major(s_col_major, n, x);
        std::vector<Complex> r(static_cast<std::size_t>(n), Complex{0.0, 0.0});
        for (int i = 0; i < n; ++i) {
            r[static_cast<std::size_t>(i)] =
                hx[static_cast<std::size_t>(i)]
                - eigenvalues_ha[static_cast<std::size_t>(band)] * sx[static_cast<std::size_t>(i)];
        }
        max_res = std::max(max_res, l2_norm_complex(r));
    }
    return max_res;
}

OccupationResult occupations_kpoints(
    const std::vector<std::vector<double>>& eigenvalues_by_k,
    const std::vector<double>& kpoint_weights,
    double n_electrons,
    double sigma_ha,
    int ismear,
    double max_occupation_per_state,
    const std::array<int, 3>& kpoint_grid = {0, 0, 0},
    const std::vector<int>& full_to_reduced_kpoint = {}
) {
    OccupationInput occ_input;
    occ_input.eigenvalues_by_k = eigenvalues_by_k;
    occ_input.kpoint_weights = kpoint_weights;
    occ_input.electron_count = n_electrons;
    occ_input.sigma_ha = sigma_ha;
    occ_input.ismear = ismear;
    occ_input.max_occupation_per_state = max_occupation_per_state;
    occ_input.kpoint_grid = kpoint_grid;
    occ_input.full_to_reduced_kpoint = full_to_reduced_kpoint;
    return compute_occupations_kpoints(occ_input);
}

double density_weighted_average_unpolarized(
    const std::vector<double>& rho_r,
    const std::vector<double>& v_r,
    double dv
) {
    if (rho_r.size() != v_r.size()) {
        throw std::invalid_argument("density_weighted_average_unpolarized: size mismatch");
    }
    double rho_int = 0.0;
    double rho_v_int = 0.0;
    for (std::size_t i = 0; i < rho_r.size(); ++i) {
        const double rho = std::max(0.0, rho_r[i]);
        rho_int += rho * dv;
        rho_v_int += rho * v_r[i] * dv;
    }
    if (!(rho_int > 1e-14)) {
        return 0.0;
    }
    return rho_v_int / rho_int;
}

double density_weighted_average_spin(
    const std::vector<double>& rho_up_r,
    const std::vector<double>& rho_dn_r,
    const std::vector<double>& v_up_r,
    const std::vector<double>& v_dn_r,
    double dv
) {
    if (rho_up_r.size() != rho_dn_r.size()
        || rho_up_r.size() != v_up_r.size()
        || rho_up_r.size() != v_dn_r.size()) {
        throw std::invalid_argument("density_weighted_average_spin: size mismatch");
    }
    double rho_int = 0.0;
    double rho_v_int = 0.0;
    for (std::size_t i = 0; i < rho_up_r.size(); ++i) {
        const double rho_up = std::max(0.0, rho_up_r[i]);
        const double rho_dn = std::max(0.0, rho_dn_r[i]);
        rho_int += (rho_up + rho_dn) * dv;
        rho_v_int += (rho_up * v_up_r[i] + rho_dn * v_dn_r[i]) * dv;
    }
    if (!(rho_int > 1e-14)) {
        return 0.0;
    }
    return rho_v_int / rho_int;
}

OverlapNormMetrics compute_overlap_norm_metrics(
    const std::vector<NonlocalMatvecOp>& overlap_ops_by_k,
    const std::vector<std::vector<Complex>>& eigenvectors_by_k_col_major,
    const std::vector<std::vector<double>>& occupations_by_k,
    int n_pw
) {
    OverlapNormMetrics metrics;
    if (overlap_ops_by_k.empty()) {
        return metrics;
    }
    const int n_k = static_cast<int>(overlap_ops_by_k.size());
    if (static_cast<int>(eigenvectors_by_k_col_major.size()) != n_k
        || static_cast<int>(occupations_by_k.size()) != n_k) {
        throw std::invalid_argument(
            "compute_overlap_norm_metrics: k-point container size mismatch");
    }

    for (int ik = 0; ik < n_k; ++ik) {
        const auto& eigvec_col_major = eigenvectors_by_k_col_major[static_cast<std::size_t>(ik)];
        const auto& occ_k = occupations_by_k[static_cast<std::size_t>(ik)];
        if (occ_k.empty()) {
            continue;
        }
        const int n_bands_k = static_cast<int>(occ_k.size());
        if (n_bands_k <= 0
            || static_cast<int>(eigvec_col_major.size()) % n_bands_k != 0) {
            throw std::invalid_argument(
                "compute_overlap_norm_metrics: eigenvector matrix size mismatch");
        }
        const int n_pw_k = static_cast<int>(eigvec_col_major.size()) / n_bands_k;
        if (n_pw > 0 && n_pw_k != n_pw) {
            // Per-k compact basis is allowed; metrics are evaluated in the active basis of each k-point.
        }
        std::vector<Complex> ovl_vec(static_cast<std::size_t>(n_pw_k), Complex{0.0, 0.0});
        std::vector<Complex> s_vec(static_cast<std::size_t>(n_pw_k), Complex{0.0, 0.0});
        const auto& ovl_op = overlap_ops_by_k[static_cast<std::size_t>(ik)];
        for (int band = 0; band < n_bands_k; ++band) {
            const double occ = occ_k[static_cast<std::size_t>(band)];
            if (occ == 0.0) {
                continue;
            }
            const Complex* psi = eigvec_col_major.data() + static_cast<std::ptrdiff_t>(n_pw_k) * band;
            ovl_op(psi, ovl_vec.data(), n_pw_k, 1);
            double euclid_norm = 0.0;
            Complex s_overlap{0.0, 0.0};
            for (int ig = 0; ig < n_pw_k; ++ig) {
                const Complex c = psi[static_cast<std::size_t>(ig)];
                s_vec[static_cast<std::size_t>(ig)] = c + ovl_vec[static_cast<std::size_t>(ig)];
                euclid_norm += std::norm(c);
                s_overlap += std::conj(c) * s_vec[static_cast<std::size_t>(ig)];
            }
            const double s_norm = s_overlap.real();
            metrics.weighted_euclid_norm_sum += occ * euclid_norm;
            metrics.weighted_s_norm_sum += occ * s_norm;
            metrics.weighted_s_minus_euclid_sum += occ * (s_norm - euclid_norm);
            metrics.max_abs_s_minus_one =
                std::max(metrics.max_abs_s_minus_one, std::abs(s_norm - 1.0));
            metrics.max_abs_euclid_minus_one =
                std::max(metrics.max_abs_euclid_minus_one, std::abs(euclid_norm - 1.0));
            metrics.max_abs_s_minus_euclid =
                std::max(metrics.max_abs_s_minus_euclid, std::abs(s_norm - euclid_norm));
        }
    }
    return metrics;
}

EnergyComponents compute_energy_components_kpoints(
    const PlaneWaveBasis& pw,
    const std::vector<std::vector<double>>& kinetic_by_k,
    const std::vector<std::vector<double>>& eigenvalues_by_k,
    const std::vector<double>& v_ext_r_ev,
    const std::vector<double>& rho_r,
    const std::vector<std::vector<double>>& occupations_by_k,
    const std::vector<std::vector<Complex>>& eigenvectors_by_k,
    const std::string& xc_functional_label,
    const std::vector<std::vector<Complex>>& h_nonlocal_by_k,
    bool nonlocal_present,
    bool xc_potential_zero_mean_by_density,
    const std::vector<double>& rho_core_r = {}
) {
    const int n_k = static_cast<int>(kinetic_by_k.size());
    if (n_k <= 0) {
        throw std::invalid_argument("compute_energy_components_kpoints: at least one k-point is required");
    }

    const int n_pw = static_cast<int>(pw.gvecs.size());
    const int n_grid = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];

    if (static_cast<int>(v_ext_r_ev.size()) != n_grid || static_cast<int>(rho_r.size()) != n_grid) {
        throw std::invalid_argument("compute_energy_components_kpoints: real-space array size mismatch with FFT grid");
    }
    if (static_cast<int>(eigenvalues_by_k.size()) != n_k
        || static_cast<int>(occupations_by_k.size()) != n_k
        || static_cast<int>(eigenvectors_by_k.size()) != n_k) {
        throw std::invalid_argument("compute_energy_components_kpoints: k-point container size mismatch");
    }
    const bool has_nonlocal_matrix = !h_nonlocal_by_k.empty();
    if (has_nonlocal_matrix && static_cast<int>(h_nonlocal_by_k.size()) != n_k) {
        throw std::invalid_argument("compute_energy_components_kpoints: nonlocal matrix k-point size mismatch");
    }

    EnergyComponents energy;
    double occupied_electron_sum = 0.0;
    for (int ik = 0; ik < n_k; ++ik) {
        const int n_pw_k = static_cast<int>(kinetic_by_k[static_cast<std::size_t>(ik)].size());
        if (n_pw_k <= 0) {
            throw std::invalid_argument("compute_energy_components_kpoints: kinetic diagonal size mismatch");
        }
        const int n_bands_k = static_cast<int>(eigenvalues_by_k[static_cast<std::size_t>(ik)].size());
        if (n_bands_k <= 0) {
            throw std::invalid_argument("compute_energy_components_kpoints: at least one band is required");
        }
        if (static_cast<int>(occupations_by_k[static_cast<std::size_t>(ik)].size()) != n_bands_k) {
            throw std::invalid_argument("compute_energy_components_kpoints: occupations size mismatch");
        }
        if (static_cast<int>(eigenvectors_by_k[static_cast<std::size_t>(ik)].size()) != n_pw_k * n_bands_k) {
            throw std::invalid_argument("compute_energy_components_kpoints: eigenvector matrix size mismatch");
        }

        for (int band = 0; band < n_bands_k; ++band) {
            const double occ = occupations_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(band)];
            if (occ == 0.0) {
                continue;
            }
            occupied_electron_sum += occ;
            energy.e_band_ha += occ * eigenvalues_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(band)];

            double band_kin_ha = 0.0;
            for (int ig = 0; ig < n_pw_k; ++ig) {
                const Complex c = eigenvectors_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(ig + n_pw_k * band)];
                band_kin_ha += kinetic_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(ig)] * std::norm(c);
            }
            energy.e_kin_ha += occ * band_kin_ha;
        }
    }
    energy.e_band_raw_ha = energy.e_band_ha;
    energy.e_band_occupied_electron_sum = occupied_electron_sum;

    const double dv = pw.lattice.volume / static_cast<double>(n_grid);
    for (int i = 0; i < n_grid; ++i) {
        // v_ext_r_ev is in eV; divide by HA_TO_EV to store in Hartree.
        energy.e_ext_ha += rho_r[static_cast<std::size_t>(i)] * v_ext_r_ev[static_cast<std::size_t>(i)] * dv / HA_TO_EV;
    }

    const auto v_h_r = hartree_potential_r_from_density(pw, rho_r);
    for (int i = 0; i < n_grid; ++i) {
        const double vh_rho = rho_r[static_cast<std::size_t>(i)] * v_h_r[static_cast<std::size_t>(i)];
        // V_H is in eV; divide by HA_TO_EV to store in Hartree.
        energy.e_vh_rho_ha += vh_rho * dv / HA_TO_EV;
        energy.e_hartree_ha += 0.5 * vh_rho * dv / HA_TO_EV;
    }

    const auto rho_xc_r = add_core_density_for_xc(rho_r, rho_core_r);
    const auto xc = evaluate_xc_unpolarized(pw, rho_xc_r, xc_functional_label);
    if (xc.eps_xc_ha.size() != static_cast<std::size_t>(n_grid)
        || xc.v_xc_ha.size() != static_cast<std::size_t>(n_grid)) {
        throw std::runtime_error("compute_energy_components_kpoints: unexpected XC output size");
    }
    const double vxc_shift_ha = xc_potential_zero_mean_by_density
        ? density_weighted_average_unpolarized(rho_xc_r, xc.v_xc_ha, dv)
        : 0.0;
    energy.e_band_xc_shift_ha = vxc_shift_ha;
    if (xc_potential_zero_mean_by_density) {
        const double correction = -vxc_shift_ha * occupied_electron_sum;
        energy.e_band_xc_shift_correction_ha = correction;
        energy.e_band_ha += correction;
    }
    for (int i = 0; i < n_grid; ++i) {
        const double rho_xc = std::max(0.0, rho_xc_r[static_cast<std::size_t>(i)]);
        const double rho_val = std::max(0.0, rho_r[static_cast<std::size_t>(i)]);
        energy.e_xc_ha += rho_xc * xc.eps_xc_ha[static_cast<std::size_t>(i)] * dv;
        energy.e_vxc_rho_ha += rho_val * (xc.v_xc_ha[static_cast<std::size_t>(i)] - vxc_shift_ha) * dv;
    }

    if (nonlocal_present) {
        double e_nl_matrix_ha = 0.0;
        if (has_nonlocal_matrix) {
            for (int ik = 0; ik < n_k; ++ik) {
                const auto& h_nl = h_nonlocal_by_k[static_cast<std::size_t>(ik)];
                if (static_cast<int>(h_nl.size()) != n_pw * n_pw) {
                    throw std::invalid_argument("compute_energy_components_kpoints: nonlocal matrix size mismatch");
                }
                e_nl_matrix_ha += nonlocal_energy_from_eigensystem(
                    h_nl,
                    n_pw,
                    eigenvectors_by_k[static_cast<std::size_t>(ik)],
                    occupations_by_k[static_cast<std::size_t>(ik)]
                );
            }
        }
        const double e_nl_residual_ha =
            energy.e_band_ha
            - energy.e_kin_ha
            - energy.e_ext_ha
            - energy.e_vh_rho_ha
            - energy.e_vxc_rho_ha;
        energy.e_nl_matrix_ha = has_nonlocal_matrix ? e_nl_matrix_ha : e_nl_residual_ha;
        energy.e_nl_residual_ha = e_nl_residual_ha;
        energy.e_nl_mismatch_ha = has_nonlocal_matrix
            ? std::abs(e_nl_matrix_ha - e_nl_residual_ha)
            : 0.0;
        // Use direct matrix expectation when available; otherwise use variational residual.
        energy.e_nl_ha = has_nonlocal_matrix ? e_nl_matrix_ha : e_nl_residual_ha;
    } else {
        energy.e_nl_ha = 0.0;
        energy.e_nl_matrix_ha = 0.0;
        energy.e_nl_residual_ha = 0.0;
        energy.e_nl_mismatch_ha = 0.0;
    }

    energy.e_double_count_ha =
        energy.e_vh_rho_ha
        + energy.e_vxc_rho_ha
        - energy.e_hartree_ha
        - energy.e_xc_ha;
    energy.e_total_band_dc_ha = energy.e_band_raw_ha - energy.e_double_count_ha;

    return energy;
}

EnergyComponents compute_energy_components_kpoints_spin(
    const PlaneWaveBasis& pw,
    const std::vector<std::vector<double>>& kinetic_by_k,
    const std::vector<std::vector<double>>& eigenvalues_up_by_k,
    const std::vector<std::vector<double>>& eigenvalues_dn_by_k,
    const std::vector<double>& v_ext_r_ev,
    const std::vector<double>& rho_up_r,
    const std::vector<double>& rho_dn_r,
    const std::vector<std::vector<double>>& occupations_up_by_k,
    const std::vector<std::vector<double>>& occupations_dn_by_k,
    const std::vector<std::vector<Complex>>& eigenvectors_up_by_k,
    const std::vector<std::vector<Complex>>& eigenvectors_dn_by_k,
    const std::string& xc_functional_label,
    const std::vector<std::vector<Complex>>& h_nonlocal_by_k,
    bool nonlocal_present,
    bool xc_potential_zero_mean_by_density,
    const std::vector<double>& rho_core_r = {}
) {
    const int n_k = static_cast<int>(kinetic_by_k.size());
    if (n_k <= 0) {
        throw std::invalid_argument("compute_energy_components_kpoints_spin: at least one k-point is required");
    }
    const int n_pw = static_cast<int>(pw.gvecs.size());
    const int n_grid = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
    if (static_cast<int>(v_ext_r_ev.size()) != n_grid
        || static_cast<int>(rho_up_r.size()) != n_grid
        || static_cast<int>(rho_dn_r.size()) != n_grid) {
        throw std::invalid_argument("compute_energy_components_kpoints_spin: real-space array size mismatch with FFT grid");
    }
    if (static_cast<int>(eigenvalues_up_by_k.size()) != n_k
        || static_cast<int>(eigenvalues_dn_by_k.size()) != n_k
        || static_cast<int>(occupations_up_by_k.size()) != n_k
        || static_cast<int>(occupations_dn_by_k.size()) != n_k
        || static_cast<int>(eigenvectors_up_by_k.size()) != n_k
        || static_cast<int>(eigenvectors_dn_by_k.size()) != n_k) {
        throw std::invalid_argument("compute_energy_components_kpoints_spin: k-point container size mismatch");
    }
    const bool has_nonlocal_matrix = !h_nonlocal_by_k.empty();
    if (has_nonlocal_matrix && static_cast<int>(h_nonlocal_by_k.size()) != n_k) {
        throw std::invalid_argument("compute_energy_components_kpoints_spin: nonlocal matrix k-point size mismatch");
    }

    EnergyComponents energy;
    double occupied_electron_sum = 0.0;
    auto accumulate_spin_channel = [&](const std::vector<std::vector<double>>& eigenvalues_by_k,
                                       const std::vector<std::vector<double>>& occupations_by_k,
                                       const std::vector<std::vector<Complex>>& eigenvectors_by_k) {
        for (int ik = 0; ik < n_k; ++ik) {
            const int n_pw_k = static_cast<int>(kinetic_by_k[static_cast<std::size_t>(ik)].size());
            if (n_pw_k <= 0) {
                throw std::invalid_argument("compute_energy_components_kpoints_spin: kinetic diagonal size mismatch");
            }
            const int n_bands_k = static_cast<int>(eigenvalues_by_k[static_cast<std::size_t>(ik)].size());
            if (n_bands_k <= 0
                || static_cast<int>(occupations_by_k[static_cast<std::size_t>(ik)].size()) != n_bands_k
                || static_cast<int>(eigenvectors_by_k[static_cast<std::size_t>(ik)].size()) != n_pw_k * n_bands_k) {
                throw std::invalid_argument("compute_energy_components_kpoints_spin: spin channel size mismatch");
            }
            for (int band = 0; band < n_bands_k; ++band) {
                const double occ = occupations_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(band)];
                if (occ == 0.0) {
                    continue;
                }
                occupied_electron_sum += occ;
                energy.e_band_ha += occ * eigenvalues_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(band)];
                double band_kin_ha = 0.0;
                for (int ig = 0; ig < n_pw_k; ++ig) {
                    const Complex c =
                        eigenvectors_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(ig + n_pw_k * band)];
                    band_kin_ha += kinetic_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(ig)] * std::norm(c);
                }
                energy.e_kin_ha += occ * band_kin_ha;
            }
        }
    };
    accumulate_spin_channel(eigenvalues_up_by_k, occupations_up_by_k, eigenvectors_up_by_k);
    accumulate_spin_channel(eigenvalues_dn_by_k, occupations_dn_by_k, eigenvectors_dn_by_k);
    energy.e_band_raw_ha = energy.e_band_ha;
    energy.e_band_occupied_electron_sum = occupied_electron_sum;

    std::vector<double> rho_total_r(static_cast<std::size_t>(n_grid), 0.0);
    for (int i = 0; i < n_grid; ++i) {
        rho_total_r[static_cast<std::size_t>(i)] =
            rho_up_r[static_cast<std::size_t>(i)] + rho_dn_r[static_cast<std::size_t>(i)];
    }

    const double dv = pw.lattice.volume / static_cast<double>(n_grid);
    for (int i = 0; i < n_grid; ++i) {
        // v_ext_r_ev is in eV; divide by HA_TO_EV to store in Hartree.
        energy.e_ext_ha += rho_total_r[static_cast<std::size_t>(i)] * v_ext_r_ev[static_cast<std::size_t>(i)] * dv / HA_TO_EV;
    }

    const auto v_h_r = hartree_potential_r_from_density(pw, rho_total_r);
    for (int i = 0; i < n_grid; ++i) {
        const double vh_rho = rho_total_r[static_cast<std::size_t>(i)] * v_h_r[static_cast<std::size_t>(i)];
        // V_H is in eV; divide by HA_TO_EV to store in Hartree.
        energy.e_vh_rho_ha += vh_rho * dv / HA_TO_EV;
        energy.e_hartree_ha += 0.5 * vh_rho * dv / HA_TO_EV;
    }

    // Build core-corrected spin densities for XC
    std::vector<double> rho_core_half;
    if (!rho_core_r.empty()) {
        rho_core_half.resize(rho_core_r.size());
        for (std::size_t i = 0; i < rho_core_half.size(); ++i) {
            rho_core_half[i] = 0.5 * rho_core_r[i];
        }
    }
    const auto rho_up_xc = add_core_density_for_xc(rho_up_r, rho_core_half);
    const auto rho_dn_xc = add_core_density_for_xc(rho_dn_r, rho_core_half);
    const auto xc = evaluate_xc_spin_polarized(pw, rho_up_xc, rho_dn_xc, xc_functional_label);
    if (xc.eps_xc_ha.size() != static_cast<std::size_t>(n_grid)
        || xc.v_xc_up_ha.size() != static_cast<std::size_t>(n_grid)
        || xc.v_xc_dn_ha.size() != static_cast<std::size_t>(n_grid)) {
        throw std::runtime_error("compute_energy_components_kpoints_spin: unexpected XC output size");
    }
    const double vxc_shift_ha = xc_potential_zero_mean_by_density
        ? density_weighted_average_spin(rho_up_xc, rho_dn_xc, xc.v_xc_up_ha, xc.v_xc_dn_ha, dv)
        : 0.0;
    energy.e_band_xc_shift_ha = vxc_shift_ha;
    if (xc_potential_zero_mean_by_density) {
        const double correction = -vxc_shift_ha * occupied_electron_sum;
        energy.e_band_xc_shift_correction_ha = correction;
        energy.e_band_ha += correction;
    }
    for (int i = 0; i < n_grid; ++i) {
        const double rho_up_xc_i = std::max(0.0, rho_up_xc[static_cast<std::size_t>(i)]);
        const double rho_dn_xc_i = std::max(0.0, rho_dn_xc[static_cast<std::size_t>(i)]);
        const double rho_up_val = std::max(0.0, rho_up_r[static_cast<std::size_t>(i)]);
        const double rho_dn_val = std::max(0.0, rho_dn_r[static_cast<std::size_t>(i)]);
        energy.e_xc_ha += (rho_up_xc_i + rho_dn_xc_i) * xc.eps_xc_ha[static_cast<std::size_t>(i)] * dv;
        energy.e_vxc_rho_ha += (
            rho_up_val * (xc.v_xc_up_ha[static_cast<std::size_t>(i)] - vxc_shift_ha)
            + rho_dn_val * (xc.v_xc_dn_ha[static_cast<std::size_t>(i)] - vxc_shift_ha)
        ) * dv;
    }

    if (nonlocal_present) {
        double e_nl_matrix_ha = 0.0;
        if (has_nonlocal_matrix) {
            for (int ik = 0; ik < n_k; ++ik) {
                const auto& h_nl = h_nonlocal_by_k[static_cast<std::size_t>(ik)];
                if (static_cast<int>(h_nl.size()) != n_pw * n_pw) {
                    throw std::invalid_argument("compute_energy_components_kpoints_spin: nonlocal matrix size mismatch");
                }
                e_nl_matrix_ha += nonlocal_energy_from_eigensystem(
                    h_nl,
                    n_pw,
                    eigenvectors_up_by_k[static_cast<std::size_t>(ik)],
                    occupations_up_by_k[static_cast<std::size_t>(ik)]
                );
                e_nl_matrix_ha += nonlocal_energy_from_eigensystem(
                    h_nl,
                    n_pw,
                    eigenvectors_dn_by_k[static_cast<std::size_t>(ik)],
                    occupations_dn_by_k[static_cast<std::size_t>(ik)]
                );
            }
        }
        const double e_nl_residual_ha =
            energy.e_band_ha
            - energy.e_kin_ha
            - energy.e_ext_ha
            - energy.e_vh_rho_ha
            - energy.e_vxc_rho_ha;
        energy.e_nl_matrix_ha = has_nonlocal_matrix ? e_nl_matrix_ha : e_nl_residual_ha;
        energy.e_nl_residual_ha = e_nl_residual_ha;
        energy.e_nl_mismatch_ha = has_nonlocal_matrix
            ? std::abs(e_nl_matrix_ha - e_nl_residual_ha)
            : 0.0;
        energy.e_nl_ha = has_nonlocal_matrix ? e_nl_matrix_ha : e_nl_residual_ha;
    } else {
        energy.e_nl_ha = 0.0;
        energy.e_nl_matrix_ha = 0.0;
        energy.e_nl_residual_ha = 0.0;
        energy.e_nl_mismatch_ha = 0.0;
    }

    energy.e_double_count_ha =
        energy.e_vh_rho_ha
        + energy.e_vxc_rho_ha
        - energy.e_hartree_ha
        - energy.e_xc_ha;
    energy.e_total_band_dc_ha = energy.e_band_raw_ha - energy.e_double_count_ha;
    return energy;
}

} // namespace

std::vector<double> test_paw_side_brpre_metric_surface_values(
    const Lattice& lattice,
    double ecut_ha,
    const std::array<int, 3>& mix_grid,
    int n_paw,
    double bmix_ang_inv,
    double metric_cap) {
    if (!(ecut_ha > 0.0)) {
        throw std::invalid_argument(
            "test_paw_side_brpre_metric_surface_values: ecut must be positive");
    }
    (void)PlaneWaveBasis::build(lattice, ecut_ha);
    const double q0_bohr_inv = bmix_ang_inv * BOHR_TO_ANG;
    return build_reciprocal_charge_paw_metric_surface_values(
        lattice,
        mix_grid,
        n_paw,
        q0_bohr_inv,
        metric_cap);
}

std::string test_broyden_wc_policy_surface_note() {
    return broyden_runtime_update_note();
}

// VASP-compatible NBANDS default formula.
// Formula: max(NINT(NELECT+2)/2 + max(NIONS/2, 3), 3*NELECT/5)
// For integer NELECT: NINT(NELECT+2)/2 = (NELECT+2)/2 in C++ integer division.
// Reference: https://www.vasp.at/wiki/NBANDS
int select_vasp_default_nbands(int n_electrons, int n_ions) {
    const int half_nelect_plus = (n_electrons + 2) / 2;  // NINT(NELECT+2)/2
    const int term1 = half_nelect_plus + std::max(n_ions / 2, 3);
    const int term2 = (3 * n_electrons) / 5;
    return std::max(term1, term2);
}

int adjust_nbands_for_parallelism(int nbands, const ParallelBandSettings& parallel_settings) {
    const int kpar = std::max(parallel_settings.kpar, 1);
    const int total_ranks = std::max(parallel_settings.total_ranks, 1);
    const int available_ranks = std::max(1, total_ranks / kpar);

    int divisor = 1;
    if (parallel_settings.npar_explicit && parallel_settings.npar > 0) {
        // VASP: NPAR takes precedence over NCORE.
        divisor = parallel_settings.npar;
    } else if (parallel_settings.ncore_explicit && parallel_settings.ncore > 0) {
        divisor = std::max(1, available_ranks / parallel_settings.ncore);
    } else {
        // VASP defaults: KPAR=1, NCORE=1, NPAR=available ranks.
        divisor = available_ranks;
    }
    if (divisor <= 1) {
        return nbands;
    }
    return ((nbands + divisor - 1) / divisor) * divisor;
}

NbandsSelection compute_nbands_selection(
    int n_pw,
    int n_electrons,
    int n_ions,
    int user_nbands_setting,
    const ParallelBandSettings& parallel_settings
) {
    const int min_bands_required = (n_electrons + 1) / 2;  // ceil(NELECT/2)
    const int base_nbands = (user_nbands_setting > 0)
        ? user_nbands_setting
        : select_vasp_default_nbands(n_electrons, n_ions);
    const int adjusted_nbands = adjust_nbands_for_parallelism(base_nbands, parallel_settings);
    const int capped_nbands = std::min(adjusted_nbands, n_pw);
    const int effective_nbands = std::max(capped_nbands, std::min(min_bands_required, n_pw));
    const int kpar = std::max(parallel_settings.kpar, 1);
    const int total_ranks = std::max(parallel_settings.total_ranks, 1);
    const int available_ranks = std::max(1, total_ranks / kpar);
    int divisor = 1;
    if (parallel_settings.npar_explicit && parallel_settings.npar > 0) {
        divisor = parallel_settings.npar;
    } else if (parallel_settings.ncore_explicit && parallel_settings.ncore > 0) {
        divisor = std::max(1, available_ranks / parallel_settings.ncore);
    } else {
        divisor = available_ranks;
    }

    NbandsSelection result;
    result.user_requested = user_nbands_setting;
    result.vasp_base = base_nbands;
    result.parallel_divisor = divisor;
    result.parallel_adjusted = adjusted_nbands;
    result.effective = effective_nbands;
    result.capacity_capped = adjusted_nbands > n_pw;
    result.additional = std::max(0, adjusted_nbands - base_nbands);
    return result;
}

int select_effective_nbands(
    int n_pw,
    int n_electrons,
    int n_ions,
    int user_nbands_setting
) {
    return compute_nbands_selection(
        n_pw,
        n_electrons,
        n_ions,
        user_nbands_setting
    ).effective;
}

DensityFunctionalComponents evaluate_density_functional_components_unpolarized(
    const PlaneWaveBasis& pw,
    const std::vector<double>& rho_r,
    const std::string& xc_functional_label,
    bool xc_potential_zero_mean_by_density
) {
    return evaluate_density_functional_components_unpolarized_impl(
        pw,
        rho_r,
        xc_functional_label,
        xc_potential_zero_mean_by_density
    );
}

ScfResult run_scf_gamma_hartree(
    const PlaneWaveBasis& pw,
    const std::vector<double>& v_ext_r_ev,
    const ScfSettings& settings,
    const std::vector<std::vector<Complex>>& h_nonlocal_by_k,
    const std::vector<NonlocalMatvecOp>& nonlocal_ops_by_k,
    const std::vector<NonlocalMatvecOp>& overlap_ops_by_k
) {
    const std::vector<Vec3d> kpoints_frac{Vec3d{0.0, 0.0, 0.0}};
    const std::vector<double> kpoint_weights{1.0};
    return run_scf_kpoints_hartree(
        pw,
        v_ext_r_ev,
        kpoints_frac,
        kpoint_weights,
        settings,
        h_nonlocal_by_k,
        nonlocal_ops_by_k,
        overlap_ops_by_k,
        {}
    );
}

ScfResult run_scf_kpoints_hartree(
    const PlaneWaveBasis& pw,
    const std::vector<double>& v_ext_r_ev,
    const std::vector<Vec3d>& kpoints_frac,
    const std::vector<double>& kpoint_weights,
    const ScfSettings& settings,
    const std::vector<std::vector<Complex>>& h_nonlocal_by_k,
    const std::vector<NonlocalMatvecOp>& nonlocal_ops_by_k,
    const std::vector<NonlocalMatvecOp>& overlap_ops_by_k,
    const std::vector<KPointPWMapping>& kpoint_pw_mappings
) {
    if (!lapack_available()) {
        throw std::runtime_error("run_scf_kpoints_hartree: LAPACK is required");
    }
    if (settings.n_electrons <= 0) {
        throw std::invalid_argument("run_scf_kpoints_hartree: n_electrons must be positive");
    }
    if (settings.max_iter <= 0) {
        throw std::invalid_argument("run_scf_kpoints_hartree: max_iter must be positive");
    }
    if (settings.rho_tol_inf <= 0.0) {
        throw std::invalid_argument("run_scf_kpoints_hartree: rho_tol_inf must be positive");
    }
    if (settings.ispin != 1 && settings.ispin != 2) {
        throw std::invalid_argument("run_scf_kpoints_hartree: ispin must be 1 or 2");
    }
    if (settings.ismear != -5 && settings.ismear != -1 && settings.ismear != 0 && settings.ismear != 1) {
        throw std::invalid_argument("run_scf_kpoints_hartree: ismear must be -5, -1, 0, or 1");
    }
    if (settings.ismear == -5 && settings.ispin != 1) {
        throw std::invalid_argument("run_scf_kpoints_hartree: ISMEAR=-5 currently requires ISPIN=1");
    }
    if (!(settings.smearing_sigma_ha >= 0.0)) {
        throw std::invalid_argument("run_scf_kpoints_hartree: smearing_sigma_ha must be non-negative");
    }
    if (settings.nbands < 0) {
        throw std::invalid_argument("run_scf_kpoints_hartree: nbands must be positive when provided");
    }
    if (settings.total_ranks <= 0) {
        throw std::invalid_argument("run_scf_kpoints_hartree: total_ranks must be positive");
    }
    if (settings.ncore <= 0 || settings.kpar <= 0 || settings.npar <= 0) {
        throw std::invalid_argument("run_scf_kpoints_hartree: ncore, kpar, and npar must be positive");
    }

    const std::string algo = normalize_algo_label(settings.algo);
    if (algo != "NORMAL" && algo != "ALL" && algo != "FAST" && algo != "VERYFAST") {
        throw std::invalid_argument(
            "run_scf_kpoints_hartree: unsupported algo; supported: Normal, All, Fast, VeryFast"
        );
    }
    if (settings.istart != 0) {
        throw std::invalid_argument(
            "run_scf_kpoints_hartree: ISTART!=0 requires WAVECAR restart support, which is not implemented");
    }
    if (settings.iniwav != 0 && settings.iniwav != 1) {
        throw std::invalid_argument("run_scf_kpoints_hartree: INIWAV must be 0 or 1");
    }

    const DensityMixingConfig mixing_cfg = resolve_density_mixing_config(settings);
    if (mixing_cfg.mode != DensityMixingMode::Linear && settings.anderson_memory <= 0) {
        throw std::invalid_argument(
            "run_scf_kpoints_hartree: anderson_memory must be positive for Pulay/Broyden mixing"
        );
    }
    if (mixing_cfg.mode != DensityMixingMode::Linear && settings.anderson_regularization < 0.0) {
        throw std::invalid_argument(
            "run_scf_kpoints_hartree: anderson_regularization must be non-negative for Pulay/Broyden mixing"
        );
    }

    const std::string xc_kind = normalize_xc_label(settings.xc_functional);
    const bool xc_requested = !(
        xc_kind.empty() || xc_kind == "NONE" || xc_kind == "NOXC" || xc_kind == "NOX" || xc_kind == "HARTREE"
    );
    if (xc_requested && xc_kind.rfind("LDA", 0) != 0 && xc_kind != "PBE" && xc_kind != "PBESOL" && xc_kind != "LIBXC") {
        throw std::invalid_argument("run_scf_kpoints_hartree: unsupported xc_functional label");
    }
    if (xc_requested && !libxc_available() && (xc_kind == "PBE" || xc_kind == "PBESOL" || xc_kind == "LIBXC")) {
        throw std::runtime_error("run_scf_kpoints_hartree: GGA XC requested but Libxc is unavailable");
    }
    if (kpoints_frac.empty()) {
        throw std::invalid_argument("run_scf_kpoints_hartree: at least one k-point is required");
    }
    if (kpoints_frac.size() != kpoint_weights.size()) {
        throw std::invalid_argument("run_scf_kpoints_hartree: kpoint_weights size mismatch");
    }

    const int nx = pw.fft_size[0];
    const int ny = pw.fft_size[1];
    const int nz = pw.fft_size[2];
    const int n_grid = nx * ny * nz;
    const int n_pw = static_cast<int>(pw.gvecs.size());
    const int n_k = static_cast<int>(kpoints_frac.size());
    const double n_grid_d = static_cast<double>(n_grid);
    const double dv = pw.lattice.volume / n_grid_d;
    const double psi_norm_to_density = (n_grid_d * n_grid_d) / pw.lattice.volume;

    if (static_cast<int>(v_ext_r_ev.size()) != n_grid) {
        throw std::invalid_argument("run_scf_kpoints_hartree: v_ext_r size mismatch with FFT grid");
    }

    std::vector<double> norm_weights = normalize_kpoint_weights_checked(kpoint_weights);

    // Build per-k mappings if not provided externally
    const bool has_perk_mappings = !kpoint_pw_mappings.empty();
    std::vector<KPointPWMapping> perk_mappings;
    if (has_perk_mappings) {
        if (static_cast<int>(kpoint_pw_mappings.size()) != n_k) {
            throw std::invalid_argument(
                "run_scf_kpoints_hartree: kpoint_pw_mappings size mismatch");
        }
        perk_mappings = kpoint_pw_mappings;
    } else {
        // Default: all G-vectors active for all k-points (backward compatible)
        perk_mappings.resize(static_cast<std::size_t>(n_k));
        for (int ik = 0; ik < n_k; ++ik) {
            auto& m = perk_mappings[static_cast<std::size_t>(ik)];
            m.n_pw_k = n_pw;
            m.compact_to_super.resize(static_cast<std::size_t>(n_pw));
            m.compact_to_flat.resize(static_cast<std::size_t>(n_pw));
            for (int ig = 0; ig < n_pw; ++ig) {
                m.compact_to_super[static_cast<std::size_t>(ig)] = ig;
            }
        }
    }

    std::array<int, 3> wave_fft_size = pw.fft_size_soft;
    if (wave_fft_size[0] <= 0 || wave_fft_size[1] <= 0 || wave_fft_size[2] <= 0) {
        wave_fft_size = pw.fft_size;
    }
    const int wave_nx = wave_fft_size[0];
    const int wave_ny = wave_fft_size[1];
    const int wave_nz = wave_fft_size[2];
    const int wave_n_grid = wave_nx * wave_ny * wave_nz;
    std::vector<KPointPWMapping> wave_mappings =
        build_kpoint_pw_mappings(pw, kpoints_frac, wave_fft_size);
    if (static_cast<int>(wave_mappings.size()) != n_k) {
        throw std::runtime_error("run_scf_kpoints_hartree: wave-grid mapping size mismatch");
    }
    for (int ik = 0; ik < n_k; ++ik) {
        const auto& fine_m = perk_mappings[static_cast<std::size_t>(ik)];
        const auto& wave_m = wave_mappings[static_cast<std::size_t>(ik)];
        if (wave_m.n_pw_k != fine_m.n_pw_k
            || wave_m.compact_to_super != fine_m.compact_to_super) {
            throw std::runtime_error(
                "run_scf_kpoints_hartree: wave-grid mapping does not match active per-k basis");
        }
    }

    // Compute min n_pw_k across all k-points (used for NBANDS cap)
    int min_npw_k = n_pw;
    for (const auto& m : perk_mappings) {
        if (m.n_pw_k < min_npw_k) min_npw_k = m.n_pw_k;
    }

    if (settings.n_electrons > 2 * n_pw) {
        throw std::invalid_argument("run_scf_kpoints_hartree: n_electrons exceeds weighted closed-shell capacity");
    }

    const ParallelBandSettings parallel_settings{
        settings.total_ranks,
        settings.ncore_explicit,
        settings.kpar_explicit,
        settings.npar_explicit,
        settings.ncore,
        settings.kpar,
        settings.npar,
    };
    const NbandsSelection nbands_selection = compute_nbands_selection(
        min_npw_k,
        settings.n_electrons,
        settings.n_ions,
        settings.nbands,
        parallel_settings
    );
    const int n_bands = nbands_selection.effective;
    const bool large_iterative_problem = true;
    const bool algo_all_dense = (algo == "ALL");
    const bool algo_fast = (algo == "FAST");
    const bool algo_veryfast = (algo == "VERYFAST");
    const bool algo_normal = (algo == "NORMAL");
    const int nsim_effective = (settings.nsim > 0) ? settings.nsim : 4;
    const int band_group_stride = std::max(
        1,
        settings.total_ranks / std::max(1, settings.kpar * settings.ncore)
    );
    const int raw_block_size = std::max(1, 2 * nsim_effective);
    const int davidson_block_size = std::min(
        n_bands,
        ((raw_block_size + band_group_stride - 1) / band_group_stride) * band_group_stride
    );
    const bool davidson_global_rotation = settings.ldiag;
    const double davidson_weimin = std::max(0.0, settings.weimin);
    const int davidson_nrmm = (settings.davidson_nrmm > 0) ? settings.davidson_nrmm : 4;
    const double davidson_deper = (settings.davidson_deper > 0.0) ? settings.davidson_deper : 0.3;
    const double davidson_ebreak_ha = (settings.davidson_ebreak_ha > 0.0)
        ? settings.davidson_ebreak_ha
        : ((settings.ediff_ha > 0.0 && n_bands > 0) ? (settings.ediff_ha / static_cast<double>(n_bands) / 4.0) : 0.0);

    enum class IterativeSolverKind {
        Dense,
        Davidson,
        RmmDiis,
    };

    auto solver_kind_for_iter = [&](int scf_iter) -> IterativeSolverKind {
        (void)scf_iter;
        (void)algo_all_dense;
        (void)algo_fast;
        (void)algo_veryfast;
        (void)algo_normal;
        return IterativeSolverKind::Davidson;
    };

    const bool has_nonlocal_matrix = !h_nonlocal_by_k.empty();
    const bool has_nonlocal_op = !nonlocal_ops_by_k.empty();
    const bool has_overlap_op_static = !overlap_ops_by_k.empty();
    const bool has_paw_dynamic_ops =
        static_cast<bool>(settings.paw_build_ops_callback) || static_cast<bool>(settings.paw_augmentation_callback);
    const bool has_nonlocal = has_nonlocal_matrix || has_nonlocal_op || has_paw_dynamic_ops;
    if (has_nonlocal_matrix) {
        if (static_cast<int>(h_nonlocal_by_k.size()) != n_k) {
            throw std::invalid_argument("run_scf_kpoints_hartree: nonlocal matrix k-point size mismatch");
        }
        for (int ik = 0; ik < n_k; ++ik) {
            if (static_cast<int>(h_nonlocal_by_k[static_cast<std::size_t>(ik)].size()) != n_pw * n_pw) {
                throw std::invalid_argument("run_scf_kpoints_hartree: nonlocal matrix size mismatch");
            }
        }
    }
    if (has_nonlocal_op && static_cast<int>(nonlocal_ops_by_k.size()) != n_k) {
        throw std::invalid_argument("run_scf_kpoints_hartree: nonlocal operator k-point size mismatch");
    }
    if (has_overlap_op_static && static_cast<int>(overlap_ops_by_k.size()) != n_k) {
        throw std::invalid_argument("run_scf_kpoints_hartree: overlap operator k-point size mismatch");
    }

    std::vector<std::vector<double>> kinetic_by_k(static_cast<std::size_t>(n_k));
    for (int ik = 0; ik < n_k; ++ik) {
        const auto& mapping = perk_mappings[static_cast<std::size_t>(ik)];
        const Vec3d k_cart = matvec(pw.lattice.G, kpoints_frac[static_cast<std::size_t>(ik)]);
        std::vector<double> kin_k(static_cast<std::size_t>(mapping.n_pw_k), 0.0);
        for (int ic = 0; ic < mapping.n_pw_k; ++ic) {
            const int ig = mapping.compact_to_super[static_cast<std::size_t>(ic)];
            const Vec3d g_cart = matvec(pw.lattice.G, pw.gvecs[static_cast<std::size_t>(ig)]);
            const Vec3d gk{g_cart[0]+k_cart[0], g_cart[1]+k_cart[1], g_cart[2]+k_cart[2]};
            kin_k[static_cast<std::size_t>(ic)] = 0.5 * norm2(gk);
        }
        kinetic_by_k[static_cast<std::size_t>(ik)] = std::move(kin_k);
    }

    auto make_initial_wavefunction_guesses = [&](int spin_index) {
        std::vector<std::vector<Complex>> guesses(static_cast<std::size_t>(n_k));
        if (settings.istart != 0) {
            return guesses;
        }
        const auto seed = resolve_random_seed_triplet(settings);
        VaspDefaultRandomGenerator rng(
            seed[0] + 7919 * std::max(0, spin_index - 1),
            seed[1] + 104729 * std::max(0, spin_index - 1),
            seed[2] + 17 * std::max(0, spin_index - 1));
        for (int ik = 0; ik < n_k; ++ik) {
            const auto& mapping = perk_mappings[static_cast<std::size_t>(ik)];
            guesses[static_cast<std::size_t>(ik)] =
                build_vasp_iniwav_guess_for_kpoint(
                    settings.iniwav,
                    spin_index,
                    ik,
                    mapping.n_pw_k,
                    n_bands,
                    kinetic_by_k[static_cast<std::size_t>(ik)],
                    settings.iniwav_random_kinetic_damping,
                    &rng);
        }
        return guesses;
    };

    const auto g_to_flat = make_g_to_flat_map(pw.gvecs, nx, ny, nz);
    std::vector<int> pw_to_flat(static_cast<std::size_t>(n_pw), -1);
    for (int ig = 0; ig < n_pw; ++ig) {
        const auto it = g_to_flat.find(pw.gvecs[static_cast<std::size_t>(ig)]);
        if (it == g_to_flat.end()) {
            throw std::runtime_error("run_scf_kpoints_hartree: failed to map G vector to FFT index");
        }
        pw_to_flat[static_cast<std::size_t>(ig)] = it->second;
    }
    FFT3D fft(nx, ny, nz);

    if (!has_perk_mappings) {
        for (int ik = 0; ik < n_k; ++ik) {
            auto& m = perk_mappings[static_cast<std::size_t>(ik)];
            for (int ig = 0; ig < n_pw; ++ig) {
                m.compact_to_flat[static_cast<std::size_t>(ig)] =
                    pw_to_flat[static_cast<std::size_t>(ig)];
            }
        }
    }

    bool davidson_nonconverged_last_iter = false;
    bool rmm_nonconverged_last_iter = false;
    bool used_matfree_davidson = false;
    bool used_matfree_generalized_davidson = false;
    bool used_matfree_rmm = false;
    bool used_generalized_overlap = false;
    std::vector<std::vector<double>> last_initial_eigenvalues_by_k;
    std::vector<std::vector<double>> last_initial_residual_norms_by_k;
    std::vector<std::vector<double>> last_residual_norms_by_k;
    std::vector<double> last_eigensolver_eval_change_by_k;
    std::vector<std::vector<double>> last_eigensolver_band_eval_change_by_k;
    auto solve_kpoint_eigensystem = [&](const std::vector<double>& v_eff_r_ha,
                                        int scf_iter,
                                        int spin_index,
                                        const std::vector<NonlocalMatvecOp>& nonlocal_ops_active_by_k,
                                        const std::vector<NonlocalMatvecOp>& overlap_ops_active_by_k,
                                        std::vector<std::vector<Complex>>* eigenvector_guesses_by_k,
                                        bool eigenvector_guesses_are_s_orthonormal,
                                        const std::vector<std::vector<double>>* raw_occupation_guesses_by_k,
                                        bool* davidson_nonconverged_this_solve,
                                        bool* rmm_nonconverged_this_solve,
                                        double* generalized_residual_max_out,
                                        int* ncg_out) {
        bool dav_nonconverged_this_solve = false;
        bool rmm_nonconverged_this_solve_local = false;
        double generalized_residual_max = 0.0;
        int ncg_total = 0;
        bool used_matfree_davidson_this_solve = false;
        bool used_matfree_generalized_davidson_this_solve = false;
        bool used_matfree_rmm_this_solve = false;
        bool used_generalized_overlap_this_solve = false;
        if (!nonlocal_ops_active_by_k.empty()
            && static_cast<int>(nonlocal_ops_active_by_k.size()) != n_k) {
            throw std::invalid_argument(
                "run_scf_kpoints_hartree: active nonlocal operator k-point size mismatch");
        }
        if (!overlap_ops_active_by_k.empty()
            && static_cast<int>(overlap_ops_active_by_k.size()) != n_k) {
            throw std::invalid_argument(
                "run_scf_kpoints_hartree: active overlap operator k-point size mismatch");
        }
        std::vector<std::vector<double>> eigenvalues_by_k(static_cast<std::size_t>(n_k));
        std::vector<std::vector<double>> initial_eigenvalues_by_k(static_cast<std::size_t>(n_k));
        std::vector<std::vector<double>> initial_residual_norms_by_k(static_cast<std::size_t>(n_k));
        std::vector<std::vector<double>> residual_norms_by_k(static_cast<std::size_t>(n_k));
        std::vector<double> eigensolver_eval_change_by_k(
            static_cast<std::size_t>(n_k),
            std::numeric_limits<double>::quiet_NaN());
        std::vector<std::vector<double>> eigensolver_band_eval_change_by_k(
            static_cast<std::size_t>(n_k));
        std::vector<std::vector<Complex>> eigenvectors_by_k(static_cast<std::size_t>(n_k));
        const std::vector<double> v_eff_wave_r_ha = restrict_real_grid_to_fft_size(
            v_eff_r_ha,
            pw.fft_size,
            wave_fft_size,
            "run_scf_kpoints_hartree: wave-grid v_eff");
        const IterativeSolverKind solver_kind = solver_kind_for_iter(scf_iter);
#ifdef MaterialDFT_HAS_OPENMP
        const bool use_parallel_kpoint = (omp_get_max_threads() > 1) && (n_k > 1);
#else
        const bool use_parallel_kpoint = false;
#endif
        struct KpointSolveOutcome {
            std::vector<double> eigenvalues_ha;
            std::vector<double> initial_eigenvalues_ha;
            std::vector<double> initial_residual_norms_ha;
            std::vector<double> residual_norms_ha;
            double eigensolver_eval_change_ha = std::numeric_limits<double>::quiet_NaN();
            std::vector<double> eigensolver_band_eval_change_ha;
            std::vector<Complex> eigenvectors_col_major;
            bool davidson_nonconverged = false;
            bool rmm_nonconverged = false;
            bool used_matfree_davidson = false;
            bool used_matfree_generalized_davidson = false;
            bool used_matfree_rmm = false;
            bool used_generalized_overlap = false;
            double generalized_residual_max = 0.0;
            int n_matvec = 0;
            int ncg = 0;
        };

        auto solve_single_kpoint = [&](int ik, FFT3D& fft_thread_unused) -> KpointSolveOutcome {
            (void)fft_thread_unused;
            KpointSolveOutcome outcome;
            const auto& mapping_k = perk_mappings[static_cast<std::size_t>(ik)];
            const auto& wave_mapping_k = wave_mappings[static_cast<std::size_t>(ik)];
            const int n_pw_k = mapping_k.n_pw_k;
            const auto& pw_to_flat_k = mapping_k.compact_to_flat;
            const auto& pw_to_flat_wave_k = wave_mapping_k.compact_to_flat;
            const auto& kin_k = kinetic_by_k[static_cast<std::size_t>(ik)];
            const bool ik_has_nl_matrix = has_nonlocal_matrix;
            if (ik_has_nl_matrix && n_pw_k != n_pw) {
                throw std::invalid_argument(
                    "run_scf_kpoints_hartree: dense nonlocal matrices are incompatible "
                    "with per-k basis (use operator path instead)");
            }
            const std::vector<Complex>* h_nl_k = ik_has_nl_matrix
                ? &h_nonlocal_by_k[static_cast<std::size_t>(ik)]
                : nullptr;
            const bool ik_has_nl_op = !nonlocal_ops_active_by_k.empty();
            const NonlocalMatvecOp* nl_op_k = ik_has_nl_op
                ? &nonlocal_ops_active_by_k[static_cast<std::size_t>(ik)]
                : nullptr;
            const bool ik_has_overlap_op = !overlap_ops_active_by_k.empty();
            const NonlocalMatvecOp* ovl_op_k = ik_has_overlap_op
                ? &overlap_ops_active_by_k[static_cast<std::size_t>(ik)]
                : nullptr;
            const bool ik_use_nl_matrix = ik_has_nl_matrix && !ik_has_nl_op;

            const std::vector<Complex>* x0_guess = nullptr;
            bool x0_guess_is_orthonormal = false;
            if (solver_kind != IterativeSolverKind::Dense && eigenvector_guesses_by_k != nullptr) {
                const auto& cached_guess = (*eigenvector_guesses_by_k)[static_cast<std::size_t>(ik)];
                if (static_cast<int>(cached_guess.size()) == n_pw_k * n_bands) {
                    x0_guess = &cached_guess;
                    x0_guess_is_orthonormal = eigenvector_guesses_are_s_orthonormal;
                }
            }
            const std::vector<double>* raw_occ_guess = nullptr;
            if (solver_kind == IterativeSolverKind::Davidson && raw_occupation_guesses_by_k != nullptr) {
                const auto& cached_occ = (*raw_occupation_guesses_by_k)[static_cast<std::size_t>(ik)];
                if (static_cast<int>(cached_occ.size()) == n_bands) {
                    raw_occ_guess = &cached_occ;
                }
            }

            FFT3D fft_wave(wave_nx, wave_ny, wave_nz);
            std::vector<Complex> psi_full(static_cast<std::size_t>(wave_n_grid), Complex{0.0, 0.0});
            std::vector<Complex> psi_r(static_cast<std::size_t>(wave_n_grid), Complex{0.0, 0.0});
            std::vector<Complex> vpsi_r(static_cast<std::size_t>(wave_n_grid), Complex{0.0, 0.0});
            std::vector<Complex> vpsi_full(static_cast<std::size_t>(wave_n_grid), Complex{0.0, 0.0});

            // Formula:
            //   (H_local psi)(G) = T(G) * psi(G) + FFT[v_eff(r) * FFT^{-1}(psi(G))]
            // All local Hamiltonian terms are in Hartree here.
            // Example input: psi(G=0)=1, T(0)=0.5 Ha, v_eff(r)=0 Ha, others=0
            // Example output: (H_local psi)(G=0)=0.5
            auto apply_t_local_inplace = [&](const Complex* psi_in, Complex* h_out) {
                std::fill(psi_full.begin(), psi_full.end(), Complex{0.0, 0.0});
                for (int ig = 0; ig < n_pw_k; ++ig) {
                    const int flat_idx = pw_to_flat_wave_k[static_cast<std::size_t>(ig)];
                    psi_full[static_cast<std::size_t>(flat_idx)] = psi_in[static_cast<std::size_t>(ig)];
                }

                fft_wave.backward(psi_full.data(), psi_r.data());
                for (int ir = 0; ir < wave_n_grid; ++ir) {
                    vpsi_r[static_cast<std::size_t>(ir)] =
                        v_eff_wave_r_ha[static_cast<std::size_t>(ir)] * psi_r[static_cast<std::size_t>(ir)];
                }
                fft_wave.forward(vpsi_r.data(), vpsi_full.data());

                for (int ig = 0; ig < n_pw_k; ++ig) {
                    const int flat_idx = pw_to_flat_wave_k[static_cast<std::size_t>(ig)];
                    h_out[static_cast<std::size_t>(ig)] =
                        kin_k[static_cast<std::size_t>(ig)] * psi_in[static_cast<std::size_t>(ig)]
                        + vpsi_full[static_cast<std::size_t>(flat_idx)];
                }
            };

            std::vector<Complex> h_nl_block;
            HamiltonianOp h_op = [&](const Complex* X_in, Complex* HX_out, int npw, int nvec) {
                if (npw != n_pw_k) {
                    throw std::invalid_argument("run_scf_kpoints_hartree: HamiltonianOp n_pw mismatch");
                }
                for (int v = 0; v < nvec; ++v) {
                    const Complex* psi_v = X_in + static_cast<std::ptrdiff_t>(npw) * v;
                    Complex* h_psi_v = HX_out + static_cast<std::ptrdiff_t>(npw) * v;
                    apply_t_local_inplace(psi_v, h_psi_v);
                    if (ik_use_nl_matrix) {
                        for (int i = 0; i < npw; ++i) {
                            Complex nl_sum{0.0, 0.0};
                            for (int j = 0; j < npw; ++j) {
                                nl_sum += (*h_nl_k)[static_cast<std::size_t>(i + npw * j)]
                                    * psi_v[static_cast<std::size_t>(j)];
                            }
                            h_psi_v[static_cast<std::size_t>(i)] += nl_sum;
                        }
                    }
                }

                if (ik_has_nl_op) {
                    const std::size_t block_size = static_cast<std::size_t>(npw) * nvec;
                    if (h_nl_block.size() < block_size) {
                        h_nl_block.resize(block_size);
                    }
                    (*nl_op_k)(X_in, h_nl_block.data(), npw, nvec);
                    for (int idx = 0; idx < npw * nvec; ++idx) {
                        HX_out[static_cast<std::size_t>(idx)] += h_nl_block[static_cast<std::size_t>(idx)];
                    }
                }
            };

            auto s_op_full = [&](const Complex* X_in, Complex* SX_out, int npw, int nvec) {
                if (npw != n_pw_k) {
                    throw std::invalid_argument("run_scf_kpoints_hartree: overlap operator n_pw mismatch");
                }
                const std::size_t block_size = static_cast<std::size_t>(npw) * nvec;
                for (std::size_t idx = 0; idx < block_size; ++idx) {
                    SX_out[idx] = X_in[idx];
                }
                if (ik_has_overlap_op) {
                    std::vector<Complex> s_ovl_block(block_size, Complex{0.0, 0.0});
                    (*ovl_op_k)(X_in, s_ovl_block.data(), npw, nvec);
                    for (std::size_t idx = 0; idx < block_size; ++idx) {
                        SX_out[idx] += s_ovl_block[idx];
                    }
                }
            };

            auto rayleigh_quotients_for_vectors = [&](const std::vector<Complex>& vectors, int n_vec) {
                std::vector<double> evals(static_cast<std::size_t>(n_vec), 0.0);
                if (n_vec <= 0 || static_cast<int>(vectors.size()) != n_pw_k * n_vec) {
                    return evals;
                }
                std::vector<Complex> h_vec(static_cast<std::size_t>(n_pw_k) * n_vec, Complex{0.0, 0.0});
                std::vector<Complex> s_vec(static_cast<std::size_t>(n_pw_k) * n_vec, Complex{0.0, 0.0});
                h_op(vectors.data(), h_vec.data(), n_pw_k, n_vec);
                s_op_full(vectors.data(), s_vec.data(), n_pw_k, n_vec);
                for (int band = 0; band < n_vec; ++band) {
                    const Complex* x = vectors.data() + static_cast<std::ptrdiff_t>(band) * n_pw_k;
                    const Complex* hx = h_vec.data() + static_cast<std::ptrdiff_t>(band) * n_pw_k;
                    const Complex* sx = s_vec.data() + static_cast<std::ptrdiff_t>(band) * n_pw_k;
                    Complex num{0.0, 0.0};
                    Complex den{0.0, 0.0};
                    for (int i = 0; i < n_pw_k; ++i) {
                        num += std::conj(x[i]) * hx[i];
                        den += std::conj(x[i]) * sx[i];
                    }
                    const double denom = std::real(den);
                    evals[static_cast<std::size_t>(band)] =
                        std::abs(denom) > 1e-30 ? std::real(num) / denom : 0.0;
                }
                return evals;
            };

            auto residual_norms_for_vectors = [&](const std::vector<Complex>& vectors,
                                                  const std::vector<double>& eigenvalues) {
                const int n_vec = static_cast<int>(eigenvalues.size());
                std::vector<double> norms(static_cast<std::size_t>(n_vec), 0.0);
                if (n_vec <= 0 || static_cast<int>(vectors.size()) != n_pw_k * n_vec) {
                    return norms;
                }
                std::vector<Complex> h_vec(static_cast<std::size_t>(n_pw_k) * n_vec, Complex{0.0, 0.0});
                std::vector<Complex> s_vec(static_cast<std::size_t>(n_pw_k) * n_vec, Complex{0.0, 0.0});
                h_op(vectors.data(), h_vec.data(), n_pw_k, n_vec);
                s_op_full(vectors.data(), s_vec.data(), n_pw_k, n_vec);
                for (int band = 0; band < n_vec; ++band) {
                    double norm_sq = 0.0;
                    for (int i = 0; i < n_pw_k; ++i) {
                        const std::size_t idx = static_cast<std::size_t>(i + n_pw_k * band);
                        const Complex residual =
                            h_vec[idx] - eigenvalues[static_cast<std::size_t>(band)] * s_vec[idx];
                        norm_sq += std::norm(residual);
                    }
                    norms[static_cast<std::size_t>(band)] = std::sqrt(norm_sq);
                }
                return norms;
            };

            auto complete_outcome_metrics = [&](KpointSolveOutcome& outcome) {
                const int n_keep = static_cast<int>(outcome.eigenvalues_ha.size());
                if (x0_guess != nullptr && static_cast<int>(x0_guess->size()) == n_pw_k * n_keep) {
                    if (static_cast<int>(outcome.initial_eigenvalues_ha.size()) != n_keep) {
                        outcome.initial_eigenvalues_ha = rayleigh_quotients_for_vectors(*x0_guess, n_keep);
                    }
                    outcome.initial_residual_norms_ha =
                        residual_norms_for_vectors(*x0_guess, outcome.initial_eigenvalues_ha);
                } else if (static_cast<int>(outcome.initial_eigenvalues_ha.size()) != n_keep) {
                    outcome.initial_eigenvalues_ha.clear();
                    outcome.initial_residual_norms_ha.clear();
                }
                outcome.residual_norms_ha =
                    residual_norms_for_vectors(outcome.eigenvectors_col_major, outcome.eigenvalues_ha);
            };

            if (solver_kind == IterativeSolverKind::Davidson && ik_has_overlap_op) {
                std::vector<Complex> s_ovl_block;
                HamiltonianOp s_op = [&](const Complex* X_in, Complex* SX_out, int npw, int nvec) {
                    if (npw != n_pw_k) {
                        throw std::invalid_argument(
                            "run_scf_kpoints_hartree: overlap operator n_pw mismatch");
                    }
                    const std::size_t block_size = static_cast<std::size_t>(npw) * nvec;
                    for (std::size_t idx = 0; idx < block_size; ++idx) {
                        SX_out[idx] = X_in[idx];
                    }
                    if (s_ovl_block.size() < block_size) {
                        s_ovl_block.resize(block_size);
                    }
                    (*ovl_op_k)(X_in, s_ovl_block.data(), npw, nvec);
                    for (std::size_t idx = 0; idx < block_size; ++idx) {
                        SX_out[idx] += s_ovl_block[idx];
                    }
                };

                MatFreeDavidsonOptions dopts;
                dopts.n_bands = n_bands;
                dopts.block_size = davidson_block_size;
                dopts.max_iter = davidson_nrmm + 1;
                dopts.tol = 1e-10;
                dopts.max_subspace_factor = (n_pw_k > 2000 ? 5 : 4);
                dopts.dense_fallback_threshold = 0;
                dopts.use_fixed_block_shift = true;
                dopts.perform_global_subspace_rotation = davidson_global_rotation;
                dopts.weimin = davidson_weimin;
                dopts.use_vasp_like_stop = true;
                dopts.eigenvalue_abs_break_ha = davidson_ebreak_ha;
                dopts.eigenvalue_rel_break = davidson_deper;
                dopts.assume_initial_guess_is_orthonormal = x0_guess_is_orthonormal;
                if (raw_occ_guess != nullptr) {
                    dopts.raw_occupations = *raw_occ_guess;
                }

                auto dav_result = x0_guess != nullptr
                    ? generalized_vasp_blocked_davidson_eigensolver(
                        h_op, s_op, kin_k, n_pw_k, pw.ecut_ha, dopts, davidson_block_size, *x0_guess)
                    : generalized_vasp_blocked_davidson_eigensolver(
                        h_op, s_op, kin_k, n_pw_k, pw.ecut_ha, dopts, davidson_block_size);

                if (!dav_result.converged && dav_result.method != "dense_generalized_fallback") {
                    outcome.davidson_nonconverged = true;
                }
                if (dav_result.method != "dense_generalized_fallback") {
                    outcome.used_matfree_generalized_davidson = true;
                }
                outcome.n_matvec = dav_result.n_matvec;
                outcome.ncg = dav_result.n_eigen_minimizations;
                outcome.used_generalized_overlap = true;
                outcome.generalized_residual_max = dav_result.max_residual_norm;
                outcome.eigensolver_eval_change_ha = dav_result.weighted_eigenvalue_change_ha;
                outcome.eigensolver_band_eval_change_ha = dav_result.eigenvalue_change_by_band_ha;
                const int n_keep = static_cast<int>(dav_result.eigenvalues_ha.size());
                if (n_keep <= 0) {
                    throw std::runtime_error(
                        "run_scf_kpoints_hartree: generalized Davidson returned no eigenpairs");
                }
                if (static_cast<int>(dav_result.eigenvectors_col_major.size()) != n_pw_k * n_keep) {
                    throw std::runtime_error(
                        "run_scf_kpoints_hartree: generalized Davidson eigenvector matrix size mismatch");
                }
                outcome.eigenvalues_ha = std::move(dav_result.eigenvalues_ha);
                outcome.eigenvectors_col_major = std::move(dav_result.eigenvectors_col_major);
                if (static_cast<int>(dav_result.initial_eigenvalues_ha.size()) == n_keep) {
                    outcome.initial_eigenvalues_ha = dav_result.initial_eigenvalues_ha;
                }
                complete_outcome_metrics(outcome);
                return outcome;
            }

            if (solver_kind == IterativeSolverKind::Davidson && !ik_has_overlap_op) {
                MatFreeDavidsonOptions dopts;
                dopts.n_bands = n_bands;
                dopts.block_size = davidson_block_size;
                dopts.max_iter = davidson_nrmm;
                dopts.tol = 1e-10;
                dopts.max_subspace_factor = (n_pw_k > 2000 ? 5 : 4);
                dopts.dense_fallback_threshold = 0;
                dopts.use_fixed_block_shift = true;
                dopts.perform_global_subspace_rotation = davidson_global_rotation;
                dopts.weimin = davidson_weimin;
                dopts.use_vasp_like_stop = true;
                dopts.eigenvalue_abs_break_ha = davidson_ebreak_ha;
                dopts.eigenvalue_rel_break = davidson_deper;
                dopts.assume_initial_guess_is_orthonormal = x0_guess_is_orthonormal;
                if (raw_occ_guess != nullptr) {
                    dopts.raw_occupations = *raw_occ_guess;
                }

                auto dav_result = x0_guess != nullptr
                    ? blocked_davidson_eigensolver(h_op, kin_k, n_pw_k, pw.ecut_ha, dopts, *x0_guess)
                    : blocked_davidson_eigensolver(h_op, kin_k, n_pw_k, pw.ecut_ha, dopts);

                if (!dav_result.converged && dav_result.method != "dense_fallback") {
                    outcome.davidson_nonconverged = true;
                }
                if (dav_result.method != "dense_fallback") {
                    outcome.used_matfree_davidson = true;
                }
                outcome.n_matvec = dav_result.n_matvec;
                outcome.ncg = dav_result.n_eigen_minimizations;
                outcome.eigensolver_eval_change_ha = dav_result.weighted_eigenvalue_change_ha;
                outcome.eigensolver_band_eval_change_ha = dav_result.eigenvalue_change_by_band_ha;
                const int n_keep = static_cast<int>(dav_result.eigenvalues_ha.size());
                if (n_keep <= 0) {
                    throw std::runtime_error("run_scf_kpoints_hartree: Davidson returned no eigenpairs");
                }
                if (static_cast<int>(dav_result.eigenvectors_col_major.size()) != n_pw_k * n_keep) {
                    throw std::runtime_error("run_scf_kpoints_hartree: Davidson eigenvector matrix size mismatch");
                }
                outcome.eigenvalues_ha = std::move(dav_result.eigenvalues_ha);
                outcome.eigenvectors_col_major = std::move(dav_result.eigenvectors_col_major);
                if (static_cast<int>(dav_result.initial_eigenvalues_ha.size()) == n_keep) {
                    outcome.initial_eigenvalues_ha = dav_result.initial_eigenvalues_ha;
                }
                complete_outcome_metrics(outcome);
                return outcome;
            }

            if (solver_kind == IterativeSolverKind::RmmDiis && !ik_has_overlap_op) {
                MatFreeRmmDiisOptions ropts;
                ropts.n_bands = n_bands;
                ropts.max_iter = (n_pw_k > 2000 ? 180 : 120);
                ropts.tol = 1e-8;
                ropts.diis_history = 4;
                ropts.dense_fallback_threshold = 500;

                auto rmm_result = x0_guess != nullptr
                    ? rmm_diis_eigensolver(h_op, kin_k, n_pw_k, pw.ecut_ha, ropts, *x0_guess)
                    : rmm_diis_eigensolver(h_op, kin_k, n_pw_k, pw.ecut_ha, ropts);

                if (!rmm_result.converged && rmm_result.method != "dense_fallback") {
                    outcome.rmm_nonconverged = true;
                }
                if (rmm_result.method != "dense_fallback") {
                    outcome.used_matfree_rmm = true;
                }
                outcome.n_matvec = rmm_result.n_matvec;
                outcome.ncg = rmm_result.n_matvec;
                const int n_keep = static_cast<int>(rmm_result.eigenvalues_ha.size());
                if (n_keep <= 0) {
                    throw std::runtime_error("run_scf_kpoints_hartree: RMM-DIIS returned no eigenpairs");
                }
                if (static_cast<int>(rmm_result.eigenvectors_col_major.size()) != n_pw_k * n_keep) {
                    throw std::runtime_error("run_scf_kpoints_hartree: RMM-DIIS eigenvector matrix size mismatch");
                }
                outcome.eigenvalues_ha = std::move(rmm_result.eigenvalues_ha);
                outcome.eigenvectors_col_major = std::move(rmm_result.eigenvectors_col_major);
                complete_outcome_metrics(outcome);
                return outcome;
            }

            std::vector<Complex> h_dense(static_cast<std::size_t>(n_pw_k * n_pw_k), Complex{0.0, 0.0});
            std::vector<Complex> e_j(static_cast<std::size_t>(n_pw_k), Complex{0.0, 0.0});
            std::vector<Complex> h_col(static_cast<std::size_t>(n_pw_k), Complex{0.0, 0.0});
            std::vector<Complex> h_nl_col(static_cast<std::size_t>(n_pw_k), Complex{0.0, 0.0});
            std::vector<Complex> s_dense(static_cast<std::size_t>(n_pw_k * n_pw_k), Complex{0.0, 0.0});
            std::vector<Complex> s_ovl_col(static_cast<std::size_t>(n_pw_k), Complex{0.0, 0.0});
            for (int j = 0; j < n_pw_k; ++j) {
                std::fill(e_j.begin(), e_j.end(), Complex{0.0, 0.0});
                e_j[static_cast<std::size_t>(j)] = Complex{1.0, 0.0};
                apply_t_local_inplace(e_j.data(), h_col.data());
                if (ik_use_nl_matrix) {
                    for (int i = 0; i < n_pw_k; ++i) {
                        h_col[static_cast<std::size_t>(i)] +=
                            (*h_nl_k)[static_cast<std::size_t>(i + n_pw_k * j)];
                    }
                }
                if (ik_has_nl_op) {
                    (*nl_op_k)(e_j.data(), h_nl_col.data(), n_pw_k, 1);
                    for (int i = 0; i < n_pw_k; ++i) {
                        h_col[static_cast<std::size_t>(i)] += h_nl_col[static_cast<std::size_t>(i)];
                    }
                }
                for (int i = 0; i < n_pw_k; ++i) {
                    h_dense[static_cast<std::size_t>(i + n_pw_k * j)] = h_col[static_cast<std::size_t>(i)];
                }

                // Formula for generalized overlap:
                //   S = I + S_ovl
                // Example input: I=diag(1,1), S_ovl(0,0)=0.1
                // Example output: S(0,0)=1.1
                if (ik_has_overlap_op) {
                    (*ovl_op_k)(e_j.data(), s_ovl_col.data(), n_pw_k, 1);
                    for (int i = 0; i < n_pw_k; ++i) {
                        s_dense[static_cast<std::size_t>(i + n_pw_k * j)] =
                            ((i == j) ? Complex{1.0, 0.0} : Complex{0.0, 0.0})
                            + s_ovl_col[static_cast<std::size_t>(i)];
                    }
                } else {
                    for (int i = 0; i < n_pw_k; ++i) {
                        s_dense[static_cast<std::size_t>(i + n_pw_k * j)] =
                            (i == j) ? Complex{1.0, 0.0} : Complex{0.0, 0.0};
                    }
                }
            }

            auto eig_raw = ik_has_overlap_op
                ? diagonalize_hermitian_generalized_dense(h_dense, s_dense, n_pw_k)
                : diagonalize_hermitian_dense(h_dense, n_pw_k);

            const int n_avail = static_cast<int>(eig_raw.eigenvalues_ha.size());
            const int n_keep = std::min(n_bands, n_avail);
            if (n_keep <= 0) {
                throw std::runtime_error("run_scf_kpoints_hartree: eigensolver returned no eigenpairs");
            }

            std::vector<double> eigenvalues_k(static_cast<std::size_t>(n_keep), 0.0);
            std::vector<Complex> eigenvectors_k(
                static_cast<std::size_t>(n_pw_k * n_keep),
                Complex{0.0, 0.0}
            );
            for (int band = 0; band < n_keep; ++band) {
                eigenvalues_k[static_cast<std::size_t>(band)] =
                    eig_raw.eigenvalues_ha[static_cast<std::size_t>(band)];
                for (int ig = 0; ig < n_pw_k; ++ig) {
                    eigenvectors_k[static_cast<std::size_t>(ig + n_pw_k * band)] =
                        eig_raw.eigenvectors_col_major[static_cast<std::size_t>(ig + n_pw_k * band)];
                }
            }

            if (ik_has_overlap_op) {
                outcome.used_generalized_overlap = true;
                outcome.n_matvec = n_pw_k;
                outcome.ncg = n_pw_k;
                std::vector<Complex> eigvec_keep(
                    static_cast<std::size_t>(n_pw_k * n_keep),
                    Complex{0.0, 0.0}
                );
                for (int band = 0; band < n_keep; ++band) {
                    for (int ig = 0; ig < n_pw_k; ++ig) {
                        eigvec_keep[static_cast<std::size_t>(ig + n_pw_k * band)] =
                            eigenvectors_k[static_cast<std::size_t>(ig + n_pw_k * band)];
                    }
                }
                outcome.generalized_residual_max = max_generalized_residual_norm(
                    h_dense, s_dense, n_pw_k, eigvec_keep, eigenvalues_k);
            }
            if (!ik_has_overlap_op) {
                outcome.n_matvec = n_pw_k;
                outcome.ncg = n_pw_k;
            }

            outcome.eigenvalues_ha = std::move(eigenvalues_k);
            outcome.eigenvectors_col_major = std::move(eigenvectors_k);
            complete_outcome_metrics(outcome);
            return outcome;
        };

        auto commit_kpoint_solution = [&](int ik, KpointSolveOutcome&& outcome) {
            eigenvalues_by_k[static_cast<std::size_t>(ik)] = std::move(outcome.eigenvalues_ha);
            initial_eigenvalues_by_k[static_cast<std::size_t>(ik)] =
                std::move(outcome.initial_eigenvalues_ha);
            initial_residual_norms_by_k[static_cast<std::size_t>(ik)] =
                std::move(outcome.initial_residual_norms_ha);
            residual_norms_by_k[static_cast<std::size_t>(ik)] =
                std::move(outcome.residual_norms_ha);
            eigensolver_eval_change_by_k[static_cast<std::size_t>(ik)] =
                outcome.eigensolver_eval_change_ha;
            eigensolver_band_eval_change_by_k[static_cast<std::size_t>(ik)] =
                std::move(outcome.eigensolver_band_eval_change_ha);
            eigenvectors_by_k[static_cast<std::size_t>(ik)] = std::move(outcome.eigenvectors_col_major);
            if (eigenvector_guesses_by_k != nullptr) {
                (*eigenvector_guesses_by_k)[static_cast<std::size_t>(ik)] =
                    eigenvectors_by_k[static_cast<std::size_t>(ik)];
            }
        };

        if (!use_parallel_kpoint) {
            FFT3D& fft_thread = fft;
            for (int ik = 0; ik < n_k; ++ik) {
                auto outcome = solve_single_kpoint(ik, fft_thread);
                dav_nonconverged_this_solve = dav_nonconverged_this_solve || outcome.davidson_nonconverged;
                rmm_nonconverged_this_solve_local =
                    rmm_nonconverged_this_solve_local || outcome.rmm_nonconverged;
                used_matfree_davidson_this_solve =
                    used_matfree_davidson_this_solve || outcome.used_matfree_davidson;
                used_matfree_generalized_davidson_this_solve =
                    used_matfree_generalized_davidson_this_solve
                    || outcome.used_matfree_generalized_davidson;
                used_matfree_rmm_this_solve =
                    used_matfree_rmm_this_solve || outcome.used_matfree_rmm;
                used_generalized_overlap_this_solve =
                    used_generalized_overlap_this_solve || outcome.used_generalized_overlap;
                generalized_residual_max = std::max(generalized_residual_max, outcome.generalized_residual_max);
                ncg_total += outcome.ncg;
                commit_kpoint_solution(ik, std::move(outcome));
            }
        } else {
            std::atomic<bool> has_exception{false};
            std::exception_ptr first_exception;
#pragma omp parallel \
    reduction(|| : dav_nonconverged_this_solve, rmm_nonconverged_this_solve_local, used_matfree_davidson_this_solve, used_matfree_generalized_davidson_this_solve, used_matfree_rmm_this_solve, used_generalized_overlap_this_solve) \
    reduction(max : generalized_residual_max) \
    reduction(+ : ncg_total)
            {
                try {
                    // One FFT instance per thread, reused across that thread's k-point tasks.
                    thread_local std::unique_ptr<FFT3D> fft_thread_cache;
                    if (!fft_thread_cache
                        || fft_thread_cache->nx() != nx
                        || fft_thread_cache->ny() != ny
                        || fft_thread_cache->nz() != nz) {
                        fft_thread_cache = std::make_unique<FFT3D>(nx, ny, nz);
                    }
                    FFT3D& fft_thread = *fft_thread_cache;
#pragma omp for schedule(dynamic)
                    for (int ik = 0; ik < n_k; ++ik) {
                        if (has_exception.load(std::memory_order_relaxed)) {
                            continue;
                        }
                        try {
                            auto outcome = solve_single_kpoint(ik, fft_thread);
                            dav_nonconverged_this_solve =
                                dav_nonconverged_this_solve || outcome.davidson_nonconverged;
                            rmm_nonconverged_this_solve_local =
                                rmm_nonconverged_this_solve_local || outcome.rmm_nonconverged;
                            used_matfree_davidson_this_solve =
                                used_matfree_davidson_this_solve || outcome.used_matfree_davidson;
                            used_matfree_generalized_davidson_this_solve =
                                used_matfree_generalized_davidson_this_solve
                                || outcome.used_matfree_generalized_davidson;
                            used_matfree_rmm_this_solve =
                                used_matfree_rmm_this_solve || outcome.used_matfree_rmm;
                            used_generalized_overlap_this_solve =
                                used_generalized_overlap_this_solve || outcome.used_generalized_overlap;
                            generalized_residual_max = std::max(
                                generalized_residual_max,
                                outcome.generalized_residual_max);
                            ncg_total += outcome.ncg;
                            commit_kpoint_solution(ik, std::move(outcome));
                        } catch (...) {
                            has_exception.store(true, std::memory_order_relaxed);
#pragma omp critical
                            {
                                if (!first_exception) {
                                    first_exception = std::current_exception();
                                }
                            }
                        }
                    }
                } catch (...) {
                    has_exception.store(true, std::memory_order_relaxed);
#pragma omp critical
                    {
                        if (!first_exception) {
                            first_exception = std::current_exception();
                        }
                    }
                }
            }
            if (first_exception) {
                std::rethrow_exception(first_exception);
            }
        }
        used_matfree_davidson = used_matfree_davidson || used_matfree_davidson_this_solve;
        used_matfree_generalized_davidson =
            used_matfree_generalized_davidson || used_matfree_generalized_davidson_this_solve;
        used_matfree_rmm = used_matfree_rmm || used_matfree_rmm_this_solve;
        used_generalized_overlap = used_generalized_overlap || used_generalized_overlap_this_solve;
        if (davidson_nonconverged_this_solve != nullptr) {
            *davidson_nonconverged_this_solve = dav_nonconverged_this_solve;
        }
        if (rmm_nonconverged_this_solve != nullptr) {
            *rmm_nonconverged_this_solve = rmm_nonconverged_this_solve_local;
        }
        if (generalized_residual_max_out != nullptr) {
            *generalized_residual_max_out = generalized_residual_max;
        }
        if (ncg_out != nullptr) {
            *ncg_out = ncg_total;
        }
        // The channel wrapper consumes these via references captured in the
        // structured return below.
        last_initial_eigenvalues_by_k = std::move(initial_eigenvalues_by_k);
        last_initial_residual_norms_by_k = std::move(initial_residual_norms_by_k);
        last_residual_norms_by_k = std::move(residual_norms_by_k);
        last_eigensolver_eval_change_by_k = std::move(eigensolver_eval_change_by_k);
        last_eigensolver_band_eval_change_by_k = std::move(eigensolver_band_eval_change_by_k);
        return std::make_pair(eigenvalues_by_k, eigenvectors_by_k);
    };

    auto embed_wave_density_to_fine_grid = [&](const std::vector<double>& rho_wave_r) {
        if (static_cast<int>(rho_wave_r.size()) != wave_n_grid) {
            throw std::invalid_argument(
                "run_scf_kpoints_hartree: wave-grid density size mismatch");
        }
        if (wave_fft_size == pw.fft_size) {
            return rho_wave_r;
        }

        FFT3D fft_wave(wave_nx, wave_ny, wave_nz);
        std::vector<Complex> rho_wave_c(static_cast<std::size_t>(wave_n_grid), Complex{0.0, 0.0});
        std::vector<Complex> rho_wave_g(static_cast<std::size_t>(wave_n_grid), Complex{0.0, 0.0});
        std::vector<Complex> rho_fine_fft(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
        std::vector<Complex> rho_fine_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
        for (int i = 0; i < wave_n_grid; ++i) {
            rho_wave_c[static_cast<std::size_t>(i)] =
                Complex{rho_wave_r[static_cast<std::size_t>(i)], 0.0};
        }
        fft_wave.forward(rho_wave_c.data(), rho_wave_g.data());

        const double soft_to_fine_fft_scale =
            static_cast<double>(n_grid) / static_cast<double>(wave_n_grid);
        for (int ix = 0; ix < wave_nx; ++ix) {
            const int gx = signed_miller_from_fft_index(ix, wave_nx);
            const int fx = wrap_index(gx, nx);
            for (int iy = 0; iy < wave_ny; ++iy) {
                const int gy = signed_miller_from_fft_index(iy, wave_ny);
                const int fy = wrap_index(gy, ny);
                for (int iz = 0; iz < wave_nz; ++iz) {
                    const int gz = signed_miller_from_fft_index(iz, wave_nz);
                    const int fz = wrap_index(gz, nz);
                    const int wave_idx = flat_index_3d(ix, iy, iz, wave_ny, wave_nz);
                    const int fine_idx = flat_index_3d(fx, fy, fz, ny, nz);
                    rho_fine_fft[static_cast<std::size_t>(fine_idx)] =
                        soft_to_fine_fft_scale
                        * rho_wave_g[static_cast<std::size_t>(wave_idx)];
                }
            }
        }
        fft.backward(rho_fine_fft.data(), rho_fine_c.data());
        std::vector<double> rho_fine_r(static_cast<std::size_t>(n_grid), 0.0);
        for (int i = 0; i < n_grid; ++i) {
            rho_fine_r[static_cast<std::size_t>(i)] =
                std::real(rho_fine_c[static_cast<std::size_t>(i)]);
        }
        return rho_fine_r;
    };

    auto density_from_states = [&](const std::vector<std::vector<Complex>>& eigenvectors_by_k,
                                   const std::vector<std::vector<double>>& occupations_by_k) {
        std::vector<double> rho_wave_new(static_cast<std::size_t>(wave_n_grid), 0.0);
        const double wave_n_grid_d = static_cast<double>(wave_n_grid);
        const double psi_norm_to_wave_density =
            (wave_n_grid_d * wave_n_grid_d) / pw.lattice.volume;
#ifdef MaterialDFT_HAS_OPENMP
        const bool use_parallel_density = (omp_get_max_threads() > 1) && (n_k > 1);
#else
        const bool use_parallel_density = false;
#endif
        auto accumulate_kpoint_density = [&](int ik,
                                             FFT3D& fft_thread,
                                             std::vector<double>& rho_accum,
                                             std::vector<Complex>& psi_full,
                                             std::vector<Complex>& psi_r) {
            const auto& mapping_k = wave_mappings[static_cast<std::size_t>(ik)];
            const int n_pw_k = mapping_k.n_pw_k;
            const auto& pw_to_flat_k = mapping_k.compact_to_flat;
            const int n_bands_k = static_cast<int>(occupations_by_k[static_cast<std::size_t>(ik)].size());
            if (n_bands_k <= 0) {
                throw std::invalid_argument("run_scf_kpoints_hartree: at least one band is required for density");
            }
            if (static_cast<int>(eigenvectors_by_k[static_cast<std::size_t>(ik)].size()) != n_pw_k * n_bands_k) {
                throw std::invalid_argument("run_scf_kpoints_hartree: eigenvector matrix size mismatch for density");
            }
            for (int band = 0; band < n_bands_k; ++band) {
                const double occ = occupations_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(band)];
                if (occ == 0.0) {
                    continue;
                }
                std::fill(psi_full.begin(), psi_full.end(), Complex{0.0, 0.0});
                for (int ig = 0; ig < n_pw_k; ++ig) {
                    const int flat_idx = pw_to_flat_k[static_cast<std::size_t>(ig)];
                    psi_full[static_cast<std::size_t>(flat_idx)] =
                        eigenvectors_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(ig + n_pw_k * band)];
                }
                fft_thread.backward(psi_full.data(), psi_r.data());
                for (int i = 0; i < wave_n_grid; ++i) {
                    rho_accum[static_cast<std::size_t>(i)] +=
                        occ * psi_norm_to_wave_density * std::norm(psi_r[static_cast<std::size_t>(i)]);
                }
            }
        };

        if (!use_parallel_density) {
            FFT3D fft_wave(wave_nx, wave_ny, wave_nz);
            std::vector<Complex> psi_full(static_cast<std::size_t>(wave_n_grid), Complex{0.0, 0.0});
            std::vector<Complex> psi_r(static_cast<std::size_t>(wave_n_grid), Complex{0.0, 0.0});
            for (int ik = 0; ik < n_k; ++ik) {
                accumulate_kpoint_density(ik, fft_wave, rho_wave_new, psi_full, psi_r);
            }
            return embed_wave_density_to_fine_grid(rho_wave_new);
        }

        std::atomic<bool> has_exception{false};
        std::exception_ptr first_exception;
#pragma omp parallel
        {
            try {
                std::vector<double> rho_local(static_cast<std::size_t>(wave_n_grid), 0.0);
                std::vector<Complex> psi_full(static_cast<std::size_t>(wave_n_grid), Complex{0.0, 0.0});
                std::vector<Complex> psi_r(static_cast<std::size_t>(wave_n_grid), Complex{0.0, 0.0});
                thread_local std::unique_ptr<FFT3D> fft_thread_cache;
                if (!fft_thread_cache
                    || fft_thread_cache->nx() != wave_nx
                    || fft_thread_cache->ny() != wave_ny
                    || fft_thread_cache->nz() != wave_nz) {
                    fft_thread_cache = std::make_unique<FFT3D>(wave_nx, wave_ny, wave_nz);
                }
                FFT3D& fft_thread = *fft_thread_cache;
#pragma omp for schedule(dynamic)
                for (int ik = 0; ik < n_k; ++ik) {
                    if (has_exception.load(std::memory_order_relaxed)) {
                        continue;
                    }
                    try {
                        accumulate_kpoint_density(ik, fft_thread, rho_local, psi_full, psi_r);
                    } catch (...) {
                        has_exception.store(true, std::memory_order_relaxed);
#pragma omp critical
                        {
                            if (!first_exception) {
                                first_exception = std::current_exception();
                            }
                        }
                    }
                }
#pragma omp critical
                {
                    for (int i = 0; i < wave_n_grid; ++i) {
                        rho_wave_new[static_cast<std::size_t>(i)] += rho_local[static_cast<std::size_t>(i)];
                    }
                }
            } catch (...) {
                has_exception.store(true, std::memory_order_relaxed);
#pragma omp critical
                {
                    if (!first_exception) {
                        first_exception = std::current_exception();
                    }
                }
            }
        }
        if (first_exception) {
            std::rethrow_exception(first_exception);
        }
        return embed_wave_density_to_fine_grid(rho_wave_new);
    };

    const bool overlap_fallback_enabled =
        std::isfinite(settings.paw_overlap_residual_fallback_threshold)
        && settings.paw_overlap_residual_fallback_threshold > 0.0;

    auto solve_channel_with_overlap_fallback = [&](
        const std::vector<double>& v_eff_channel_r_ha,
        int scf_iter,
        int spin_index,
        const std::vector<NonlocalMatvecOp>& active_nonlocal_ops,
        const std::vector<NonlocalMatvecOp>& active_overlap_ops,
        std::vector<std::vector<Complex>>* eigenvector_guesses_by_k,
        bool eigenvector_guesses_are_s_orthonormal,
        const std::vector<std::vector<double>>* raw_occupation_guesses_by_k
    ) -> ChannelSolveWithOverlapFallbackResult {
        ChannelSolveWithOverlapFallbackResult out;
        auto [eigenvalues_by_k, eigenvectors_by_k] = solve_kpoint_eigensystem(
            v_eff_channel_r_ha,
            scf_iter,
            spin_index,
            active_nonlocal_ops,
            active_overlap_ops,
            eigenvector_guesses_by_k,
            eigenvector_guesses_are_s_orthonormal,
            raw_occupation_guesses_by_k,
            &out.davidson_nonconverged,
            &out.rmm_nonconverged,
            &out.generalized_residual_final,
            &out.ncg
        );
        out.eigenvalues_by_k = std::move(eigenvalues_by_k);
        out.initial_eigenvalues_by_k = last_initial_eigenvalues_by_k;
        out.initial_residual_norms_by_k = last_initial_residual_norms_by_k;
        out.residual_norms_by_k = last_residual_norms_by_k;
        out.eigensolver_eval_change_by_k_ha = last_eigensolver_eval_change_by_k;
        out.eigensolver_band_eval_change_by_k_ha = last_eigensolver_band_eval_change_by_k;
        out.eigenvectors_by_k = std::move(eigenvectors_by_k);
        out.generalized_residual_raw = out.generalized_residual_final;
        if (overlap_fallback_enabled
            && !active_overlap_ops.empty()
            && out.generalized_residual_raw > settings.paw_overlap_residual_fallback_threshold) {
            std::vector<NonlocalMatvecOp> no_overlap_ops;
            bool davidson_nonconverged_fallback = false;
            bool rmm_nonconverged_fallback = false;
            double generalized_residual_fallback = 0.0;
            int ncg_fallback = 0;
            auto [eigenvalues_fallback_by_k, eigenvectors_fallback_by_k] = solve_kpoint_eigensystem(
                v_eff_channel_r_ha,
                scf_iter,
                spin_index,
                active_nonlocal_ops,
                no_overlap_ops,
                eigenvector_guesses_by_k,
                eigenvector_guesses_are_s_orthonormal,
                raw_occupation_guesses_by_k,
                &davidson_nonconverged_fallback,
                &rmm_nonconverged_fallback,
                &generalized_residual_fallback,
                &ncg_fallback
            );
            out.eigenvalues_by_k = std::move(eigenvalues_fallback_by_k);
            out.initial_eigenvalues_by_k = last_initial_eigenvalues_by_k;
            out.initial_residual_norms_by_k = last_initial_residual_norms_by_k;
            out.residual_norms_by_k = last_residual_norms_by_k;
            out.eigensolver_eval_change_by_k_ha = last_eigensolver_eval_change_by_k;
            out.eigensolver_band_eval_change_by_k_ha = last_eigensolver_band_eval_change_by_k;
            out.eigenvectors_by_k = std::move(eigenvectors_fallback_by_k);
            out.davidson_nonconverged = out.davidson_nonconverged || davidson_nonconverged_fallback;
            out.rmm_nonconverged = out.rmm_nonconverged || rmm_nonconverged_fallback;
            out.generalized_residual_final = generalized_residual_fallback;
            out.ncg += ncg_fallback;
            out.overlap_fallback_triggered = true;
        }
        return out;
    };

    auto enforce_physical_density = [&](std::vector<double>& rho, double target_electrons) {
        double integral = 0.0;
        for (double value : rho) {
            if (!std::isfinite(value)) {
                const double uniform = target_electrons / pw.lattice.volume;
                std::fill(rho.begin(), rho.end(), uniform);
                return;
            }
            integral += value * dv;
        }
        if (!(integral > 1e-14)) {
            const double uniform = target_electrons / pw.lattice.volume;
            std::fill(rho.begin(), rho.end(), uniform);
            return;
        }
        const double delta = (target_electrons - integral) / pw.lattice.volume;
        for (double& value : rho) {
            value += delta;
        }
    };

    ScfResult result;
    result.mixing_scheme = mixing_cfg.scheme_label;
    result.anderson_steps = 0;
    result.imix = mixing_cfg.imix_effective;
    result.amix = mixing_cfg.amix;
    result.bmix_ang_inv = mixing_cfg.bmix_ang_inv;
    result.kerker_enabled = mixing_cfg.kerker_enabled;
    result.nelmdl = settings.nelmdl;
    result.nelmin = settings.nelmin;
    result.nelmdl_delay_steps_requested = nelmdl_delay_steps_requested(settings);
    result.xc_used = xc_requested;
    result.xc_functional = xc_requested ? xc_kind : "none";
    result.kpoint_weights_norm = norm_weights;
    result.n_bands = n_bands;
    result.nbands_vasp_base = nbands_selection.vasp_base;
    result.nbands_parallel_adjusted = nbands_selection.parallel_adjusted;
    result.nbands_parallel_divisor = nbands_selection.parallel_divisor;
    result.nbands_input = settings.nbands;
    result.nbands_capacity_capped = nbands_selection.capacity_capped;
    result.nbands_additional = nbands_selection.additional;
    auto refresh_eigensolver_label = [&]() {
        if (used_matfree_generalized_davidson) {
            result.eigensolver = "davidson_generalized_matfree";
        } else if (rmm_nonconverged_last_iter) {
            result.eigensolver = "dense_lapack_rmm_fallback";
        } else if (davidson_nonconverged_last_iter) {
            result.eigensolver = "dense_lapack_davidson_fallback";
        } else if (used_matfree_rmm) {
            result.eigensolver = "rmm_diis_matfree";
        } else if (used_matfree_davidson) {
            result.eigensolver = "davidson_matfree";
        } else if (used_generalized_overlap) {
            result.eigensolver = "dense_generalized_overlap";
        } else if (large_iterative_problem && !algo_all_dense && (algo_normal || algo_fast)) {
            result.eigensolver = "davidson";
        } else if (large_iterative_problem && !algo_all_dense && algo_veryfast) {
            result.eigensolver = "rmm_diis";
        } else {
            result.eigensolver = "dense_lapack";
        }
    };
    refresh_eigensolver_label();

    // Density symmetrization: build permutation table once.  In PAW mode this
    // symmetrizes the smooth density; one-center PAW matrices are symmetrized
    // separately in the augmentation callback before PAW terms are assembled.
    const bool symmetrize_density = !settings.density_symmetry_ops.empty();
    DensitySymmetryTable density_sym_table;
    if (symmetrize_density) {
        density_sym_table = build_density_symmetry_table(
            settings.density_symmetry_ops, nx, ny, nz);
    }
    result.density_symmetrization_requested = static_cast<int>(settings.density_symmetry_ops.size());
    result.density_symmetrization_applied = density_sym_table.n_ops;
    result.density_symmetrization_skipped = density_sym_table.n_skipped;

    if (settings.ispin == 1) {
        const bool paw_build_ops_active = static_cast<bool>(settings.paw_build_ops_callback);
        std::vector<double> rho_r(static_cast<std::size_t>(n_grid), static_cast<double>(settings.n_electrons) / pw.lattice.volume);
        std::vector<double> rho_aug_r(static_cast<std::size_t>(n_grid), 0.0);
        double rho_aug_integral = 0.0;
        double current_paw_onsite_total_ha = 0.0;
        double current_paw_onsite_kin_ha = 0.0;
        double current_paw_onsite_hartree_ha = 0.0;
        double current_paw_onsite_xc_ha = 0.0;
        if (!settings.initial_rho_r.empty()) {
            if (static_cast<int>(settings.initial_rho_r.size()) != n_grid) {
                throw std::invalid_argument(
                    "run_scf_kpoints_hartree: initial_rho_r size mismatch with FFT grid");
            }
            rho_r = settings.initial_rho_r;
        }
        if (!settings.initial_paw_rho_aug_r.empty()) {
            if (static_cast<int>(settings.initial_paw_rho_aug_r.size()) != n_grid) {
                throw std::invalid_argument(
                    "run_scf_kpoints_hartree: initial_paw_rho_aug_r size mismatch with FFT grid");
            }
            rho_aug_r = settings.initial_paw_rho_aug_r;
            rho_aug_integral = settings.initial_paw_rho_aug_integral;
            current_paw_onsite_total_ha = settings.initial_paw_onsite_total_ha;
            current_paw_onsite_kin_ha = settings.initial_paw_onsite_kin_ha;
            current_paw_onsite_hartree_ha = settings.initial_paw_onsite_hartree_ha;
            current_paw_onsite_xc_ha = settings.initial_paw_onsite_xc_ha;
            result.paw_rho_aug_integral = rho_aug_integral;
            result.paw_rho_aug_abs_max = settings.initial_paw_rho_aug_abs_max;
            result.paw_rho_matrix_abs_max = settings.initial_paw_rho_matrix_abs_max;
            result.paw_onsite_energy_ha = current_paw_onsite_total_ha;
            result.paw_onsite_kinetic_ha = current_paw_onsite_kin_ha;
            result.paw_onsite_hartree_ha = current_paw_onsite_hartree_ha;
            result.paw_onsite_xc_ha = current_paw_onsite_xc_ha;
        }
        double initial_tilde_electrons = static_cast<double>(settings.n_electrons);
        if (!settings.initial_paw_rho_aug_r.empty()
            && std::isfinite(rho_aug_integral)) {
            const double candidate = initial_tilde_electrons - rho_aug_integral;
            if (candidate > 1e-12) {
                initial_tilde_electrons = candidate;
            }
        }
        enforce_physical_density(rho_r, initial_tilde_electrons);
        if (symmetrize_density && density_sym_table.n_ops > 1) {
            symmetrize_density_inplace(rho_r, density_sym_table);
        }
        std::vector<double> residual_total_r(static_cast<std::size_t>(n_grid), 0.0);
        std::vector<std::vector<Complex>> davidson_guess_by_k =
            make_initial_wavefunction_guesses(1);
        bool davidson_guess_by_k_s_orthonormal = false;
        std::vector<std::vector<double>> davidson_raw_occupations_by_k(static_cast<std::size_t>(n_k));
        std::vector<std::vector<double>> previous_occupations_by_k;
        std::unique_ptr<PulayMixer> pulay_mixer;
        std::unique_ptr<Broyden2Mixer> broyden2_mixer;
        if (mixing_cfg.mode == DensityMixingMode::Pulay) {
            pulay_mixer = std::make_unique<PulayMixer>(
                mixing_cfg.amix,
                settings.anderson_memory,
                settings.anderson_regularization
            );
        } else if (mixing_cfg.mode == DensityMixingMode::Broyden2) {
            broyden2_mixer = std::make_unique<Broyden2Mixer>(
                mixing_cfg.amix,
                settings.anderson_memory,
                settings.anderson_regularization
            );
        }
        double beta_dynamic = mixing_cfg.amix;
        double prev_residual_inf = std::numeric_limits<double>::infinity();
        double prev_free_energy_ha = std::numeric_limits<double>::quiet_NaN();
        double prev_vasp_like_free_energy_ha = std::numeric_limits<double>::quiet_NaN();
        double prev_oszicar_free_energy_ha = std::numeric_limits<double>::quiet_NaN();
        bool have_nelmdl_fixed_hamiltonian = false;
        std::vector<double> nelmdl_fixed_v_eff_r_ev;
        std::vector<double> nelmdl_fixed_v_eff_r_ha;
        std::vector<double> nelmdl_fixed_v_h_r_ev;
        std::vector<double> nelmdl_fixed_v_xc_r_ev;
        std::vector<double> nelmdl_fixed_v_smooth_electro_r;
        std::vector<NonlocalMatvecOp> nelmdl_fixed_nonlocal_ops;
        std::vector<NonlocalMatvecOp> nelmdl_fixed_overlap_ops;
        double nelmdl_fixed_dij_update_abs_max = 0.0;
        double nelmdl_fixed_dij_symmetry_max_abs = 0.0;
        double nelmdl_fixed_paw_dc_left_ha = 0.0;
        double nelmdl_fixed_paw_dc_right_ha = 0.0;

        // If skip_scf is true, compute V_H from initial density (same as first SCF iteration)
        // and return without running the SCF loop.
        if (settings.skip_scf) {
            const auto rho_total_in = total_density_from_tilde_and_aug_grid(rho_r, rho_aug_r);
            const auto v_h_r = hartree_potential_r_from_density(pw, rho_total_in);
            double vh_rho_ev = 0.0;
            for (int i = 0; i < n_grid; ++i) {
                vh_rho_ev += v_h_r[static_cast<std::size_t>(i)]
                    * rho_total_in[static_cast<std::size_t>(i)] * dv;
            }
            result.converged = true;
            result.stop_reason = "skip_scf";
            result.iterations = 0;
            result.residual_inf = 0.0;
            result.rho_r = rho_r;
            result.rho_tilde_r = rho_r;
            result.rho_aug_r = rho_aug_r;
            result.fermi_level_ha = 0.0;
            result.e_total_ha = 0.0;
            result.e_free_ha = 0.0;
            result.e_kin_ha = 0.0;
            result.e_ext_ha = 0.0;
            result.e_hartree_ha = 0.5 * vh_rho_ev / HA_TO_EV;
            result.e_xc_ha = 0.0;
            result.e_nl_ha = 0.0;
            result.e_vh_rho_ha = vh_rho_ev / HA_TO_EV;
            refresh_eigensolver_label();
            return result;
        }

        maybe_initialize_incremental_oszicar();
        const auto scf_wall_start = std::chrono::steady_clock::now();
        const auto scf_wall_time_exceeded = [&]() {
            if (!(settings.wall_time_limit_sec > 0.0)) {
                return false;
            }
            const double elapsed_sec = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - scf_wall_start).count();
            return elapsed_sec >= settings.wall_time_limit_sec;
        };
        for (int iter = 1; iter <= settings.max_iter; ++iter) {
            if (iter > 1 && scf_wall_time_exceeded()) {
                result.converged = false;
                result.stop_reason = "timeout";
                refresh_eigensolver_label();
                return result;
            }
            const bool nelmdl_delay_step = iter <= result.nelmdl_delay_steps_requested;
            const bool density_update_delayed =
                iter < result.nelmdl_delay_steps_requested;
            const auto rho_total_in = total_density_from_tilde_and_aug_grid(rho_r, rho_aug_r);
            std::vector<double> v_eff_r_ev;
            std::vector<double> v_eff_r_ha;
            std::vector<double> v_h_r_ev;
            std::vector<double> v_xc_r_ev;
            std::vector<double> v_smooth_electro_r;
            std::vector<NonlocalMatvecOp> active_nonlocal_ops;
            std::vector<NonlocalMatvecOp> active_overlap_ops;
            double dij_update_abs_max_iter = 0.0;
            double dij_symmetry_max_abs_iter = 0.0;
            double paw_dc_left_iter_ha = 0.0;
            double paw_dc_right_iter_ha = 0.0;
            bool potential_rebuilt_this_iter = true;
            if (nelmdl_delay_step && have_nelmdl_fixed_hamiltonian) {
                potential_rebuilt_this_iter = false;
                v_eff_r_ev = nelmdl_fixed_v_eff_r_ev;
                v_eff_r_ha = nelmdl_fixed_v_eff_r_ha;
                v_h_r_ev = nelmdl_fixed_v_h_r_ev;
                v_xc_r_ev = nelmdl_fixed_v_xc_r_ev;
                v_smooth_electro_r = nelmdl_fixed_v_smooth_electro_r;
                active_nonlocal_ops = nelmdl_fixed_nonlocal_ops;
                active_overlap_ops = nelmdl_fixed_overlap_ops;
                dij_update_abs_max_iter = nelmdl_fixed_dij_update_abs_max;
                dij_symmetry_max_abs_iter = nelmdl_fixed_dij_symmetry_max_abs;
                paw_dc_left_iter_ha = nelmdl_fixed_paw_dc_left_ha;
                paw_dc_right_iter_ha = nelmdl_fixed_paw_dc_right_ha;
                if (paw_build_ops_active) {
                    result.paw_onsite_hamiltonian_update_history_abs_max.push_back(dij_update_abs_max_iter);
                }
            } else {
                v_h_r_ev = hartree_potential_r_from_density(pw, rho_total_in);
                const auto rho_xc_in = add_core_density_for_xc(rho_total_in, settings.rho_core_r);
                const auto xc = evaluate_xc_unpolarized(pw, rho_xc_in, xc_kind);
                if (xc.v_xc_ha.size() != static_cast<std::size_t>(n_grid)) {
                    throw std::runtime_error("run_scf_kpoints_hartree: unexpected XC output size");
                }
                result.xc_functional = xc.functional_name;

                v_xc_r_ev = convert_potential_ha_to_ev(xc.v_xc_ha);
                const auto potential_fields = build_unpolarized_potentials(v_ext_r_ev, v_h_r_ev, v_xc_r_ev);
                v_eff_r_ev = potential_fields.v_eff_r;
                v_eff_r_ha = convert_potential_ev_to_ha(v_eff_r_ev);
                v_smooth_electro_r = potential_fields.v_smooth_electro_r;

                active_nonlocal_ops = nonlocal_ops_by_k;
                active_overlap_ops = overlap_ops_by_k;
                if (paw_build_ops_active) {
                    settings.paw_build_ops_callback(
                        v_eff_r_ev,
                        iter,
                        &active_nonlocal_ops,
                        &active_overlap_ops,
                        &dij_update_abs_max_iter,
                        &dij_symmetry_max_abs_iter,
                        &paw_dc_left_iter_ha,
                        &paw_dc_right_iter_ha
                    );
                    result.paw_onsite_hamiltonian_update_history_abs_max.push_back(dij_update_abs_max_iter);
                }
                if (nelmdl_delay_step) {
                    have_nelmdl_fixed_hamiltonian = true;
                    nelmdl_fixed_v_eff_r_ev = v_eff_r_ev;
                    nelmdl_fixed_v_eff_r_ha = v_eff_r_ha;
                    nelmdl_fixed_v_h_r_ev = v_h_r_ev;
                    nelmdl_fixed_v_xc_r_ev = v_xc_r_ev;
                    nelmdl_fixed_v_smooth_electro_r = v_smooth_electro_r;
                    nelmdl_fixed_nonlocal_ops = active_nonlocal_ops;
                    nelmdl_fixed_overlap_ops = active_overlap_ops;
                    nelmdl_fixed_dij_update_abs_max = dij_update_abs_max_iter;
                    nelmdl_fixed_dij_symmetry_max_abs = dij_symmetry_max_abs_iter;
                    nelmdl_fixed_paw_dc_left_ha = paw_dc_left_iter_ha;
                    nelmdl_fixed_paw_dc_right_ha = paw_dc_right_iter_ha;
                }
            }
            result.potential_history_scf_steps.push_back(iter);
            result.potential_history_rebuilt.push_back(
                potential_rebuilt_this_iter ? 1 : 0);
            result.v_eff_r_history_ev.push_back(v_eff_r_ev);
            result.v_eff_wave_r_history_ev.push_back(convert_potential_ha_to_ev(
                restrict_real_grid_to_fft_size(
                    v_eff_r_ha,
                    pw.fft_size,
                    wave_fft_size,
                    "run_scf_kpoints_hartree: wave-grid v_eff history")));
            result.v_h_r_history_ev.push_back(v_h_r_ev);
            result.v_xc_r_history_ev.push_back(v_xc_r_ev);
            result.rho_total_input_history.push_back(rho_total_in);
            result.v_eff_r = v_eff_r_ev;
            result.paw_onsite_hamiltonian_update_abs_max = std::max(result.paw_onsite_hamiltonian_update_abs_max, dij_update_abs_max_iter);
            result.paw_onsite_hamiltonian_symmetry_max_abs = std::max(result.paw_onsite_hamiltonian_symmetry_max_abs, dij_symmetry_max_abs_iter);
            auto channel_solve = solve_channel_with_overlap_fallback(
                v_eff_r_ha,
                iter,
                1,
                active_nonlocal_ops,
                active_overlap_ops,
                &davidson_guess_by_k,
                davidson_guess_by_k_s_orthonormal,
                &davidson_raw_occupations_by_k
            );
            davidson_guess_by_k_s_orthonormal =
                active_overlap_ops.empty() || !channel_solve.overlap_fallback_triggered;
            apply_channel_solve_metrics_to_result(
                iter,
                channel_solve,
                nullptr,
                &result,
                &davidson_nonconverged_last_iter,
                &rmm_nonconverged_last_iter
            );
            auto eigenvalues_by_k = std::move(channel_solve.eigenvalues_by_k);
            auto eigenvectors_by_k = std::move(channel_solve.eigenvectors_by_k);
            const auto occ_result = occupations_kpoints(
                eigenvalues_by_k,
                norm_weights,
                static_cast<double>(settings.n_electrons),
                settings.smearing_sigma_ha,
                settings.ismear,
                2.0,
                settings.occupation_kpoint_grid,
                settings.occupation_full_to_reduced_kpoint
            );
            const auto& occupations_by_k = occ_result.occupations_by_k;
            const auto& raw_occupations_by_k = occ_result.raw_occupations_by_k;

            result.eigenvalues_ha = eigenvalues_by_k[0];
            result.occupations = occupations_by_k[0];
            result.eigenvalues_by_k_ha = eigenvalues_by_k;
            result.occupations_by_k = occupations_by_k;
            result.raw_occupations_by_k = raw_occupations_by_k;
            if (settings.dump_celtot_iter) {
                result.eigenvalues_history_by_k_ha.push_back(eigenvalues_by_k);
                result.raw_occupations_history_by_k.push_back(raw_occupations_by_k);
            }
            result.eigenvectors_by_k_col_major = eigenvectors_by_k;
            result.fermi_level_ha = occ_result.fermi_level_ha;
            result.e_entropy_ha = occ_result.entropy_ha;
            davidson_raw_occupations_by_k = raw_occupations_by_k;

            std::vector<double> rho_tilde_new;
            std::vector<double> rho_aug_new;
            double rho_aug_integral_new = rho_aug_integral;
            double rho_aug_abs_max_new = 0.0;
            double projector_overlap_abs_max_new = 0.0;
            double rho_matrix_abs_max_new = 0.0;
            double paw_onsite_total_new = 0.0;
            double paw_onsite_kin_new = 0.0;
            double paw_onsite_hartree_new = 0.0;
            double paw_onsite_xc_new = 0.0;
            double paw_onsite_rho_matrix_delta_norm_new = 0.0;
            std::vector<double> rho_total_new;
            double residual_inf = 0.0;
            if (density_update_delayed) {
                rho_tilde_new = rho_r;
                rho_aug_new = rho_aug_r;
                rho_total_new = rho_total_in;
                rho_aug_abs_max_new = result.paw_rho_aug_abs_max;
                rho_matrix_abs_max_new = result.paw_rho_matrix_abs_max;
                paw_onsite_total_new = current_paw_onsite_total_ha;
                paw_onsite_kin_new = current_paw_onsite_kin_ha;
                paw_onsite_hartree_new = current_paw_onsite_hartree_ha;
                paw_onsite_xc_new = current_paw_onsite_xc_ha;
                std::fill(residual_total_r.begin(), residual_total_r.end(), 0.0);
            } else {
                rho_tilde_new = density_from_states(eigenvectors_by_k, occupations_by_k);
                if (symmetrize_density && density_sym_table.n_ops > 1) {
                    symmetrize_density_inplace(rho_tilde_new, density_sym_table);
                }
                auto paw_aug = compute_single_channel_paw_augmentation(
                    pw,
                    settings.paw_augmentation_callback,
                    eigenvectors_by_k,
                    occupations_by_k,
                    v_smooth_electro_r
                );
                rho_aug_new = std::move(paw_aug.rho_aug_r);
                rho_aug_integral_new = paw_aug.rho_aug_integral;
                rho_aug_abs_max_new = paw_aug.rho_aug_abs_max;
                projector_overlap_abs_max_new = paw_aug.projector_overlap_abs_max;
                rho_matrix_abs_max_new = paw_aug.rho_matrix_abs_max;
                paw_onsite_total_new = paw_aug.onsite_total_ha;
                paw_onsite_kin_new = paw_aug.onsite_kin_ha;
                paw_onsite_hartree_new = paw_aug.onsite_hartree_ha;
                paw_onsite_xc_new = paw_aug.onsite_xc_ha;
                paw_onsite_rho_matrix_delta_norm_new = paw_aug.onsite_rho_matrix_delta_norm;
                residual_inf = compute_unpolarized_density_residual(
                    rho_tilde_new,
                    rho_aug_new,
                    rho_total_in,
                    &rho_total_new,
                    &residual_total_r
                );
            }

            const auto energy = compute_energy_components_kpoints(
                pw,
                kinetic_by_k,
                eigenvalues_by_k,
                v_ext_r_ev,
                rho_total_in,
                occupations_by_k,
                eigenvectors_by_k,
                xc_kind,
                h_nonlocal_by_k,
                has_nonlocal,
                settings.xc_potential_zero_mean_by_density,
                settings.rho_core_r
            );
            write_energy_components_to_result(energy, occ_result.entropy_ha, &result);
            result.magnetization = 0.0;
            const double e_vxc_unshifted_ha =
                result.e_vxc_rho_ha
                + result.e_band_xc_shift_ha * result.e_band_occupied_electron_sum;
            const double vasp_like_free_energy_ha =
                result.e_band_raw_ha
                + (result.e_hartree_ha - result.e_vh_rho_ha)
                + (result.e_xc_ha - e_vxc_unshifted_ha)
                + paw_dc_left_iter_ha
                + paw_dc_right_iter_ha
                - result.e_entropy_ha;
            const double oszicar_total_no_entropy_iter_ha = oszicar_total_no_entropy_ha(
                pw,
                settings,
                rho_total_in,
                result.e_band_raw_ha,
                result.e_hartree_ha,
                result.e_vh_rho_ha,
                result.e_xc_ha,
                result.e_vxc_rho_ha,
                result.e_band_xc_shift_ha,
                result.e_band_occupied_electron_sum,
                paw_dc_left_iter_ha,
                paw_dc_right_iter_ha);
            const double oszicar_free_energy_iter_ha =
                oszicar_total_no_entropy_iter_ha - result.e_entropy_ha;
            const double delta_e_ha = std::isfinite(prev_vasp_like_free_energy_ha)
                ? std::abs(vasp_like_free_energy_ha - prev_vasp_like_free_energy_ha)
                : std::numeric_limits<double>::infinity();
            const double oszicar_d_e_ha = std::isfinite(prev_oszicar_free_energy_ha)
                ? oszicar_free_energy_iter_ha - prev_oszicar_free_energy_ha
                : oszicar_free_energy_iter_ha;
            const double ebands_delta_fallback_ha = result.e_band_raw_history_ha.empty()
                ? result.e_band_raw_ha
                : result.e_band_raw_ha - result.e_band_raw_history_ha.back();
            std::vector<std::vector<double>> old_occupations_for_eval_change = previous_occupations_by_k;
            if (old_occupations_for_eval_change.empty()) {
                old_occupations_for_eval_change = occupations_by_k;
            }
            const double oszicar_d_eps_weighted_ha = signed_weighted_eigenvalue_change(
                channel_solve.initial_eigenvalues_by_k,
                eigenvalues_by_k,
                old_occupations_for_eval_change,
                ebands_delta_fallback_ha);
            const double oszicar_d_eps_band_weighted_ha = weighted_band_eigensolver_change(
                channel_solve.eigensolver_band_eval_change_by_k_ha,
                raw_occupations_by_k,
                norm_weights,
                2.0,
                oszicar_d_eps_weighted_ha);
            const double oszicar_d_eps_ha = weighted_kpoint_eigensolver_change(
                channel_solve.eigensolver_eval_change_by_k_ha,
                norm_weights,
                2.0,
                oszicar_d_eps_band_weighted_ha);
            const double oszicar_d_eps_prev_occ_candidate_ha = signed_weighted_eigenvalue_change(
                channel_solve.initial_eigenvalues_by_k,
                eigenvalues_by_k,
                old_occupations_for_eval_change,
                ebands_delta_fallback_ha);
            const double oszicar_d_eps_abs_candidate_ha = abs_weighted_eigenvalue_change(
                channel_solve.initial_eigenvalues_by_k,
                eigenvalues_by_k,
                occupations_by_k,
                std::abs(ebands_delta_fallback_ha));
            const double oszicar_wave_rms_ha = weighted_wave_residual_rms(
                channel_solve.initial_residual_norms_by_k.empty()
                    ? channel_solve.residual_norms_by_k
                    : channel_solve.initial_residual_norms_by_k,
                old_occupations_for_eval_change,
                n_bands);
            const bool oszicar_has_density_rms = !density_update_delayed;
            const double oszicar_density_grid_rms = oszicar_has_density_rms
                ? real_space_density_l2_norm(residual_total_r, dv)
                : 0.0;
            const double oszicar_density_rms = oszicar_has_density_rms
                ? std::sqrt(oszicar_density_grid_rms * oszicar_density_grid_rms
                    + paw_onsite_rho_matrix_delta_norm_new * paw_onsite_rho_matrix_delta_norm_new)
                : 0.0;
            const auto convergence = resolve_electronic_convergence(
                std::abs(oszicar_d_e_ha),
                std::abs(oszicar_d_eps_ha),
                residual_inf,
                iter,
                density_update_delayed,
                mixing_cfg.imix_effective,
                settings,
                has_nonlocal,
                energy);

            result.iterations = iter;
            result.residual_inf = residual_inf;
            result.delta_e_ha = delta_e_ha;
            result.energy_converged = convergence.energy_converged;
            result.density_converged = convergence.density_converged;
            result.rho_energy_r = rho_total_in;
            result.rho_r = rho_total_new;
            result.rho_tilde_r = rho_tilde_new;
            result.rho_aug_r = rho_aug_new;
            if (!result.rho_aug_r.empty()) {
                rho_aug_integral_new = integrate_real_space_density(result.rho_aug_r, dv);
            }
            if (!density_update_delayed) {
                result.rho_density_rebuilt_r = rho_total_new;
                result.rho_total_rebuilt_history.push_back(rho_total_new);
                result.rho_tilde_rebuilt_history.push_back(rho_tilde_new);
                result.rho_aug_rebuilt_history.push_back(rho_aug_new);
            } else {
                result.rho_total_rebuilt_history.emplace_back();
                result.rho_tilde_rebuilt_history.emplace_back();
                result.rho_aug_rebuilt_history.emplace_back();
            }
            result.paw_rho_aug_integral = rho_aug_integral_new;
            result.paw_rho_aug_abs_max = rho_aug_abs_max_new;
            result.paw_projector_overlap_abs_max = std::max(
                result.paw_projector_overlap_abs_max, projector_overlap_abs_max_new);
            result.paw_rho_matrix_abs_max = std::max(
                result.paw_rho_matrix_abs_max, rho_matrix_abs_max_new);
            const auto overlap_metrics = compute_overlap_norm_metrics(
                active_overlap_ops,
                eigenvectors_by_k,
                occupations_by_k,
                n_pw
            );
            write_overlap_metrics_to_result(overlap_metrics, &result);
            result.paw_onsite_energy_ha = paw_onsite_total_new;
            result.paw_onsite_kinetic_ha = paw_onsite_kin_new;
            result.paw_onsite_hartree_ha = paw_onsite_hartree_new;
            result.paw_onsite_xc_ha = paw_onsite_xc_new;
            result.paw_rho_aug_integral_history.push_back(rho_aug_integral_new);
            result.paw_onsite_energy_history_ha.push_back(paw_onsite_total_new);
            result.free_energy_history_ha.push_back(result.e_free_ha);
            result.e_band_raw_history_ha.push_back(result.e_band_raw_ha);
            result.entropy_history_ha.push_back(result.e_entropy_ha);
            result.e_hartree_history_ha.push_back(result.e_hartree_ha);
            result.e_vh_rho_history_ha.push_back(result.e_vh_rho_ha);
            result.e_xc_history_ha.push_back(result.e_xc_ha);
            result.e_vxc_rho_history_ha.push_back(result.e_vxc_rho_ha);
            result.e_band_xc_shift_history_ha.push_back(result.e_band_xc_shift_ha);
            result.e_band_occupied_electron_sum_history.push_back(result.e_band_occupied_electron_sum);
            result.delta_e_history_ha.push_back(delta_e_ha);
            result.residual_history_inf.push_back(residual_inf);
            result.oszicar_eval_change_history_ha.push_back(oszicar_d_eps_ha);
            result.oszicar_eval_change_prev_occ_candidate_history_ha.push_back(
                oszicar_d_eps_prev_occ_candidate_ha);
            result.oszicar_eval_change_abs_candidate_history_ha.push_back(
                oszicar_d_eps_abs_candidate_ha);
            result.oszicar_wave_rms_history_ha.push_back(oszicar_wave_rms_ha);
            result.oszicar_has_density_rms_history.push_back(oszicar_has_density_rms ? 1 : 0);
            result.oszicar_density_rms_history.push_back(oszicar_density_rms);
            result.convergence_eval_change_abs_history_ha.push_back(std::abs(oszicar_d_eps_ha));
            result.convergence_ediff_met_history.push_back(convergence.ediff_met ? 1 : 0);
            result.convergence_mixing_gate_history.push_back(convergence.mixing_gate_open ? 1 : 0);
            result.convergence_nelmdl_gate_history.push_back(convergence.nelmdl_gate_open ? 1 : 0);
            result.convergence_nelmin_gate_history.push_back(convergence.nelmin_gate_open ? 1 : 0);
            result.convergence_nelm_gate_history.push_back(convergence.nelm_gate_hit ? 1 : 0);
            result.convergence_abort_without_conv_history.push_back(convergence.abort_without_conv ? 1 : 0);
            result.ncg_history.push_back(channel_solve.ncg);
            if (nelmdl_delay_step && !density_update_delayed) {
                result.nelmdl_delay_steps_performed += 1;
            }
            maybe_append_incremental_oszicar_iteration(
                iter,
                oszicar_free_energy_iter_ha * HA_TO_EV,
                oszicar_d_e_ha * HA_TO_EV,
                oszicar_d_eps_ha * HA_TO_EV,
                channel_solve.ncg,
                oszicar_wave_rms_ha * HA_TO_EV,
                oszicar_has_density_rms,
                oszicar_density_rms);
            if (const char* conv_debug_path = std::getenv("MaterialDFT_CONV_DEBUG_PATH");
                conv_debug_path != nullptr && conv_debug_path[0] != '\0') {
                std::ofstream conv_debug(conv_debug_path, std::ios::out | std::ios::app);
                conv_debug
                    << iter
                    << " dE_ev=" << std::setprecision(17) << std::abs(oszicar_d_e_ha) * HA_TO_EV
                    << " deps_ev=" << std::setprecision(17) << std::abs(oszicar_d_eps_ha) * HA_TO_EV
                    << " ediff_ev=" << std::setprecision(17) << settings.ediff_ha * HA_TO_EV
                    << " ediff_met=" << (convergence.ediff_met ? 1 : 0)
                    << " candidate=" << ((convergence.energy_converged || convergence.density_converged) ? 1 : 0)
                    << " mixing_gate=" << (convergence.mixing_gate_open ? 1 : 0)
                    << " nelmdl_gate=" << (convergence.nelmdl_gate_open ? 1 : 0)
                    << " nelmin_gate=" << (convergence.nelmin_gate_open ? 1 : 0)
                    << " converged_now=" << (convergence.converged_now ? 1 : 0)
                    << " density_delayed=" << (density_update_delayed ? 1 : 0)
                    << " imix=" << mixing_cfg.imix_effective
                    << " nelmdl=" << settings.nelmdl
                    << " e_nl_mismatch_ha=" << std::setprecision(17) << energy.e_nl_mismatch_ha
                    << " sigma_ha=" << std::setprecision(17) << settings.smearing_sigma_ha
                    << "\n";
            }

            if (convergence.converged_now) {
                result.converged = true;
                result.stop_reason = convergence.stop_reason;
                refresh_eigensolver_label();
                return result;
            }
            if (scf_wall_time_exceeded()) {
                result.converged = false;
                result.stop_reason = "timeout";
                refresh_eigensolver_label();
                return result;
            }

            if (density_update_delayed) {
                result.rho_total_mixed_history.emplace_back();
                result.nelmdl_delay_steps_performed += 1;
                prev_free_energy_ha = result.e_free_ha;
                prev_vasp_like_free_energy_ha = vasp_like_free_energy_ha;
                prev_oszicar_free_energy_ha = oszicar_free_energy_iter_ha;
                previous_occupations_by_k = occupations_by_k;
                continue;
            }

            result.rho_density_input_snapshot_r = rho_total_in;
            result.rho_density_residual_r = residual_total_r;
            auto rho_total_mixed = rho_total_in;
            const auto residual_preconditioned = maybe_kerker_precondition_residual(
                pw,
                fft,
                residual_total_r,
                mixing_cfg
            );
            result.rho_density_residual_preconditioned_r = residual_preconditioned;
            bool used_paw_side_channel = false;
            const double paw_one_center_alpha =
                mixing_cfg.imix_effective == 0 ? 1.0 : mixing_cfg.amix;
            result.anderson_steps += mix_density_with_optional_paw_side_channel(
                mixing_cfg.mode,
                pulay_mixer.get(),
                broyden2_mixer.get(),
                settings.paw_one_center_mix_pack_callback,
                settings.paw_one_center_mix_apply_callback,
                settings.paw_density_pair_mixing,
                settings.paw_one_center_mix_metric,
                &rho_total_mixed,
                &rho_aug_new,
                residual_preconditioned,
                paw_one_center_alpha,
                &beta_dynamic,
                residual_inf,
                prev_residual_inf,
                mixing_cfg.amix,
                mixing_cfg.adaptive_linear_mixing,
                &used_paw_side_channel
            );
            // In PAW augmentation mode, CHTOT and RHOLM are a paired mixed
            // state.  Do not run a grid-only post-mix RHOSYM on that pair.
            const bool suppress_mixed_density_symmetry_for_paw_pair =
                settings.paw_density_pair_mixing
                && (used_paw_side_channel
                    || static_cast<bool>(settings.paw_one_center_mix_callback));
            const bool symmetrize_mixed_density =
                !suppress_mixed_density_symmetry_for_paw_pair;
            if (symmetrize_mixed_density
                && symmetrize_density && density_sym_table.n_ops > 1) {
                symmetrize_density_inplace(rho_total_mixed, density_sym_table);
                result.density_mixed_symmetrization_applied =
                    std::max(result.density_mixed_symmetrization_applied,
                             density_sym_table.n_ops);
            }
            rho_aug_r = rho_aug_new;
            rho_aug_integral = rho_aug_integral_new;
            if (!used_paw_side_channel && settings.paw_one_center_mix_callback) {
                settings.paw_one_center_mix_callback(paw_one_center_alpha, &rho_aug_r);
                rho_aug_integral = 0.0;
                for (double value : rho_aug_r) {
                    rho_aug_integral += value * dv;
                }
            } else if (used_paw_side_channel) {
                rho_aug_integral = 0.0;
                for (double value : rho_aug_r) {
                    rho_aug_integral += value * dv;
                }
            }
            if (rho_total_mixed.size() != rho_aug_r.size()) {
                throw std::runtime_error("run_scf_kpoints_hartree: mixed total/augmentation size mismatch");
            }
            rho_r.assign(rho_total_mixed.size(), 0.0);
            for (std::size_t i = 0; i < rho_total_mixed.size(); ++i) {
                rho_r[i] = rho_total_mixed[i] - rho_aug_r[i];
            }
            // The mixer operates on total density.  The PAW split into pseudo
            // and augmentation channels is only a representation detail here;
            // clipping or renormalizing the pseudo channel after the split
            // would change the already mixed total density.
            result.rho_density_mixed_r = total_density_from_tilde_and_aug_grid(rho_r, rho_aug_r);
            result.rho_total_mixed_history.push_back(result.rho_density_mixed_r);
            prev_residual_inf = residual_inf;
            prev_free_energy_ha = result.e_free_ha;
            prev_vasp_like_free_energy_ha = vasp_like_free_energy_ha;
            prev_oszicar_free_energy_ha = oszicar_free_energy_iter_ha;
            current_paw_onsite_total_ha = paw_onsite_total_new;
            current_paw_onsite_kin_ha = paw_onsite_kin_new;
            current_paw_onsite_hartree_ha = paw_onsite_hartree_new;
            current_paw_onsite_xc_ha = paw_onsite_xc_new;
            previous_occupations_by_k = occupations_by_k;
        }

        result.converged = false;
        result.stop_reason = "nelm_reached_unconverged";
        result.rho_tilde_r = rho_r;
        result.rho_aug_r = rho_aug_r;
        result.rho_r = total_density_from_tilde_and_aug_grid(rho_r, rho_aug_r);
        result.paw_rho_aug_integral = rho_aug_integral;
        refresh_eigensolver_label();
        return result;
    }

    // ISPIN = 2 path.
    const double n_total = static_cast<double>(settings.n_electrons);
    std::vector<double> rho_aug_r(static_cast<std::size_t>(n_grid), 0.0);
    double rho_aug_integral = 0.0;
    double current_paw_onsite_total_ha = 0.0;
    double current_paw_onsite_kin_ha = 0.0;
    double current_paw_onsite_hartree_ha = 0.0;
    double current_paw_onsite_xc_ha = 0.0;
    if (!settings.initial_paw_rho_aug_r.empty()) {
        if (static_cast<int>(settings.initial_paw_rho_aug_r.size()) != n_grid) {
            throw std::invalid_argument(
                "run_scf_kpoints_hartree: initial_paw_rho_aug_r size mismatch with FFT grid");
        }
        rho_aug_r = settings.initial_paw_rho_aug_r;
        rho_aug_integral = settings.initial_paw_rho_aug_integral;
        current_paw_onsite_total_ha = settings.initial_paw_onsite_total_ha;
        current_paw_onsite_kin_ha = settings.initial_paw_onsite_kin_ha;
        current_paw_onsite_hartree_ha = settings.initial_paw_onsite_hartree_ha;
        current_paw_onsite_xc_ha = settings.initial_paw_onsite_xc_ha;
        result.paw_rho_aug_integral = rho_aug_integral;
        result.paw_rho_aug_abs_max = settings.initial_paw_rho_aug_abs_max;
        result.paw_rho_matrix_abs_max = settings.initial_paw_rho_matrix_abs_max;
        result.paw_onsite_energy_ha = current_paw_onsite_total_ha;
        result.paw_onsite_kinetic_ha = current_paw_onsite_kin_ha;
        result.paw_onsite_hartree_ha = current_paw_onsite_hartree_ha;
        result.paw_onsite_xc_ha = current_paw_onsite_xc_ha;
    }
    double n_tilde_total = n_total;
    if (!settings.initial_paw_rho_aug_r.empty()
        && std::isfinite(rho_aug_integral)) {
        const double candidate = n_total - rho_aug_integral;
        if (candidate > 1e-12) {
            n_tilde_total = candidate;
        }
    }
    const double mag_init_clamped =
        std::max(-n_tilde_total, std::min(n_tilde_total, settings.initial_magnetization));
    double n_up_target = spin_up_target_from_total_and_magnetization(n_tilde_total, mag_init_clamped);
    double n_dn_target = spin_dn_target_from_total_and_up(n_tilde_total, n_up_target);
    std::vector<double> rho_up_r(static_cast<std::size_t>(n_grid), n_up_target / pw.lattice.volume);
    std::vector<double> rho_dn_r(static_cast<std::size_t>(n_grid), n_dn_target / pw.lattice.volume);
    if (!settings.initial_rho_up_r.empty() || !settings.initial_rho_dn_r.empty()) {
        if (settings.initial_rho_up_r.empty() || settings.initial_rho_dn_r.empty()) {
            throw std::invalid_argument(
                "run_scf_kpoints_hartree: initial_rho_up_r and initial_rho_dn_r must both be provided for spin warm-start");
        }
        if (static_cast<int>(settings.initial_rho_up_r.size()) != n_grid
            || static_cast<int>(settings.initial_rho_dn_r.size()) != n_grid) {
            throw std::invalid_argument(
                "run_scf_kpoints_hartree: initial spin-density size mismatch with FFT grid");
        }
        rho_up_r = settings.initial_rho_up_r;
        rho_dn_r = settings.initial_rho_dn_r;
    } else if (!settings.initial_rho_r.empty()) {
        if (static_cast<int>(settings.initial_rho_r.size()) != n_grid) {
            throw std::invalid_argument(
                "run_scf_kpoints_hartree: initial_rho_r size mismatch with FFT grid");
        }
        const double up_ratio = spin_channel_ratio_from_target(n_up_target, n_tilde_total);
        const double dn_ratio = spin_channel_ratio_from_target(n_dn_target, n_tilde_total);
        for (int i = 0; i < n_grid; ++i) {
            const double rho = settings.initial_rho_r[static_cast<std::size_t>(i)];
            rho_up_r[static_cast<std::size_t>(i)] = spin_channel_density_from_total(up_ratio, rho);
            rho_dn_r[static_cast<std::size_t>(i)] = spin_channel_density_from_total(dn_ratio, rho);
        }
    }
    enforce_physical_density(rho_up_r, n_up_target);
    enforce_physical_density(rho_dn_r, n_dn_target);
    if (symmetrize_density && density_sym_table.n_ops > 1) {
        symmetrize_density_inplace(rho_up_r, density_sym_table);
        symmetrize_density_inplace(rho_dn_r, density_sym_table);
    }
    if (settings.skip_scf) {
        result.converged = true;
        result.stop_reason = "skip_scf";
        result.iterations = 0;
        result.residual_inf = 0.0;
        result.rho_up_r = rho_up_r;
        result.rho_dn_r = rho_dn_r;
        result.rho_tilde_r = spin_tilde_density_sum(rho_up_r, rho_dn_r);
        result.rho_aug_r = rho_aug_r;
        result.rho_r = total_density_from_tilde_and_aug_grid(result.rho_tilde_r, result.rho_aug_r);
        const auto v_h_r_skip2 = hartree_potential_r_from_density(pw, result.rho_r);
        double vh_rho_ev = 0.0;
        for (int i = 0; i < n_grid; ++i) {
            vh_rho_ev += v_h_r_skip2[static_cast<std::size_t>(i)]
                * result.rho_r[static_cast<std::size_t>(i)] * dv;
        }
        result.paw_rho_aug_integral = rho_aug_integral;
        result.magnetization = spin_magnetization_from_densities(rho_up_r, rho_dn_r, dv);
        result.fermi_level_ha = 0.0;
        result.e_total_ha = 0.0;
        result.e_free_ha = 0.0;
        result.e_kin_ha = 0.0;
        result.e_ext_ha = 0.0;
        result.e_hartree_ha = 0.5 * vh_rho_ev / HA_TO_EV;
        result.e_xc_ha = 0.0;
        result.e_nl_ha = 0.0;
        result.e_vh_rho_ha = vh_rho_ev / HA_TO_EV;
        refresh_eigensolver_label();
        return result;
    }
    std::vector<double> residual_up_r(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> residual_dn_r(static_cast<std::size_t>(n_grid), 0.0);
    std::vector<double> residual_total_r(static_cast<std::size_t>(n_grid), 0.0);
    const bool paw_build_ops_active = static_cast<bool>(settings.paw_build_ops_callback);
    std::vector<std::vector<Complex>> davidson_guess_up_by_k =
        make_initial_wavefunction_guesses(1);
    std::vector<std::vector<Complex>> davidson_guess_dn_by_k =
        make_initial_wavefunction_guesses(2);
    bool davidson_guess_up_by_k_s_orthonormal = false;
    bool davidson_guess_dn_by_k_s_orthonormal = false;
    std::vector<std::vector<double>> davidson_raw_occupations_up_by_k(static_cast<std::size_t>(n_k));
    std::vector<std::vector<double>> davidson_raw_occupations_dn_by_k(static_cast<std::size_t>(n_k));
    std::unique_ptr<PulayMixer> pulay_up_mixer;
    std::unique_ptr<PulayMixer> pulay_dn_mixer;
    std::unique_ptr<Broyden2Mixer> broyden2_up_mixer;
    std::unique_ptr<Broyden2Mixer> broyden2_dn_mixer;
    if (mixing_cfg.mode == DensityMixingMode::Pulay) {
        pulay_up_mixer = std::make_unique<PulayMixer>(
            mixing_cfg.amix,
            settings.anderson_memory,
            settings.anderson_regularization
        );
        pulay_dn_mixer = std::make_unique<PulayMixer>(
            mixing_cfg.amix,
            settings.anderson_memory,
            settings.anderson_regularization
        );
    } else if (mixing_cfg.mode == DensityMixingMode::Broyden2) {
        broyden2_up_mixer = std::make_unique<Broyden2Mixer>(
            mixing_cfg.amix,
            settings.anderson_memory,
            settings.anderson_regularization
        );
        broyden2_dn_mixer = std::make_unique<Broyden2Mixer>(
            mixing_cfg.amix,
            settings.anderson_memory,
            settings.anderson_regularization
        );
    }
    double beta_dynamic = mixing_cfg.amix;
    double prev_residual_inf = std::numeric_limits<double>::infinity();
    double prev_free_energy_ha = std::numeric_limits<double>::quiet_NaN();
    double prev_oszicar_free_energy_ha = std::numeric_limits<double>::quiet_NaN();
    bool have_nelmdl_fixed_hamiltonian = false;
    std::vector<double> nelmdl_fixed_v_eff_up_ev;
    std::vector<double> nelmdl_fixed_v_eff_dn_ev;
    std::vector<double> nelmdl_fixed_v_eff_avg_ev;
    std::vector<double> nelmdl_fixed_v_eff_up_ha;
    std::vector<double> nelmdl_fixed_v_eff_dn_ha;
    std::vector<double> nelmdl_fixed_v_smooth_electro_r;
    std::vector<NonlocalMatvecOp> nelmdl_fixed_nonlocal_ops;
    std::vector<NonlocalMatvecOp> nelmdl_fixed_overlap_ops;
    double nelmdl_fixed_dij_update_abs_max = 0.0;
    double nelmdl_fixed_dij_symmetry_max_abs = 0.0;

    // Pre-compute half core density for spin-polarized PCC
    std::vector<double> rho_core_half_r;
    if (!settings.rho_core_r.empty()) {
        rho_core_half_r.resize(settings.rho_core_r.size());
        for (std::size_t i = 0; i < rho_core_half_r.size(); ++i) {
            rho_core_half_r[i] = 0.5 * settings.rho_core_r[i];
        }
    }

    maybe_initialize_incremental_oszicar();
    const auto scf_wall_start = std::chrono::steady_clock::now();
    const auto scf_wall_time_exceeded = [&]() {
        if (!(settings.wall_time_limit_sec > 0.0)) {
            return false;
        }
        const double elapsed_sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - scf_wall_start).count();
        return elapsed_sec >= settings.wall_time_limit_sec;
    };
    for (int iter = 1; iter <= settings.max_iter; ++iter) {
        if (iter > 1 && scf_wall_time_exceeded()) {
            result.converged = false;
            result.stop_reason = "timeout";
            refresh_eigensolver_label();
            return result;
        }
        const bool nelmdl_delay_step = iter <= result.nelmdl_delay_steps_requested;
        const auto spin_density_fields = build_spin_effective_densities(rho_up_r, rho_dn_r, rho_aug_r);
        const auto& rho_total = spin_density_fields.rho_total_r;
        const auto& rho_up_eff = spin_density_fields.rho_up_effective_r;
        const auto& rho_dn_eff = spin_density_fields.rho_dn_effective_r;
        std::vector<double> v_eff_up_ev;
        std::vector<double> v_eff_dn_ev;
        std::vector<double> v_eff_avg_ev;
        std::vector<double> v_eff_up_ha;
        std::vector<double> v_eff_dn_ha;
        std::vector<double> v_smooth_electro_r;
        std::vector<NonlocalMatvecOp> active_nonlocal_ops;
        std::vector<NonlocalMatvecOp> active_overlap_ops;
        double dij_update_abs_max_iter = 0.0;
        double dij_symmetry_max_abs_iter = 0.0;
        if (nelmdl_delay_step && have_nelmdl_fixed_hamiltonian) {
            v_eff_up_ev = nelmdl_fixed_v_eff_up_ev;
            v_eff_dn_ev = nelmdl_fixed_v_eff_dn_ev;
            v_eff_avg_ev = nelmdl_fixed_v_eff_avg_ev;
            v_eff_up_ha = nelmdl_fixed_v_eff_up_ha;
            v_eff_dn_ha = nelmdl_fixed_v_eff_dn_ha;
            v_smooth_electro_r = nelmdl_fixed_v_smooth_electro_r;
            active_nonlocal_ops = nelmdl_fixed_nonlocal_ops;
            active_overlap_ops = nelmdl_fixed_overlap_ops;
            dij_update_abs_max_iter = nelmdl_fixed_dij_update_abs_max;
            dij_symmetry_max_abs_iter = nelmdl_fixed_dij_symmetry_max_abs;
            if (paw_build_ops_active) {
                result.paw_onsite_hamiltonian_update_history_abs_max.push_back(dij_update_abs_max_iter);
            }
        } else {
            const auto v_h_r = hartree_potential_r_from_density(pw, rho_total);
            const auto rho_up_xc = add_core_density_for_xc(rho_up_eff, rho_core_half_r);
            const auto rho_dn_xc = add_core_density_for_xc(rho_dn_eff, rho_core_half_r);
            const auto xc = evaluate_xc_spin_polarized(pw, rho_up_xc, rho_dn_xc, xc_kind);
            result.xc_functional = xc.functional_name;

            const auto v_xc_up_r_ev = convert_potential_ha_to_ev(xc.v_xc_up_ha);
            const auto v_xc_dn_r_ev = convert_potential_ha_to_ev(xc.v_xc_dn_ha);
            const auto spin_potentials = build_spin_potentials(v_ext_r_ev, v_h_r, v_xc_up_r_ev, v_xc_dn_r_ev);
            v_eff_up_ev = spin_potentials.v_eff_up_r;
            v_eff_dn_ev = spin_potentials.v_eff_dn_r;
            v_eff_avg_ev = spin_potentials.v_eff_avg_r;
            v_eff_up_ha = convert_potential_ev_to_ha(v_eff_up_ev);
            v_eff_dn_ha = convert_potential_ev_to_ha(v_eff_dn_ev);
            v_smooth_electro_r = spin_potentials.v_smooth_electro_r;

            active_nonlocal_ops = nonlocal_ops_by_k;
            active_overlap_ops = overlap_ops_by_k;
            if (paw_build_ops_active) {
                settings.paw_build_ops_callback(
                    v_eff_avg_ev,
                    iter,
                    &active_nonlocal_ops,
                    &active_overlap_ops,
                    &dij_update_abs_max_iter,
                    &dij_symmetry_max_abs_iter,
                    nullptr,
                    nullptr
                );
                result.paw_onsite_hamiltonian_update_history_abs_max.push_back(dij_update_abs_max_iter);
            }
            if (nelmdl_delay_step) {
                have_nelmdl_fixed_hamiltonian = true;
                nelmdl_fixed_v_eff_up_ev = v_eff_up_ev;
                nelmdl_fixed_v_eff_dn_ev = v_eff_dn_ev;
                nelmdl_fixed_v_eff_avg_ev = v_eff_avg_ev;
                nelmdl_fixed_v_eff_up_ha = v_eff_up_ha;
                nelmdl_fixed_v_eff_dn_ha = v_eff_dn_ha;
                nelmdl_fixed_v_smooth_electro_r = v_smooth_electro_r;
                nelmdl_fixed_nonlocal_ops = active_nonlocal_ops;
                nelmdl_fixed_overlap_ops = active_overlap_ops;
                nelmdl_fixed_dij_update_abs_max = dij_update_abs_max_iter;
                nelmdl_fixed_dij_symmetry_max_abs = dij_symmetry_max_abs_iter;
            }
        }
        result.v_eff_r = v_eff_avg_ev;
        result.paw_onsite_hamiltonian_update_abs_max = std::max(result.paw_onsite_hamiltonian_update_abs_max, dij_update_abs_max_iter);
        result.paw_onsite_hamiltonian_symmetry_max_abs = std::max(result.paw_onsite_hamiltonian_symmetry_max_abs, dij_symmetry_max_abs_iter);
        auto channel_solve_up = solve_channel_with_overlap_fallback(
            v_eff_up_ha,
            iter,
            1,
            active_nonlocal_ops,
            active_overlap_ops,
            &davidson_guess_up_by_k,
            davidson_guess_up_by_k_s_orthonormal,
            &davidson_raw_occupations_up_by_k
        );
        auto channel_solve_dn = solve_channel_with_overlap_fallback(
            v_eff_dn_ha,
            iter,
            2,
            active_nonlocal_ops,
            active_overlap_ops,
            &davidson_guess_dn_by_k,
            davidson_guess_dn_by_k_s_orthonormal,
            &davidson_raw_occupations_dn_by_k
        );
        davidson_guess_up_by_k_s_orthonormal =
            active_overlap_ops.empty() || !channel_solve_up.overlap_fallback_triggered;
        davidson_guess_dn_by_k_s_orthonormal =
            active_overlap_ops.empty() || !channel_solve_dn.overlap_fallback_triggered;
        apply_channel_solve_metrics_to_result(
            iter,
            channel_solve_up,
            &channel_solve_dn,
            &result,
            &davidson_nonconverged_last_iter,
            &rmm_nonconverged_last_iter
        );
        auto eigenvalues_up_by_k = std::move(channel_solve_up.eigenvalues_by_k);
        auto eigenvectors_up_by_k = std::move(channel_solve_up.eigenvectors_by_k);
        auto eigenvalues_dn_by_k = std::move(channel_solve_dn.eigenvalues_by_k);
        auto eigenvectors_dn_by_k = std::move(channel_solve_dn.eigenvectors_by_k);

        auto [combined_evals, combined_weights] = pack_spin_eigenvalues_and_weights_for_occupation(
            eigenvalues_up_by_k,
            eigenvalues_dn_by_k,
            norm_weights
        );
        const auto occ_combined = occupations_kpoints(
            combined_evals,
            combined_weights,
            n_total,
            settings.smearing_sigma_ha,
            settings.ismear,
            1.0
        );
        const auto spin_occupations = unpack_spin_occupations_from_combined(occ_combined.occupations_by_k, n_k);
        const auto spin_raw_occupations =
            unpack_spin_occupations_from_combined(occ_combined.raw_occupations_by_k, n_k);
        const auto& occupations_up_by_k = spin_occupations.occupations_up_by_k;
        const auto& occupations_dn_by_k = spin_occupations.occupations_dn_by_k;
        const auto& raw_occupations_up_by_k = spin_raw_occupations.occupations_up_by_k;
        const auto& raw_occupations_dn_by_k = spin_raw_occupations.occupations_dn_by_k;
        davidson_raw_occupations_up_by_k = raw_occupations_up_by_k;
        davidson_raw_occupations_dn_by_k = raw_occupations_dn_by_k;
        if (settings.dump_celtot_iter) {
            result.eigenvalues_history_by_k_up_ha.push_back(eigenvalues_up_by_k);
            result.eigenvalues_history_by_k_dn_ha.push_back(eigenvalues_dn_by_k);
            result.raw_occupations_history_by_k_up.push_back(raw_occupations_up_by_k);
            result.raw_occupations_history_by_k_dn.push_back(raw_occupations_dn_by_k);
        }

        std::vector<double> rho_up_tilde_new;
        std::vector<double> rho_dn_tilde_new;
        std::vector<double> rho_aug_new;
        double rho_aug_integral_new = rho_aug_integral;
        double rho_aug_abs_max_new = 0.0;
        double projector_overlap_abs_max_new = 0.0;
        double rho_matrix_abs_max_new = 0.0;
        double paw_onsite_total_new = 0.0;
        double paw_onsite_kin_new = 0.0;
        double paw_onsite_hartree_new = 0.0;
        double paw_onsite_xc_new = 0.0;
        std::vector<double> rho_up_new;
        std::vector<double> rho_dn_new;
        std::vector<double> rho_total_new;
        double residual_inf = 0.0;
        if (nelmdl_delay_step) {
            rho_up_tilde_new = rho_up_r;
            rho_dn_tilde_new = rho_dn_r;
            rho_aug_new = rho_aug_r;
            rho_up_new = rho_up_r;
            rho_dn_new = rho_dn_r;
            rho_total_new = rho_total;
            rho_aug_abs_max_new = result.paw_rho_aug_abs_max;
            rho_matrix_abs_max_new = result.paw_rho_matrix_abs_max;
            paw_onsite_total_new = current_paw_onsite_total_ha;
            paw_onsite_kin_new = current_paw_onsite_kin_ha;
            paw_onsite_hartree_new = current_paw_onsite_hartree_ha;
            paw_onsite_xc_new = current_paw_onsite_xc_ha;
            // Populate PAW one-center occupancy caches during NELMDL without feeding rho_aug back.
            const auto paw_seed = compute_spin_paw_augmentation(
                pw,
                settings.paw_augmentation_callback,
                eigenvectors_up_by_k,
                occupations_up_by_k,
                eigenvectors_dn_by_k,
                occupations_dn_by_k,
                v_smooth_electro_r
            );
            projector_overlap_abs_max_new = paw_seed.projector_overlap_abs_max;
            rho_matrix_abs_max_new = std::max(
                rho_matrix_abs_max_new,
                paw_seed.rho_matrix_abs_max
            );
            std::fill(residual_up_r.begin(), residual_up_r.end(), 0.0);
            std::fill(residual_dn_r.begin(), residual_dn_r.end(), 0.0);
            std::fill(residual_total_r.begin(), residual_total_r.end(), 0.0);
        } else {
            rho_up_tilde_new = density_from_states(eigenvectors_up_by_k, occupations_up_by_k);
            rho_dn_tilde_new = density_from_states(eigenvectors_dn_by_k, occupations_dn_by_k);
            if (symmetrize_density && density_sym_table.n_ops > 1) {
                symmetrize_density_inplace(rho_up_tilde_new, density_sym_table);
                symmetrize_density_inplace(rho_dn_tilde_new, density_sym_table);
            }
            auto paw_aug = compute_spin_paw_augmentation(
                pw,
                settings.paw_augmentation_callback,
                eigenvectors_up_by_k,
                occupations_up_by_k,
                eigenvectors_dn_by_k,
                occupations_dn_by_k,
                v_smooth_electro_r
            );
            rho_aug_new = std::move(paw_aug.rho_aug_r);
            rho_aug_integral_new = paw_aug.rho_aug_integral;
            rho_aug_abs_max_new = paw_aug.rho_aug_abs_max;
            projector_overlap_abs_max_new = paw_aug.projector_overlap_abs_max;
            rho_matrix_abs_max_new = paw_aug.rho_matrix_abs_max;
            paw_onsite_total_new = paw_aug.onsite_total_ha;
            paw_onsite_kin_new = paw_aug.onsite_kin_ha;
            paw_onsite_hartree_new = paw_aug.onsite_hartree_ha;
            paw_onsite_xc_new = paw_aug.onsite_xc_ha;
            residual_inf = compute_spin_density_residual(
                rho_up_tilde_new,
                rho_dn_tilde_new,
                rho_aug_new,
                rho_up_r,
                rho_dn_r,
                rho_aug_r,
                rho_total,
                &rho_up_new,
                &rho_dn_new,
                &rho_total_new,
                &residual_up_r,
                &residual_dn_r,
                &residual_total_r
            );
        }

        const auto energy = compute_energy_components_kpoints_spin(
            pw,
            kinetic_by_k,
            eigenvalues_up_by_k,
            eigenvalues_dn_by_k,
            v_ext_r_ev,
            rho_up_eff,
            rho_dn_eff,
            occupations_up_by_k,
            occupations_dn_by_k,
            eigenvectors_up_by_k,
            eigenvectors_dn_by_k,
            xc_kind,
            h_nonlocal_by_k,
            has_nonlocal,
            settings.xc_potential_zero_mean_by_density,
            settings.rho_core_r
        );
        write_energy_components_to_result(energy, occ_combined.entropy_ha, &result);
        result.fermi_level_ha = occ_combined.fermi_level_ha;
        const double oszicar_total_no_entropy_iter_ha = oszicar_total_no_entropy_ha(
            pw,
            settings,
            rho_total,
            result.e_band_raw_ha,
            result.e_hartree_ha,
            result.e_vh_rho_ha,
            result.e_xc_ha,
            result.e_vxc_rho_ha,
            result.e_band_xc_shift_ha,
            result.e_band_occupied_electron_sum,
            0.0,
            0.0);
        const double oszicar_free_energy_iter_ha =
            oszicar_total_no_entropy_iter_ha - result.e_entropy_ha;
        const double delta_e_ha = std::isfinite(prev_free_energy_ha)
            ? std::abs(result.e_free_ha - prev_free_energy_ha)
            : std::numeric_limits<double>::infinity();
        const auto convergence = resolve_electronic_convergence(
            delta_e_ha,
            delta_e_ha,
            residual_inf,
            iter,
            nelmdl_delay_step,
            mixing_cfg.imix_effective,
            settings,
            has_nonlocal,
            energy
        );

        result.magnetization = spin_magnetization_from_densities(rho_up_new, rho_dn_new, dv);
        result.rho_up_r = rho_up_new;
        result.rho_dn_r = rho_dn_new;
        result.rho_tilde_r = spin_tilde_density_sum(rho_up_tilde_new, rho_dn_tilde_new);
        result.rho_aug_r = rho_aug_new;
        result.rho_energy_r = spin_tilde_density_sum(rho_up_eff, rho_dn_eff);
        result.rho_r = rho_total_new;
        if (!result.rho_aug_r.empty()) {
            rho_aug_integral_new = integrate_real_space_density(result.rho_aug_r, dv);
        }
        result.paw_rho_aug_integral = rho_aug_integral_new;
        result.paw_rho_aug_abs_max = rho_aug_abs_max_new;
        result.paw_projector_overlap_abs_max = std::max(
            result.paw_projector_overlap_abs_max, projector_overlap_abs_max_new);
        result.paw_rho_matrix_abs_max = std::max(
            result.paw_rho_matrix_abs_max, rho_matrix_abs_max_new);
        const auto overlap_metrics_up = compute_overlap_norm_metrics(
            active_overlap_ops,
            eigenvectors_up_by_k,
            occupations_up_by_k,
            n_pw
        );
        const auto overlap_metrics_dn = compute_overlap_norm_metrics(
            active_overlap_ops,
            eigenvectors_dn_by_k,
            occupations_dn_by_k,
            n_pw
        );
        const auto overlap_metrics = combine_overlap_metrics(overlap_metrics_up, overlap_metrics_dn);
        write_overlap_metrics_to_result(overlap_metrics, &result);
        result.paw_onsite_energy_ha = paw_onsite_total_new;
        result.paw_onsite_kinetic_ha = paw_onsite_kin_new;
        result.paw_onsite_hartree_ha = paw_onsite_hartree_new;
        result.paw_onsite_xc_ha = paw_onsite_xc_new;
        result.paw_rho_aug_integral_history.push_back(rho_aug_integral_new);
        result.paw_onsite_energy_history_ha.push_back(paw_onsite_total_new);
        result.eigenvalues_by_k_up_ha = eigenvalues_up_by_k;
        result.eigenvalues_by_k_dn_ha = eigenvalues_dn_by_k;
        result.occupations_by_k_up = occupations_up_by_k;
        result.occupations_by_k_dn = occupations_dn_by_k;
        result.raw_occupations_by_k_up = raw_occupations_up_by_k;
        result.raw_occupations_by_k_dn = raw_occupations_dn_by_k;
        result.eigenvectors_by_k_up_col_major = eigenvectors_up_by_k;
        result.eigenvectors_by_k_dn_col_major = eigenvectors_dn_by_k;
        result.eigenvalues_by_k_ha = eigenvalues_up_by_k;
        result.occupations_by_k = occupations_up_by_k;
        result.raw_occupations_by_k = raw_occupations_up_by_k;
        result.eigenvectors_by_k_col_major = eigenvectors_up_by_k;
        result.eigenvalues_ha = eigenvalues_up_by_k[0];
        result.occupations = occupations_up_by_k[0];

        result.iterations = iter;
        result.residual_inf = residual_inf;
        result.delta_e_ha = delta_e_ha;
        result.energy_converged = convergence.energy_converged;
        result.density_converged = convergence.density_converged;
        const double oszicar_d_e_ha = std::isfinite(prev_oszicar_free_energy_ha)
            ? oszicar_free_energy_iter_ha - prev_oszicar_free_energy_ha
            : oszicar_free_energy_iter_ha;
        const double oszicar_d_eps_ha = result.e_band_raw_history_ha.empty()
            ? result.e_band_raw_ha
            : result.e_band_raw_ha - result.e_band_raw_history_ha.back();
        result.free_energy_history_ha.push_back(result.e_free_ha);
        result.e_band_raw_history_ha.push_back(result.e_band_raw_ha);
        result.entropy_history_ha.push_back(result.e_entropy_ha);
        result.e_hartree_history_ha.push_back(result.e_hartree_ha);
        result.e_vh_rho_history_ha.push_back(result.e_vh_rho_ha);
        result.e_xc_history_ha.push_back(result.e_xc_ha);
        result.e_vxc_rho_history_ha.push_back(result.e_vxc_rho_ha);
        result.e_band_xc_shift_history_ha.push_back(result.e_band_xc_shift_ha);
        result.e_band_occupied_electron_sum_history.push_back(result.e_band_occupied_electron_sum);
        result.delta_e_history_ha.push_back(delta_e_ha);
        result.residual_history_inf.push_back(residual_inf);
        const int scf_ncg = channel_solve_up.ncg + channel_solve_dn.ncg;
        result.ncg_history.push_back(scf_ncg);
        maybe_append_incremental_oszicar_iteration(
            iter,
            oszicar_free_energy_iter_ha * HA_TO_EV,
            oszicar_d_e_ha * HA_TO_EV,
            oszicar_d_eps_ha * HA_TO_EV,
            scf_ncg,
            residual_inf);

        if (!nelmdl_delay_step && convergence.converged_now) {
            result.converged = true;
            result.stop_reason = convergence.stop_reason;
            refresh_eigensolver_label();
            return result;
        }
        if (scf_wall_time_exceeded()) {
            result.converged = false;
            result.stop_reason = "timeout";
            refresh_eigensolver_label();
            return result;
        }

        if (nelmdl_delay_step) {
            result.nelmdl_delay_steps_performed += 1;
            prev_free_energy_ha = result.e_free_ha;
            prev_oszicar_free_energy_ha = oszicar_free_energy_iter_ha;
            continue;
        }

        const double n_up_occ = total_occupied_electrons_from_occupations(occupations_up_by_k);
        const double n_dn_occ = total_occupied_electrons_from_occupations(occupations_dn_by_k);
        rho_aug_r = rho_aug_new;
        rho_aug_integral = rho_aug_integral_new;
        const auto spin_targets = spin_targets_from_occupation_and_aug_integral(
            n_up_occ,
            n_dn_occ,
            rho_aug_integral
        );
        n_up_target = spin_targets.n_up_target;
        n_dn_target = spin_targets.n_dn_target;

        const auto residual_up_pre = maybe_kerker_precondition_residual(
            pw,
            fft,
            residual_up_r,
            mixing_cfg
        );
        const auto residual_dn_pre = maybe_kerker_precondition_residual(
            pw,
            fft,
            residual_dn_r,
            mixing_cfg
        );
        result.anderson_steps += mix_spin_density_channels(
            mixing_cfg.mode,
            pulay_up_mixer.get(),
            pulay_dn_mixer.get(),
            broyden2_up_mixer.get(),
            broyden2_dn_mixer.get(),
            &rho_up_r,
            &rho_dn_r,
            residual_up_pre,
            residual_dn_pre,
            &beta_dynamic,
            residual_inf,
            prev_residual_inf,
            mixing_cfg.amix,
            mixing_cfg.adaptive_linear_mixing
        );
        if (symmetrize_density && density_sym_table.n_ops > 1) {
            symmetrize_density_inplace(rho_up_r, density_sym_table);
            symmetrize_density_inplace(rho_dn_r, density_sym_table);
        }
        enforce_physical_density(rho_up_r, n_up_target);
        enforce_physical_density(rho_dn_r, n_dn_target);
        prev_residual_inf = residual_inf;
        prev_free_energy_ha = result.e_free_ha;
        prev_oszicar_free_energy_ha = oszicar_free_energy_iter_ha;
        current_paw_onsite_total_ha = paw_onsite_total_new;
        current_paw_onsite_kin_ha = paw_onsite_kin_new;
        current_paw_onsite_hartree_ha = paw_onsite_hartree_new;
        current_paw_onsite_xc_ha = paw_onsite_xc_new;
    }

    result.converged = false;
    result.stop_reason = "nelm_reached_unconverged";
    result.rho_up_r = rho_up_r;
    result.rho_dn_r = rho_dn_r;
    result.rho_tilde_r = spin_tilde_density_sum(rho_up_r, rho_dn_r);
    result.rho_aug_r = rho_aug_r;
    result.rho_r = total_density_from_tilde_and_aug_grid(result.rho_tilde_r, rho_aug_r);
    result.paw_rho_aug_integral = rho_aug_integral;
    refresh_eigensolver_label();
    return result;
}

ScfResult run_scf_kpoints_hartree_with_retry(
    const PlaneWaveBasis& pw,
    const std::vector<double>& v_ext_r,
    const std::vector<Vec3d>& kpoints_frac,
    const std::vector<double>& kpoint_weights,
    const ScfSettings& settings,
    const std::vector<std::vector<Complex>>& h_nonlocal_by_k,
    const std::vector<NonlocalMatvecOp>& nonlocal_ops_by_k,
    const std::vector<NonlocalMatvecOp>& overlap_ops_by_k,
    const std::vector<KPointPWMapping>& kpoint_pw_mappings,
    bool aggressive_retry,
    bool allow_retry,
    bool* used_retry_out
) {
  if (used_retry_out != nullptr) {
    *used_retry_out = false;
  }

  ScfResult scf = run_scf_kpoints_hartree(
      pw,
      v_ext_r,
      kpoints_frac,
      kpoint_weights,
      settings,
      h_nonlocal_by_k,
      nonlocal_ops_by_k,
      overlap_ops_by_k,
      kpoint_pw_mappings
  );
  if (scf.converged) {
    return scf;
  }
  if (!allow_retry) {
    return scf;
  }

  // Formula: residual_ratio = residual_inf / max(1e-16, rho_tol_inf)
  // Example input: residual_inf=1e-4, rho_tol_inf=1e-6
  // Example output: residual_ratio=100
  const auto retry_residual_ratio = [](double residual_inf, double rho_tol_inf) -> double {
    const double tol = std::max(1e-16, rho_tol_inf);
    return std::isfinite(residual_inf)
        ? (residual_inf / tol)
        : std::numeric_limits<double>::infinity();
  };

  // Formula:
  // aggressive: 2x (default), 3x if ratio>10, 4x if ratio>50
  // non-aggressive: 1x (default), 2x if ratio>20
  // Example input: aggressive=true, ratio=12
  // Example output: iter_multiplier=3
  const auto retry_iter_multiplier = [](bool aggressive, double residual_ratio) -> int {
    int iter_multiplier = aggressive ? 2 : 1;
    if (aggressive) {
      if (residual_ratio > 50.0) {
        iter_multiplier = 4;
      } else if (residual_ratio > 10.0) {
        iter_multiplier = 3;
      }
    } else if (residual_ratio > 20.0) {
      iter_multiplier = 2;
    }
    return iter_multiplier;
  };

  // Formula:
  // retry_max_iter = min(hard_cap, max(base_iter + min_extra, base_iter * multiplier))
  // Example input: base_iter=80, min_extra=40, multiplier=3, hard_cap=1600
  // Example output: retry_max_iter=240
  const auto compute_retry_max_iter = [retry_iter_multiplier](
      int base_iter,
      bool aggressive,
      double residual_ratio
  ) -> int {
    const int min_extra_iter = aggressive
        ? 40
        : ((base_iter <= 40) ? 90 : 20);
    const int hard_retry_cap = aggressive
        ? 1600
        : std::max(base_iter + 120, 320);
    const int iter_multiplier = retry_iter_multiplier(aggressive, residual_ratio);
    return std::min(
        hard_retry_cap,
        std::max(base_iter + min_extra_iter, base_iter * iter_multiplier)
    );
  };

  // Formula:
  // prefer_retry = isfinite(retry_residual) && (!isfinite(base_residual) || retry_residual < base_residual)
  // Example input: retry_residual=5e-4, base_residual=1e-3
  // Example output: prefer_retry=true
  const auto retry_improves_residual = [](double retry_residual, double base_residual) -> bool {
    return std::isfinite(retry_residual)
        && (!std::isfinite(base_residual) || retry_residual < base_residual);
  };

  const double residual_ratio = retry_residual_ratio(scf.residual_inf, settings.rho_tol_inf);
  const int retry_max_iter = compute_retry_max_iter(settings.max_iter, aggressive_retry, residual_ratio);
  if (retry_max_iter <= settings.max_iter) {
    return scf;
  }

  ScfSettings retry_settings = settings;
  retry_settings.max_iter = retry_max_iter;
  retry_settings.nelmdl = 0;

  // Formula:
  // ISPIN=1 seed: rho_tilde (preferred) or rho_total
  // ISPIN=2 seed: rho_up + rho_dn
  // Example input: ISPIN=1 and rho_tilde available
  // Example output: initial_rho_r <- rho_tilde_r
  const auto seed_retry_initial_density = [](ScfSettings* settings_out, const ScfResult& scf_ref) {
    if (settings_out == nullptr) {
      return;
    }
    if (settings_out->ispin == 1) {
      if (!scf_ref.rho_tilde_r.empty()) {
        settings_out->initial_rho_r = scf_ref.rho_tilde_r;
      } else if (!scf_ref.rho_r.empty()) {
        settings_out->initial_rho_r = scf_ref.rho_r;
      }
    } else if (settings_out->ispin == 2) {
      if (!scf_ref.rho_up_r.empty() && !scf_ref.rho_dn_r.empty()) {
        settings_out->initial_rho_up_r = scf_ref.rho_up_r;
        settings_out->initial_rho_dn_r = scf_ref.rho_dn_r;
      }
    }
  };

  seed_retry_initial_density(&retry_settings, scf);

  ScfResult retry_scf = run_scf_kpoints_hartree(
      pw,
      v_ext_r,
      kpoints_frac,
      kpoint_weights,
      retry_settings,
      h_nonlocal_by_k,
      nonlocal_ops_by_k,
      overlap_ops_by_k,
      kpoint_pw_mappings
  );
  retry_scf.nelmdl = settings.nelmdl;
  retry_scf.nelmdl_delay_steps_requested = scf.nelmdl_delay_steps_requested;
  retry_scf.nelmdl_delay_steps_performed += scf.nelmdl_delay_steps_performed;
  if (retry_scf.converged) {
    if (used_retry_out != nullptr) {
      *used_retry_out = true;
    }
    return retry_scf;
  }
  if (retry_improves_residual(retry_scf.residual_inf, scf.residual_inf)) {
    return retry_scf;
  }
  return scf;
}

} // namespace materialdft
