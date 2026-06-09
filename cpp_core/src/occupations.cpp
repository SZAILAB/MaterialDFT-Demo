#include "occupations.h"

#include "types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <tuple>

namespace materialdft {
namespace {

struct KState {
    double eigenvalue = 0.0;
    int ik = 0;
    int band = 0;
    double capacity = 0.0;
};

using Tetra = std::array<int, 4>;

double fermi_dirac_fraction(double x) {
    if (x > 80.0) {
        return 1.0;
    }
    if (x < -80.0) {
        return 0.0;
    }
    return 1.0 / (1.0 + std::exp(-x));
}

double finite_temperature_fraction(double x, int ismear) {
    if (ismear == -1) {
        return fermi_dirac_fraction(x);
    }
    if (ismear == 0) {
        return 0.5 * (1.0 + std::erf(x));
    }
    if (ismear == 1) {
        // Methfessel-Paxton order-1 smearing.
        return 0.5 * (1.0 + std::erf(x))
            + 0.5 * x * std::exp(-x * x) / std::sqrt(PI);
    }
    throw std::invalid_argument("occupation_fraction: unsupported ISMEAR; expected -1, 0, or 1");
}

double methfessel_paxton_w1gauss(double x, int order) {
    const double arg = std::min(200.0, x * x);
    double w1 = -0.5 * std::exp(-arg) / std::sqrt(PI);
    if (order == 0) {
        return w1;
    }
    double hd = 0.0;
    double hp = std::exp(-arg);
    int ni = 0;
    double a = 1.0 / std::sqrt(PI);
    for (int i = 1; i <= order; ++i) {
        hd = 2.0 * x * hp - 2.0 * static_cast<double>(ni) * hd;
        ni += 1;
        const double hpm1 = hp;
        hp = 2.0 * x * hd - 2.0 * static_cast<double>(ni) * hp;
        ni += 1;
        a = -a / (static_cast<double>(i) * 4.0);
        w1 -= a * (0.5 * hp + static_cast<double>(ni) * hpm1);
    }
    return w1;
}

double entropy_ts_kernel(double frac, double x, int ismear) {
    if (ismear == -1) {
        const double frac_clamped = std::max(1e-14, std::min(1.0 - 1e-14, frac));
        return -(
            frac_clamped * std::log(frac_clamped)
            + (1.0 - frac_clamped) * std::log(1.0 - frac_clamped)
        );
    }
    if (ismear == 0) {
        return -methfessel_paxton_w1gauss(x, 0);
    }
    if (ismear == 1) {
        return -methfessel_paxton_w1gauss(x, 1);
    }
    throw std::invalid_argument("entropy_ts_kernel: unsupported ISMEAR; expected -1, 0, or 1");
}

int grid_product(const std::array<int, 3>& grid) {
    return grid[0] * grid[1] * grid[2];
}

int grid_index(const std::array<int, 3>& grid, int i, int j, int k) {
    const int ii = (i % grid[0] + grid[0]) % grid[0];
    const int jj = (j % grid[1] + grid[1]) % grid[1];
    const int kk = (k % grid[2] + grid[2]) % grid[2];
    return (ii * grid[1] + jj) * grid[2] + kk;
}

std::vector<Tetra> build_bloechl_tetrahedra(const std::array<int, 3>& grid) {
    if (grid[0] <= 1 || grid[1] <= 1 || grid[2] <= 1) {
        throw std::invalid_argument("ISMEAR=-5 tetrahedra require a regular k-point grid with all dimensions > 1");
    }
    std::vector<Tetra> tetra;
    tetra.reserve(static_cast<std::size_t>(6 * grid_product(grid)));
    for (int i = 0; i < grid[0]; ++i) {
        for (int j = 0; j < grid[1]; ++j) {
            for (int k = 0; k < grid[2]; ++k) {
                const int n1 = grid_index(grid, i,     j,     k);
                const int n2 = grid_index(grid, i + 1, j,     k);
                const int n3 = grid_index(grid, i,     j + 1, k);
                const int n4 = grid_index(grid, i + 1, j + 1, k);
                const int n5 = grid_index(grid, i,     j,     k + 1);
                const int n6 = grid_index(grid, i + 1, j,     k + 1);
                const int n7 = grid_index(grid, i,     j + 1, k + 1);
                const int n8 = grid_index(grid, i + 1, j + 1, k + 1);
                tetra.push_back(Tetra{n1, n2, n3, n6});
                tetra.push_back(Tetra{n2, n3, n4, n6});
                tetra.push_back(Tetra{n1, n3, n5, n6});
                tetra.push_back(Tetra{n3, n4, n6, n8});
                tetra.push_back(Tetra{n3, n6, n7, n8});
                tetra.push_back(Tetra{n3, n5, n6, n7});
            }
        }
    }
    return tetra;
}

std::array<int, 4> sorted_tetra_order(
    const std::vector<std::vector<double>>& eigenvalues_by_k,
    const std::vector<int>& full_to_reduced,
    int band,
    const Tetra& tet
) {
    std::array<int, 4> order{0, 1, 2, 3};
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const int ka = full_to_reduced[static_cast<std::size_t>(tet[static_cast<std::size_t>(a)])];
        const int kb = full_to_reduced[static_cast<std::size_t>(tet[static_cast<std::size_t>(b)])];
        const double ea = eigenvalues_by_k[static_cast<std::size_t>(ka)]
                                          [static_cast<std::size_t>(band)];
        const double eb = eigenvalues_by_k[static_cast<std::size_t>(kb)]
                                          [static_cast<std::size_t>(band)];
        if (ea < eb) {
            return true;
        }
        if (ea > eb) {
            return false;
        }
        return tet[static_cast<std::size_t>(a)] < tet[static_cast<std::size_t>(b)];
    });
    return order;
}

double tetra_vertex_eigenvalue(
    const std::vector<std::vector<double>>& eigenvalues_by_k,
    const std::vector<int>& full_to_reduced,
    const Tetra& tet,
    int order_value,
    int band
) {
    const int full_k = tet[static_cast<std::size_t>(order_value)];
    const int reduced_k = full_to_reduced[static_cast<std::size_t>(full_k)];
    return eigenvalues_by_k[static_cast<std::size_t>(reduced_k)][static_cast<std::size_t>(band)];
}

double tetra_state_count_for_energy(
    const std::vector<std::vector<double>>& eigenvalues_by_k,
    const std::vector<int>& full_to_reduced,
    const std::vector<Tetra>& tetrahedra,
    int n_band,
    double energy,
    double max_occupation_per_state
) {
    const double ntetra = static_cast<double>(tetrahedra.size());
    double total = 0.0;
    for (const Tetra& tet : tetrahedra) {
        for (int band = 0; band < n_band; ++band) {
            const auto order = sorted_tetra_order(eigenvalues_by_k, full_to_reduced, band, tet);
            const double e1 = tetra_vertex_eigenvalue(eigenvalues_by_k, full_to_reduced, tet, order[0], band);
            const double e2 = tetra_vertex_eigenvalue(eigenvalues_by_k, full_to_reduced, tet, order[1], band);
            const double e3 = tetra_vertex_eigenvalue(eigenvalues_by_k, full_to_reduced, tet, order[2], band);
            const double e4 = tetra_vertex_eigenvalue(eigenvalues_by_k, full_to_reduced, tet, order[3], band);
            if (energy >= e4) {
                total += max_occupation_per_state / ntetra;
            } else if (energy < e4 && energy >= e3 && e4 > e3 && e4 > e2 && e4 > e1) {
                total += max_occupation_per_state / ntetra
                    * (1.0 - (e4 - energy) * (e4 - energy) * (e4 - energy)
                        / ((e4 - e1) * (e4 - e2) * (e4 - e3)));
            } else if (energy < e3 && energy >= e2 && e3 > e2 && e4 > e2 && e3 > e1 && e4 > e1) {
                const double x = energy - e2;
                total += max_occupation_per_state / ntetra / ((e3 - e1) * (e4 - e1))
                    * ((e2 - e1) * (e2 - e1)
                       + 3.0 * (e2 - e1) * x
                       + 3.0 * x * x
                       - (e3 - e1 + e4 - e2) * x * x * x / ((e3 - e2) * (e4 - e2)));
            } else if (energy < e2 && energy >= e1 && e2 > e1 && e3 > e1 && e4 > e1) {
                total += max_occupation_per_state / ntetra
                    * (energy - e1) * (energy - e1) * (energy - e1)
                    / ((e2 - e1) * (e3 - e1) * (e4 - e1));
            }
        }
    }
    return total;
}

double find_tetra_fermi_level(
    const std::vector<std::vector<double>>& eigenvalues_by_k,
    const std::vector<int>& full_to_reduced,
    const std::vector<Tetra>& tetrahedra,
    int n_band,
    double electron_count,
    double max_occupation_per_state
) {
    double lo = eigenvalues_by_k[0][0];
    double hi = eigenvalues_by_k[0][0];
    for (const auto& evals : eigenvalues_by_k) {
        for (double e : evals) {
            lo = std::min(lo, e);
            hi = std::max(hi, e);
        }
    }
    const double span = std::max(1.0, hi - lo);
    lo -= span;
    hi += span;
    for (int iter = 0; iter < 300; ++iter) {
        const double mid = 0.5 * (lo + hi);
        const double n_mid = tetra_state_count_for_energy(
            eigenvalues_by_k, full_to_reduced, tetrahedra, n_band, mid, max_occupation_per_state);
        if (n_mid > electron_count) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return 0.5 * (lo + hi);
}

OccupationResult compute_bloechl_tetra_occupations(const OccupationInput& input, int n_band) {
    const int n_k = static_cast<int>(input.eigenvalues_by_k.size());
    const int n_full = grid_product(input.kpoint_grid);
    std::vector<int> full_to_reduced = input.full_to_reduced_kpoint;
    if (full_to_reduced.empty() && n_full == n_k) {
        full_to_reduced.resize(static_cast<std::size_t>(n_full));
        for (int ik = 0; ik < n_full; ++ik) {
            full_to_reduced[static_cast<std::size_t>(ik)] = ik;
        }
    }
    if (n_full <= 0 || static_cast<int>(full_to_reduced.size()) != n_full) {
        throw std::invalid_argument(
            "ISMEAR=-5 tetrahedra require a full-grid to reduced-kpoint map");
    }
    for (int idx : full_to_reduced) {
        if (idx < 0 || idx >= n_k) {
            throw std::invalid_argument("ISMEAR=-5 tetrahedra full-grid map has out-of-range reduced k-point index");
        }
    }

    const std::vector<Tetra> tetrahedra = build_bloechl_tetrahedra(input.kpoint_grid);
    const double ef = find_tetra_fermi_level(
        input.eigenvalues_by_k, full_to_reduced, tetrahedra, n_band, input.electron_count, input.max_occupation_per_state);

    OccupationResult out;
    out.occupations_by_k.assign(
        static_cast<std::size_t>(n_k), std::vector<double>(static_cast<std::size_t>(n_band), 0.0));
    out.raw_occupations_by_k.assign(
        static_cast<std::size_t>(n_k), std::vector<double>(static_cast<std::size_t>(n_band), 0.0));
    out.fermi_level_ha = ef;
    out.entropy_ha = 0.0;

    const double ntetra = static_cast<double>(tetrahedra.size());
    for (const Tetra& tet : tetrahedra) {
        for (int band = 0; band < n_band; ++band) {
            const auto order = sorted_tetra_order(input.eigenvalues_by_k, full_to_reduced, band, tet);
            const int kp1 = full_to_reduced[static_cast<std::size_t>(tet[static_cast<std::size_t>(order[0])])];
            const int kp2 = full_to_reduced[static_cast<std::size_t>(tet[static_cast<std::size_t>(order[1])])];
            const int kp3 = full_to_reduced[static_cast<std::size_t>(tet[static_cast<std::size_t>(order[2])])];
            const int kp4 = full_to_reduced[static_cast<std::size_t>(tet[static_cast<std::size_t>(order[3])])];
            const double e1 = input.eigenvalues_by_k[static_cast<std::size_t>(kp1)][static_cast<std::size_t>(band)];
            const double e2 = input.eigenvalues_by_k[static_cast<std::size_t>(kp2)][static_cast<std::size_t>(band)];
            const double e3 = input.eigenvalues_by_k[static_cast<std::size_t>(kp3)][static_cast<std::size_t>(band)];
            const double e4 = input.eigenvalues_by_k[static_cast<std::size_t>(kp4)][static_cast<std::size_t>(band)];
            auto add = [&](int kp, double value) {
                out.occupations_by_k[static_cast<std::size_t>(kp)][static_cast<std::size_t>(band)] +=
                    input.max_occupation_per_state * value;
            };
            const double full = 0.25 / ntetra;
            const double esum = e1 + e2 + e3 + e4;
            if (ef >= e4) {
                add(kp1, full);
                add(kp2, full);
                add(kp3, full);
                add(kp4, full);
            } else if (ef < e4 && ef >= e3 && e4 > e3 && e4 > e2 && e4 > e1) {
                const double c4 = full * std::pow(e4 - ef, 3) / ((e4 - e1) * (e4 - e2) * (e4 - e3));
                const double dosef = 3.0 / ntetra * std::pow(e4 - ef, 2) / ((e4 - e1) * (e4 - e2) * (e4 - e3));
                add(kp1, full - c4 * (e4 - ef) / (e4 - e1)
                    + dosef * (esum - 4.0 * input.eigenvalues_by_k[static_cast<std::size_t>(kp1)][static_cast<std::size_t>(band)]) / 40.0);
                add(kp2, full - c4 * (e4 - ef) / (e4 - e2)
                    + dosef * (esum - 4.0 * input.eigenvalues_by_k[static_cast<std::size_t>(kp2)][static_cast<std::size_t>(band)]) / 40.0);
                add(kp3, full - c4 * (e4 - ef) / (e4 - e3)
                    + dosef * (esum - 4.0 * input.eigenvalues_by_k[static_cast<std::size_t>(kp3)][static_cast<std::size_t>(band)]) / 40.0);
                add(kp4, full - c4 * (4.0 - (e4 - ef) * (1.0 / (e4 - e1) + 1.0 / (e4 - e2) + 1.0 / (e4 - e3)))
                    + dosef * (esum - 4.0 * input.eigenvalues_by_k[static_cast<std::size_t>(kp4)][static_cast<std::size_t>(band)]) / 40.0);
            } else if (ef < e3 && ef >= e2 && e3 > e2 && e4 > e2 && e3 > e1 && e4 > e1) {
                const double c1 = full * std::pow(ef - e1, 2) / ((e4 - e1) * (e3 - e1));
                const double c2 = full * (ef - e1) * (ef - e2) * (e3 - ef)
                    / ((e4 - e1) * (e3 - e2) * (e3 - e1));
                const double c3 = full * std::pow(ef - e2, 2) * (e4 - ef)
                    / ((e4 - e2) * (e3 - e2) * (e4 - e1));
                const double dosef = 1.0 / ntetra / ((e3 - e1) * (e4 - e1))
                    * (3.0 * (e2 - e1) + 6.0 * (ef - e2)
                       - 3.0 * (e3 - e1 + e4 - e2) * std::pow(ef - e2, 2)
                            / ((e3 - e2) * (e4 - e2)));
                add(kp1, c1 + (c1 + c2) * (e3 - ef) / (e3 - e1)
                    + (c1 + c2 + c3) * (e4 - ef) / (e4 - e1)
                    + dosef * (esum - 4.0 * input.eigenvalues_by_k[static_cast<std::size_t>(kp1)][static_cast<std::size_t>(band)]) / 40.0);
                add(kp2, c1 + c2 + c3 + (c2 + c3) * (e3 - ef) / (e3 - e2)
                    + c3 * (e4 - ef) / (e4 - e2)
                    + dosef * (esum - 4.0 * input.eigenvalues_by_k[static_cast<std::size_t>(kp2)][static_cast<std::size_t>(band)]) / 40.0);
                add(kp3, (c1 + c2) * (ef - e1) / (e3 - e1)
                    + (c2 + c3) * (ef - e2) / (e3 - e2)
                    + dosef * (esum - 4.0 * input.eigenvalues_by_k[static_cast<std::size_t>(kp3)][static_cast<std::size_t>(band)]) / 40.0);
                add(kp4, (c1 + c2 + c3) * (ef - e1) / (e4 - e1)
                    + c3 * (ef - e2) / (e4 - e2)
                    + dosef * (esum - 4.0 * input.eigenvalues_by_k[static_cast<std::size_t>(kp4)][static_cast<std::size_t>(band)]) / 40.0);
            } else if (ef < e2 && ef >= e1 && e2 > e1 && e3 > e1 && e4 > e1) {
                const double c4 = full * std::pow(ef - e1, 3) / ((e2 - e1) * (e3 - e1) * (e4 - e1));
                const double dosef = 3.0 / ntetra * std::pow(ef - e1, 2) / ((e2 - e1) * (e3 - e1) * (e4 - e1));
                add(kp1, c4 * (4.0 - (ef - e1) * (1.0 / (e2 - e1) + 1.0 / (e3 - e1) + 1.0 / (e4 - e1)))
                    + dosef * (esum - 4.0 * input.eigenvalues_by_k[static_cast<std::size_t>(kp1)][static_cast<std::size_t>(band)]) / 40.0);
                add(kp2, c4 * (ef - e1) / (e2 - e1)
                    + dosef * (esum - 4.0 * input.eigenvalues_by_k[static_cast<std::size_t>(kp2)][static_cast<std::size_t>(band)]) / 40.0);
                add(kp3, c4 * (ef - e1) / (e3 - e1)
                    + dosef * (esum - 4.0 * input.eigenvalues_by_k[static_cast<std::size_t>(kp3)][static_cast<std::size_t>(band)]) / 40.0);
                add(kp4, c4 * (ef - e1) / (e4 - e1)
                    + dosef * (esum - 4.0 * input.eigenvalues_by_k[static_cast<std::size_t>(kp4)][static_cast<std::size_t>(band)]) / 40.0);
            }
        }
    }

    out.electron_count = 0.0;
    for (int ik = 0; ik < n_k; ++ik) {
        const double cap = input.kpoint_weights[static_cast<std::size_t>(ik)] * input.max_occupation_per_state;
        for (int band = 0; band < n_band; ++band) {
            double& occ = out.occupations_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(band)];
            if (std::abs(occ) < 1e-14) {
                occ = 0.0;
            }
            out.raw_occupations_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(band)] =
                cap > 1e-14 ? std::max(0.0, std::min(1.0, occ / cap)) : 0.0;
            out.electron_count += occ;
        }
    }
    return out;
}

} // namespace

double occupation_fraction(double x, int ismear) {
    return finite_temperature_fraction(x, ismear);
}

std::string smearing_name(int ismear) {
    if (ismear == -1) {
        return "fermi_dirac";
    }
    if (ismear == 0) {
        return "gaussian";
    }
    if (ismear == 1) {
        return "methfessel_paxton_order1";
    }
    if (ismear == -5) {
        return "tetrahedron_bloechl";
    }
    return "unknown";
}

OccupationResult compute_occupations_kpoints(const OccupationInput& input) {
    const int n_k = static_cast<int>(input.eigenvalues_by_k.size());
    if (n_k <= 0) {
        throw std::invalid_argument("compute_occupations_kpoints: at least one k-point is required");
    }
    if (static_cast<int>(input.kpoint_weights.size()) != n_k) {
        throw std::invalid_argument("compute_occupations_kpoints: kpoint_weights size mismatch");
    }
    const int n_band = static_cast<int>(input.eigenvalues_by_k[0].size());
    if (n_band <= 0) {
        throw std::invalid_argument("compute_occupations_kpoints: at least one band is required");
    }
    if (!(input.max_occupation_per_state > 0.0)) {
        throw std::invalid_argument("compute_occupations_kpoints: max_occupation_per_state must be positive");
    }
    if (!(input.sigma_ha >= 0.0)) {
        throw std::invalid_argument("compute_occupations_kpoints: sigma_ha must be non-negative");
    }
    if (!(input.electron_count >= 0.0)) {
        throw std::invalid_argument("compute_occupations_kpoints: electron_count must be non-negative");
    }
    for (const auto& evals : input.eigenvalues_by_k) {
        if (static_cast<int>(evals.size()) != n_band) {
            throw std::invalid_argument("compute_occupations_kpoints: eigenvalue size mismatch across k-points");
        }
    }

    double max_electrons = 0.0;
    for (double wk : input.kpoint_weights) {
        if (!std::isfinite(wk) || wk < 0.0) {
            throw std::invalid_argument("compute_occupations_kpoints: k-point weights must be finite and non-negative");
        }
        max_electrons += wk * input.max_occupation_per_state * static_cast<double>(n_band);
    }
    if (input.electron_count > max_electrons + 1e-8) {
        throw std::invalid_argument("compute_occupations_kpoints: electron_count exceeds weighted capacity");
    }

    OccupationResult out;
    out.occupations_by_k.assign(
        static_cast<std::size_t>(n_k),
        std::vector<double>(static_cast<std::size_t>(n_band), 0.0)
    );
    out.raw_occupations_by_k.assign(
        static_cast<std::size_t>(n_k),
        std::vector<double>(static_cast<std::size_t>(n_band), 0.0)
    );

    if (input.ismear == -5) {
        return compute_bloechl_tetra_occupations(input, n_band);
    }

    if (input.sigma_ha <= 1e-12) {
        std::vector<KState> states;
        states.reserve(static_cast<std::size_t>(n_k * n_band));
        for (int ik = 0; ik < n_k; ++ik) {
            const double wk = input.kpoint_weights[static_cast<std::size_t>(ik)];
            const double cap = wk * input.max_occupation_per_state;
            for (int band = 0; band < n_band; ++band) {
                states.push_back(
                    KState{
                        input.eigenvalues_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(band)],
                        ik,
                        band,
                        cap
                    }
                );
            }
        }
        std::sort(states.begin(), states.end(), [](const KState& a, const KState& b) {
            if (a.eigenvalue < b.eigenvalue) {
                return true;
            }
            if (a.eigenvalue > b.eigenvalue) {
                return false;
            }
            return std::tie(a.ik, a.band) < std::tie(b.ik, b.band);
        });

        double remaining = input.electron_count;
        if (!states.empty()) {
            out.fermi_level_ha = states.front().eigenvalue;
        }
        for (const auto& state : states) {
            if (remaining <= 1e-12) {
                break;
            }
            const double fill = std::min(state.capacity, remaining);
            out.occupations_by_k[static_cast<std::size_t>(state.ik)][static_cast<std::size_t>(state.band)] = fill;
            out.raw_occupations_by_k[static_cast<std::size_t>(state.ik)][static_cast<std::size_t>(state.band)] =
                state.capacity > 1e-14 ? fill / state.capacity : 0.0;
            remaining -= fill;
            out.fermi_level_ha = state.eigenvalue;
        }
        if (remaining > 1e-8) {
            throw std::runtime_error("compute_occupations_kpoints: failed to distribute electrons at zero temperature");
        }
        out.electron_count = input.electron_count - remaining;
        out.entropy_ha = 0.0;
        return out;
    }

    double e_min = input.eigenvalues_by_k[0][0];
    double e_max = input.eigenvalues_by_k[0][0];
    for (int ik = 0; ik < n_k; ++ik) {
        for (int band = 0; band < n_band; ++band) {
            const double e = input.eigenvalues_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(band)];
            e_min = std::min(e_min, e);
            e_max = std::max(e_max, e);
        }
    }

    double mu_lo = e_min - 80.0 * input.sigma_ha;
    double mu_hi = e_max + 80.0 * input.sigma_ha;
    auto electron_sum = [&](double mu) {
        double total = 0.0;
        for (int ik = 0; ik < n_k; ++ik) {
            const double wk = input.kpoint_weights[static_cast<std::size_t>(ik)];
            for (int band = 0; band < n_band; ++band) {
                const double e = input.eigenvalues_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(band)];
                const double x = (mu - e) / input.sigma_ha;
                total += wk * input.max_occupation_per_state * finite_temperature_fraction(x, input.ismear);
            }
        }
        return total;
    };

    for (int iter = 0; iter < 24; ++iter) {
        const double n_lo = electron_sum(mu_lo);
        const double n_hi = electron_sum(mu_hi);
        if (n_lo <= input.electron_count && input.electron_count <= n_hi) {
            break;
        }
        const double span = mu_hi - mu_lo;
        mu_lo -= span;
        mu_hi += span;
        if (iter == 23) {
            throw std::runtime_error("compute_occupations_kpoints: failed to bracket Fermi level");
        }
    }

    for (int iter = 0; iter < 300; ++iter) {
        const double mu_mid = 0.5 * (mu_lo + mu_hi);
        const double n_mid = electron_sum(mu_mid);
        if (n_mid > input.electron_count) {
            mu_hi = mu_mid;
        } else {
            mu_lo = mu_mid;
        }
    }

    const double mu = 0.5 * (mu_lo + mu_hi);
    out.fermi_level_ha = mu;
    out.electron_count = 0.0;
    out.entropy_ha = 0.0;
    for (int ik = 0; ik < n_k; ++ik) {
        const double wk = input.kpoint_weights[static_cast<std::size_t>(ik)];
        for (int band = 0; band < n_band; ++band) {
            const double e = input.eigenvalues_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(band)];
            const double x = (mu - e) / input.sigma_ha;
            const double frac = finite_temperature_fraction(x, input.ismear);
            const double occ = wk * input.max_occupation_per_state * frac;
            out.occupations_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(band)] = occ;
            out.raw_occupations_by_k[static_cast<std::size_t>(ik)][static_cast<std::size_t>(band)] = frac;
            out.electron_count += occ;

            const double s = entropy_ts_kernel(frac, x, input.ismear);
            out.entropy_ha += wk * input.max_occupation_per_state * input.sigma_ha * s;
        }
    }
    if (std::abs(out.electron_count - input.electron_count) > 1e-8) {
        throw std::runtime_error("compute_occupations_kpoints: failed to satisfy electron count");
    }
    return out;
}

} // namespace materialdft
