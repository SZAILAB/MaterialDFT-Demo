#include "kpoints.h"

#include <cmath>
#include <stdexcept>

namespace materialdft {

namespace {

double wrap_to_first_bz(double value) {
    // Wrap to [-0.5, 0.5) in reduced reciprocal coordinates.
    return value - std::floor(value + 0.5);
}

double wrap_kpoint_component(double value) {
    double wrapped = wrap_to_first_bz(value);
    if (std::abs(wrapped) < 1e-12) {
        return 0.0;
    }
    if (std::abs(wrapped + 0.5) < 1e-12) {
        return 0.5;
    }
    return wrapped;
}

} // namespace

std::vector<KPoint> monkhorst_pack_grid(
    const std::array<int, 3>& grid,
    const Vec3d& shift_frac
) {
    for (int d = 0; d < 3; ++d) {
        if (grid[d] <= 0) {
            throw std::invalid_argument("monkhorst_pack_grid: grid entries must be positive");
        }
        if (!std::isfinite(shift_frac[d])) {
            throw std::invalid_argument("monkhorst_pack_grid: shift entries must be finite");
        }
    }

    const int n_total = grid[0] * grid[1] * grid[2];
    const double weight = 1.0 / static_cast<double>(n_total);

    std::vector<KPoint> out;
    out.reserve(static_cast<std::size_t>(n_total));

    for (int i = 0; i < grid[0]; ++i) {
        for (int j = 0; j < grid[1]; ++j) {
            for (int k = 0; k < grid[2]; ++k) {
                Vec3d frac{
                    (static_cast<double>(i) + shift_frac[0] + 0.5 * (1.0 - static_cast<double>(grid[0])))
                        / static_cast<double>(grid[0]),
                    (static_cast<double>(j) + shift_frac[1] + 0.5 * (1.0 - static_cast<double>(grid[1])))
                        / static_cast<double>(grid[1]),
                    (static_cast<double>(k) + shift_frac[2] + 0.5 * (1.0 - static_cast<double>(grid[2])))
                        / static_cast<double>(grid[2]),
                };
                for (int d = 0; d < 3; ++d) {
                    frac[d] = wrap_kpoint_component(frac[d]);
                }
                out.push_back(KPoint{frac, weight});
            }
        }
    }

    return out;
}

std::vector<KPoint> gamma_centered_grid(
    const std::array<int, 3>& grid,
    const Vec3d& shift_frac
) {
    for (int d = 0; d < 3; ++d) {
        if (grid[d] <= 0) {
            throw std::invalid_argument("gamma_centered_grid: grid entries must be positive");
        }
        if (!std::isfinite(shift_frac[d])) {
            throw std::invalid_argument("gamma_centered_grid: shift entries must be finite");
        }
    }

    const int n_total = grid[0] * grid[1] * grid[2];
    const double weight = 1.0 / static_cast<double>(n_total);

    std::vector<KPoint> out;
    out.reserve(static_cast<std::size_t>(n_total));

    for (int i = 0; i < grid[0]; ++i) {
        for (int j = 0; j < grid[1]; ++j) {
            for (int k = 0; k < grid[2]; ++k) {
                Vec3d frac{
                    (static_cast<double>(i) + shift_frac[0]) / static_cast<double>(grid[0]),
                    (static_cast<double>(j) + shift_frac[1]) / static_cast<double>(grid[1]),
                    (static_cast<double>(k) + shift_frac[2]) / static_cast<double>(grid[2]),
                };
                for (int d = 0; d < 3; ++d) {
                    frac[d] = wrap_kpoint_component(frac[d]);
                }
                out.push_back(KPoint{frac, weight});
            }
        }
    }

    return out;
}

} // namespace materialdft
