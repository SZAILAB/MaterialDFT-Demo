#include "density_symmetry.h"
#include "pw_index.h"

#include <cmath>
#include <stdexcept>

namespace materialdft {

DensitySymmetryTable build_density_symmetry_table(
    const std::vector<DensitySymmetryOp>& ops,
    int nx, int ny, int nz,
    double tol
) {
    DensitySymmetryTable table;
    table.n_requested = static_cast<int>(ops.size());
    table.n_grid = nx * ny * nz;
    table.n_skipped = 0;

    // First pass: filter compatible operations and compute grid translations.
    struct CompatibleOp {
        Mat3i rot;
        int tx, ty, tz;
    };
    std::vector<CompatibleOp> compat;
    compat.reserve(ops.size());

    const std::array<int, 3> grid = {nx, ny, nz};

    for (const auto& op : ops) {
        bool compatible = true;
        int t_grid[3];
        for (int d = 0; d < 3; ++d) {
            const double scaled = op.t_frac[d] * static_cast<double>(grid[d]);
            const double rounded = std::round(scaled);
            if (std::abs(scaled - rounded) > tol) {
                compatible = false;
                break;
            }
            t_grid[d] = static_cast<int>(rounded);
        }
        if (!compatible) {
            ++table.n_skipped;
            continue;
        }
        compat.push_back({op.rot, t_grid[0], t_grid[1], t_grid[2]});
    }

    table.n_ops = static_cast<int>(compat.size());
    if (table.n_ops == 0) {
        return table;
    }

    // Second pass: build permutation table.
    const std::size_t total = static_cast<std::size_t>(table.n_ops)
                            * static_cast<std::size_t>(table.n_grid);
    table.permutations.resize(total);

    for (int s = 0; s < table.n_ops; ++s) {
        const auto& cop = compat[s];
        const auto& R = cop.rot;
        int* perm = table.permutations.data()
                   + static_cast<std::size_t>(s) * static_cast<std::size_t>(table.n_grid);

        for (int i = 0; i < nx; ++i) {
            for (int j = 0; j < ny; ++j) {
                for (int k = 0; k < nz; ++k) {
                    // (i', j', k') = R * (i, j, k) + t_grid, mod grid
                    const int ip = wrap_index(
                        R[0][0] * i + R[0][1] * j + R[0][2] * k + cop.tx, nx);
                    const int jp = wrap_index(
                        R[1][0] * i + R[1][1] * j + R[1][2] * k + cop.ty, ny);
                    const int kp = wrap_index(
                        R[2][0] * i + R[2][1] * j + R[2][2] * k + cop.tz, nz);
                    const int src = flat_index_3d(i, j, k, ny, nz);
                    const int dst = flat_index_3d(ip, jp, kp, ny, nz);
                    perm[src] = dst;
                }
            }
        }
    }
    return table;
}

void symmetrize_density_inplace(
    std::vector<double>& rho_r,
    const DensitySymmetryTable& table
) {
    if (table.n_ops <= 1) {
        // 0 or 1 operation (identity only) — nothing to average.
        return;
    }
    const int n_grid = table.n_grid;
    if (static_cast<int>(rho_r.size()) != n_grid) {
        throw std::runtime_error(
            "symmetrize_density_inplace: rho_r size does not match table.n_grid");
    }

    const double inv_n_ops = 1.0 / static_cast<double>(table.n_ops);
    std::vector<double> rho_sym(static_cast<std::size_t>(n_grid), 0.0);

    for (int s = 0; s < table.n_ops; ++s) {
        const int* perm = table.permutations.data()
                        + static_cast<std::size_t>(s) * static_cast<std::size_t>(n_grid);
        for (int g = 0; g < n_grid; ++g) {
            // rho_sym[g] += rho[R*g + t] (gather from symmetry image)
            rho_sym[g] += rho_r[perm[g]];
        }
    }
    for (int g = 0; g < n_grid; ++g) {
        rho_r[g] = rho_sym[g] * inv_n_ops;
    }
}

} // namespace materialdft
