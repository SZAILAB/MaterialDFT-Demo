#pragma once

#include "types.h"

#include <cstddef>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace materialdft {

struct Vec3iHash {
    std::size_t operator()(const Vec3i& v) const noexcept {
        const std::hash<int> h;
        std::size_t seed = h(v[0]);
        seed ^= h(v[1]) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        seed ^= h(v[2]) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        return seed;
    }
};

using GToFlatMap = std::unordered_map<Vec3i, int, Vec3iHash>;

inline int wrap_index(int g, int n) {
    int x = g % n;
    if (x < 0) {
        x += n;
    }
    return x;
}

inline int signed_miller_from_fft_index(int i, int n) {
    return (i <= n / 2) ? i : i - n;
}

inline int flat_index_3d(int i, int j, int k, int ny, int nz) {
    return (i * ny + j) * nz + k;
}

inline GToFlatMap make_g_to_flat_map(
    const std::vector<Vec3i>& gvecs,
    int nx,
    int ny,
    int nz
) {
    GToFlatMap out;
    out.reserve(gvecs.size());
    for (const auto& g : gvecs) {
        const int ix = wrap_index(g[0], nx);
        const int iy = wrap_index(g[1], ny);
        const int iz = wrap_index(g[2], nz);
        out[g] = flat_index_3d(ix, iy, iz, ny, nz);
    }
    return out;
}

inline std::vector<Complex> scatter_pw_to_full_grid(
    const std::vector<Complex>& psi_g_pw,
    const std::vector<Vec3i>& gvecs,
    const GToFlatMap& g_to_flat,
    int n_grid
) {
    if (psi_g_pw.size() != gvecs.size()) {
        throw std::invalid_argument("scatter_pw_to_full_grid: psi_g_pw size mismatch with gvecs");
    }

    std::vector<Complex> full(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    for (std::size_t i = 0; i < gvecs.size(); ++i) {
        const auto it = g_to_flat.find(gvecs[i]);
        if (it == g_to_flat.end()) {
            throw std::runtime_error("scatter_pw_to_full_grid: missing G index map entry");
        }
        full[static_cast<std::size_t>(it->second)] = psi_g_pw[i];
    }
    return full;
}

} // namespace materialdft
