#include "pw_basis.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace materialdft {

int next_smooth(int n) {
    if (n <= 2) return 2;
    if (n % 2 != 0) ++n;  // start from an even number
    while (true) {
        int m = n;
        while (m % 2 == 0) m /= 2;
        while (m % 3 == 0) m /= 3;
        while (m % 5 == 0) m /= 5;
        while (m % 7 == 0) m /= 7;
        if (m == 1) return n;
        n += 2;  // only check even numbers
    }
}

std::array<int, 3> estimate_axis_limits(
    const Lattice& lat,
    double gmax
) {
    std::array<int, 3> glims;
    const Mat3d inv_gt = inv3(transpose3(lat.G));
    constexpr double tol = 1e-12;
    for (int d = 0; d < 3; ++d) {
        const double col_norm = std::sqrt(
            inv_gt[d][0] * inv_gt[d][0]
            + inv_gt[d][1] * inv_gt[d][1]
            + inv_gt[d][2] * inv_gt[d][2]
        );
        const double xlim = col_norm * gmax;
        glims[d] = (xlim <= 0.0) ? 0 : static_cast<int>(std::ceil(xlim - tol));
    }
    return glims;
}

std::array<double, 3> estimate_axis_limit_reals(
    const Lattice& lat,
    double gmax
) {
    std::array<double, 3> glims;
    const Mat3d inv_gt = inv3(transpose3(lat.G));
    for (int d = 0; d < 3; ++d) {
        const double col_norm = std::sqrt(
            inv_gt[d][0] * inv_gt[d][0]
            + inv_gt[d][1] * inv_gt[d][1]
            + inv_gt[d][2] * inv_gt[d][2]
        );
        glims[d] = col_norm * gmax;
    }
    return glims;
}

PlaneWaveBasis PlaneWaveBasis::build(const Lattice& lat, double ecut_ha) {
    if (ecut_ha <= 0.0)
        throw std::invalid_argument("PlaneWaveBasis::build: ecut must be positive");

    PlaneWaveBasis pw;
    pw.lattice = lat;
    pw.ecut_ha = ecut_ha;

    // For wavefunction cutoff: ½|G|² ≤ Ecut → |G|² ≤ 2*Ecut → |G| ≤ √(2*Ecut)
    double gmax_wf = std::sqrt(2.0 * ecut_ha);
    double gmax_density = 2.0 * gmax_wf;

    // Estimate integer bounds for |B * g| <= gmax_density using
    // |g_i| <= ||(B^{-T})_i|| * gmax_density (DFTK-style bound).
    // This avoids underestimating FFT sizes for non-orthogonal cells.
    const std::array<int, 3> glims = estimate_axis_limits(lat, gmax_density);
    const std::array<int, 3> glims_wf = estimate_axis_limits(lat, gmax_wf);

    const std::array<double, 3> glims_wf_real = estimate_axis_limit_reals(lat, gmax_wf);
    for (int d = 0; d < 3; ++d) {
        const int soft_min = std::max(
            3,
            static_cast<int>(std::ceil(3.0 * std::max(glims_wf_real[d], 1.0) - 1e-12))
        );
        pw.fft_size_soft[d] = next_smooth(soft_min);
        pw.fft_size_fine[d] = next_smooth(2 * pw.fft_size_soft[d]);
        pw.fft_size[d] = pw.fft_size_fine[d];
    }

    // Enumerate G-vectors satisfying wavefunction cutoff: ½|G_cart|² ≤ Ecut
    // Iterate over all Miller indices within the density grid bounds.
    // The FFT-compatible range is [-N/2, ..., (N-1)/2] per dimension,
    // but for G-vector enumeration we use the wider glims range.
    for (int i = -glims[0]; i <= glims[0]; ++i) {
        for (int j = -glims[1]; j <= glims[1]; ++j) {
            for (int k = -glims[2]; k <= glims[2]; ++k) {
                Vec3i gint = {i, j, k};
                Vec3d gcart = matvec(lat.G, gint);
                double ke = 0.5 * norm2(gcart); // kinetic energy ½|G|²
                if (ke <= ecut_ha) {
                    pw.gvecs.push_back(gint);
                }
            }
        }
    }

    pw.n_pw = static_cast<int>(pw.gvecs.size());
    return pw;
}

PlaneWaveBasis build_pw_basis_superset(
    const Lattice& lat,
    double ecut_ha,
    const std::vector<Vec3d>& kpoints_frac
) {
    if (ecut_ha <= 0.0)
        throw std::invalid_argument("build_pw_basis_superset: ecut must be positive");
    if (kpoints_frac.empty())
        throw std::invalid_argument("build_pw_basis_superset: at least one k-point required");

    PlaneWaveBasis pw;
    pw.lattice = lat;
    pw.ecut_ha = ecut_ha;

    // Compute maximum |k_cart| across all k-points
    double k_max_cart = 0.0;
    for (const auto& k_frac : kpoints_frac) {
        const Vec3d k_cart = matvec(lat.G, k_frac);
        const double k_norm = std::sqrt(norm2(k_cart));
        if (k_norm > k_max_cart) k_max_cart = k_norm;
    }

    // Superset criterion: G is included if there exists a k such that ½|G+k|² ≤ Ecut.
    // Conservative bound: |G_cart| ≤ sqrt(2*Ecut) + k_max_cart
    const double gmax_wf = std::sqrt(2.0 * ecut_ha);
    const double gmax_superset = gmax_wf + k_max_cart;
    const double gmax_density = 2.0 * gmax_wf;

    // FFT grid sized for density (same as standard build — does NOT depend on k)
    const std::array<double, 3> glims_wf_real = estimate_axis_limit_reals(lat, gmax_wf);
    for (int d = 0; d < 3; ++d) {
        const int soft_min = std::max(
            3,
            static_cast<int>(std::ceil(3.0 * std::max(glims_wf_real[d], 1.0) - 1e-12))
        );
        pw.fft_size_soft[d] = next_smooth(soft_min);
        pw.fft_size_fine[d] = next_smooth(2 * pw.fft_size_soft[d]);
        pw.fft_size[d] = pw.fft_size_fine[d];
    }

    // Enumerate G-vectors using superset bounds
    const std::array<int, 3> glims = estimate_axis_limits(lat, std::max(gmax_density, gmax_superset));
    for (int i = -glims[0]; i <= glims[0]; ++i) {
        for (int j = -glims[1]; j <= glims[1]; ++j) {
            for (int k = -glims[2]; k <= glims[2]; ++k) {
                Vec3i gint = {i, j, k};
                Vec3d gcart = matvec(lat.G, gint);
                // Include G if ½|G+k|² ≤ Ecut for ANY k-point
                bool active = false;
                for (const auto& k_frac : kpoints_frac) {
                    const Vec3d k_cart = matvec(lat.G, k_frac);
                    const Vec3d gk{gcart[0]+k_cart[0], gcart[1]+k_cart[1], gcart[2]+k_cart[2]};
                    if (0.5 * norm2(gk) <= ecut_ha) {
                        active = true;
                        break;
                    }
                }
                if (active) {
                    pw.gvecs.push_back(gint);
                }
            }
        }
    }

    pw.n_pw = static_cast<int>(pw.gvecs.size());
    return pw;
}

std::vector<KPointPWMapping> build_kpoint_pw_mappings(
    const PlaneWaveBasis& superset,
    const std::vector<Vec3d>& kpoints_frac,
    const std::array<int, 3>& fft_size
) {
    const int nx = fft_size[0];
    const int ny = fft_size[1];
    const int nz = fft_size[2];
    std::vector<KPointPWMapping> mappings;
    mappings.reserve(kpoints_frac.size());

    for (const auto& k_frac : kpoints_frac) {
        const Vec3d k_cart = matvec(superset.lattice.G, k_frac);
        KPointPWMapping m;
        for (int ig = 0; ig < superset.n_pw; ++ig) {
            const Vec3d g_cart = matvec(superset.lattice.G, superset.gvecs[static_cast<std::size_t>(ig)]);
            const Vec3d gk{g_cart[0]+k_cart[0], g_cart[1]+k_cart[1], g_cart[2]+k_cart[2]};
            if (0.5 * norm2(gk) <= superset.ecut_ha) {
                m.compact_to_super.push_back(ig);
                // Compute flat FFT index
                const auto& g = superset.gvecs[static_cast<std::size_t>(ig)];
                const int ix = ((g[0] % nx) + nx) % nx;
                const int iy = ((g[1] % ny) + ny) % ny;
                const int iz = ((g[2] % nz) + nz) % nz;
                m.compact_to_flat.push_back(ix * ny * nz + iy * nz + iz);
            }
        }
        m.n_pw_k = static_cast<int>(m.compact_to_super.size());
        mappings.push_back(std::move(m));
    }
    return mappings;
}

PlaneWaveBasis build_kpoint_pw_basis(
    const PlaneWaveBasis& superset,
    const KPointPWMapping& mapping
) {
    PlaneWaveBasis pw_k;
    pw_k.lattice = superset.lattice;
    pw_k.ecut_ha = superset.ecut_ha;
    pw_k.fft_size = superset.fft_size;
    pw_k.fft_size_soft = superset.fft_size_soft;
    pw_k.fft_size_fine = superset.fft_size_fine;
    pw_k.gvecs.reserve(static_cast<std::size_t>(mapping.n_pw_k));
    for (int idx : mapping.compact_to_super) {
        pw_k.gvecs.push_back(superset.gvecs[static_cast<std::size_t>(idx)]);
    }
    pw_k.n_pw = mapping.n_pw_k;
    return pw_k;
}

} // namespace materialdft
