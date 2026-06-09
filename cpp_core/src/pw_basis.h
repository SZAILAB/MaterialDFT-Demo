#pragma once

#include "lattice.h"
#include <vector>

namespace materialdft {

/// Plane-wave basis set for a given lattice and energy cutoff.
/// Gamma-only: k = (0,0,0).
struct PlaneWaveBasis {
    Lattice lattice;
    double ecut_ha;                // kinetic energy cutoff in Hartree
    std::vector<Vec3i> gvecs;     // G-vectors (integer Miller indices)
    int n_pw;                      // number of plane waves = gvecs.size()
    std::array<int, 3> fft_size;       // Fine FFT grid dimensions (Nx, Ny, Nz)
    std::array<int, 3> fft_size_soft;  // Coarse / soft FFT grid dimensions
    std::array<int, 3> fft_size_fine;  // Explicit fine-grid alias for output/debug

    /// Build the basis: enumerate G-vectors satisfying ½|G_cart|² ≤ ecut_ha,
    /// determine coarse/fine FFT grids, and sort G-vectors.
    static PlaneWaveBasis build(const Lattice& lat, double ecut_ha);
};

/// Per-k-point G-vector mapping: identifies which G vectors from a superset
/// basis are active for a specific k-point (½|G+k|² ≤ Ecut).
struct KPointPWMapping {
    int n_pw_k = 0;                      // Number of active G-vectors for this k-point
    std::vector<int> compact_to_super;   // compact_idx → superset gvec index
    std::vector<int> compact_to_flat;    // compact_idx → FFT flat index
};

/// Build a superset PlaneWaveBasis that contains ALL G-vectors needed by any
/// of the given k-points. For each k, a G is needed if ½|G+k_cart|² ≤ Ecut.
/// The FFT grid is sized the same as the standard (k=0) build.
PlaneWaveBasis build_pw_basis_superset(
    const Lattice& lat,
    double ecut_ha,
    const std::vector<Vec3d>& kpoints_frac
);

/// Build per-k mappings from a superset basis. For each k-point, identifies
/// which G-vectors satisfy ½|G+k|² ≤ Ecut and builds compact index mappings.
/// The flat indices map into an FFT grid of dimensions fft_size.
std::vector<KPointPWMapping> build_kpoint_pw_mappings(
    const PlaneWaveBasis& superset,
    const std::vector<Vec3d>& kpoints_frac,
    const std::array<int, 3>& fft_size
);

/// Build a per-k PlaneWaveBasis from a superset and mapping.
/// Shares lattice/ecut/fft_size but has only the active gvecs.
PlaneWaveBasis build_kpoint_pw_basis(
    const PlaneWaveBasis& superset,
    const KPointPWMapping& mapping
);

/// Estimate per-axis integer G-vector limits for a given Gmax.
std::array<int, 3> estimate_axis_limits(
    const Lattice& lat,
    double gmax
);

/// Round up n to next integer that is a product of small primes {2,3,5}.
int next_smooth(int n);

} // namespace materialdft
