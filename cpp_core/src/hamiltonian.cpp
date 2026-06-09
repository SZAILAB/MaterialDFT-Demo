#include "hamiltonian.h"
#include "pw_index.h"

#include <stdexcept>

namespace materialdft {

std::vector<double> kinetic_diagonal_gamma(const PlaneWaveBasis& pw) {
    std::vector<double> diag;
    diag.resize(pw.gvecs.size());
    for (std::size_t i = 0; i < pw.gvecs.size(); ++i) {
        const Vec3d gcart = matvec(pw.lattice.G, pw.gvecs[i]);
        diag[i] = 0.5 * norm2(gcart);
    }
    return diag;
}

std::vector<Complex> apply_hamiltonian_t_local_gamma(
    const PlaneWaveBasis& pw,
    const std::vector<double>& kinetic_diag_ha,
    const std::vector<double>& v_local_r_ha,
    const std::vector<Complex>& psi_g
) {
    if (psi_g.size() != pw.gvecs.size()) {
        throw std::invalid_argument("apply_hamiltonian_t_local_gamma: psi_g size mismatch with PW basis");
    }
    if (kinetic_diag_ha.size() != pw.gvecs.size()) {
        throw std::invalid_argument("apply_hamiltonian_t_local_gamma: kinetic diagonal size mismatch with PW basis");
    }

    const int nx = pw.fft_size[0];
    const int ny = pw.fft_size[1];
    const int nz = pw.fft_size[2];
    const int n_grid = nx * ny * nz;
    if (static_cast<int>(v_local_r_ha.size()) != n_grid) {
        throw std::invalid_argument("apply_hamiltonian_t_local_gamma: v_local_r size mismatch with FFT grid");
    }

    const auto g_to_flat = make_g_to_flat_map(pw.gvecs, nx, ny, nz);

    std::vector<Complex> psi_full(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    for (std::size_t i = 0; i < pw.gvecs.size(); ++i) {
        const auto it = g_to_flat.find(pw.gvecs[i]);
        if (it == g_to_flat.end()) {
            throw std::runtime_error("apply_hamiltonian_t_local_gamma: failed to map G vector to FFT index");
        }
        psi_full[static_cast<std::size_t>(it->second)] = psi_g[i];
    }

    FFT3D fft(nx, ny, nz);
    std::vector<Complex> psi_r(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> vpsi_r(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> vpsi_full(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});

    fft.backward(psi_full.data(), psi_r.data());
    for (int i = 0; i < n_grid; ++i) {
        vpsi_r[static_cast<std::size_t>(i)] = v_local_r_ha[static_cast<std::size_t>(i)] * psi_r[static_cast<std::size_t>(i)];
    }
    fft.forward(vpsi_r.data(), vpsi_full.data());

    std::vector<Complex> out(pw.gvecs.size(), Complex{0.0, 0.0});
    for (std::size_t i = 0; i < pw.gvecs.size(); ++i) {
        const auto it = g_to_flat.find(pw.gvecs[i]);
        if (it == g_to_flat.end()) {
            throw std::runtime_error("apply_hamiltonian_t_local_gamma: failed to map G vector on unpack");
        }
        out[i] = kinetic_diag_ha[i] * psi_g[i] + vpsi_full[static_cast<std::size_t>(it->second)];
    }
    return out;
}

} // namespace materialdft
