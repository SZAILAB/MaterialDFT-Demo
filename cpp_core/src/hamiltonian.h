#pragma once

#include "fft3d.h"
#include "pw_basis.h"
#include "types.h"

#include <vector>

namespace materialdft {

std::vector<double> kinetic_diagonal_gamma(const PlaneWaveBasis& pw);

std::vector<Complex> apply_hamiltonian_t_local_gamma(
    const PlaneWaveBasis& pw,
    const std::vector<double>& kinetic_diag_ha,
    const std::vector<double>& v_local_r_ha,
    const std::vector<Complex>& psi_g
);

} // namespace materialdft

