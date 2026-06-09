#pragma once

#include "types.h"

#include <array>
#include <vector>

namespace materialdft {

struct KPoint {
    Vec3d frac;   // fractional coordinates in reciprocal basis units
    double weight;
};

std::vector<KPoint> monkhorst_pack_grid(
    const std::array<int, 3>& grid,
    const Vec3d& shift_frac = Vec3d{0.0, 0.0, 0.0}
);

std::vector<KPoint> gamma_centered_grid(
    const std::array<int, 3>& grid,
    const Vec3d& shift_frac = Vec3d{0.0, 0.0, 0.0}
);

} // namespace materialdft

