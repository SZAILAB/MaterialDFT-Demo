#pragma once

#include <vector>

namespace materialdft {

using PawRuntimeMatrix = std::vector<std::vector<double>>;
using PawRuntimeMatrixList = std::vector<PawRuntimeMatrix>;
using PawRuntimeMatrixHistory = std::vector<PawRuntimeMatrixList>;
using PawRuntimeChannelCouplingsBySpecies =
    std::vector<std::vector<std::vector<std::vector<double>>>>;

}  // namespace materialdft
