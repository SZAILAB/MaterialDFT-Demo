#pragma once

#include "types.h"

#include <array>
#include <string>
#include <vector>

namespace materialdft {

struct ParsedKpoints {
  std::vector<Vec3d> frac;
  std::vector<double> weights;
  std::string scheme;
  std::array<int, 3> grid{1, 1, 1};
  Vec3d shift{0.0, 0.0, 0.0};
};

} // namespace materialdft
