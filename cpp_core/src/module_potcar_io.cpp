#include "module_potcar_io.h"

#include "nonlocal.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace materialdft {
namespace {
std::string to_ascii_upper_local(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return value;
}
}

const materialdft::PotcarDataset& select_potcar_dataset_for_element(
    const std::vector<materialdft::PotcarDataset>& datasets,
    const std::string& element
) {
  if (datasets.empty()) {
    throw std::invalid_argument("select_potcar_dataset_for_element: empty POTCAR dataset list");
  }
  if (datasets.size() == 1) {
    return datasets.front();
  }
  const std::string wanted = to_ascii_upper_local(element);
  for (const auto& ds : datasets) {
    if (to_ascii_upper_local(ds.element) == wanted) {
      return ds;
    }
  }
  std::ostringstream oss;
  oss << "parsed POTCAR does not contain element=" << element << " among datasets:";
  for (const auto& ds : datasets) {
    oss << " " << ds.element;
  }
  throw std::runtime_error(oss.str());
}

py::list build_potcar_bridge_projector_diagnostics(const materialdft::UpfPseudoData& pseudo) {
  py::list out;
  if (pseudo.projector_beta_q.empty() || pseudo.projector_q_grid_bohr_inv.size() < 2) {
    return out;
  }

  materialdft::UpfPseudoData radial_only = pseudo;
  radial_only.projector_q_grid_bohr_inv.clear();
  radial_only.projector_beta_q.clear();
  const double q_max_bohr_inv = std::max(1e-8, pseudo.projector_q_grid_bohr_inv.back());
  const auto transformed_cache = materialdft::build_nonlocal_form_factor_cache(
      radial_only,
      q_max_bohr_inv,
      2048);

  for (int ip = 0; ip < pseudo.n_projectors; ++ip) {
    const auto& reciprocal = pseudo.projector_beta_q[static_cast<std::size_t>(ip)];
    double abs_max_reciprocal = 0.0;
    double abs_max_transformed = 0.0;
    double sq_diff = 0.0;
    double sq_reciprocal = 0.0;
    double lsq_num = 0.0;
    double lsq_den = 0.0;
    int first_nonzero_q_index = -1;
    double first_nonzero_q_bohr_inv = 0.0;
    double first_nonzero_reciprocal = 0.0;
    double first_nonzero_transformed = 0.0;
    for (std::size_t iq = 0; iq < pseudo.projector_q_grid_bohr_inv.size(); ++iq) {
      const double q_bohr_inv = pseudo.projector_q_grid_bohr_inv[iq];
      const double reciprocal_value = reciprocal[iq];
      const double transformed_value =
          materialdft::interpolate_projector_form_factor(transformed_cache, ip, q_bohr_inv);
      abs_max_reciprocal = std::max(abs_max_reciprocal, std::abs(reciprocal_value));
      abs_max_transformed = std::max(abs_max_transformed, std::abs(transformed_value));
      const double diff = transformed_value - reciprocal_value;
      sq_diff += diff * diff;
      sq_reciprocal += reciprocal_value * reciprocal_value;
      lsq_num += transformed_value * reciprocal_value;
      lsq_den += reciprocal_value * reciprocal_value;
      if (first_nonzero_q_index < 0 && std::abs(reciprocal_value) > 1e-10) {
        first_nonzero_q_index = static_cast<int>(iq);
        first_nonzero_q_bohr_inv = q_bohr_inv;
        first_nonzero_reciprocal = reciprocal_value;
        first_nonzero_transformed = transformed_value;
      }
    }
    py::dict item;
    item["projector_index"] = ip;
    item["l"] = pseudo.projector_l[static_cast<std::size_t>(ip)];
    item["q_grid_size"] = static_cast<int>(pseudo.projector_q_grid_bohr_inv.size());
    item["form_factor_abs_max_reciprocal"] = abs_max_reciprocal;
    item["form_factor_abs_max_transformed"] = abs_max_transformed;
    item["form_factor_rms_abs_diff"] =
        std::sqrt(sq_diff / static_cast<double>(pseudo.projector_q_grid_bohr_inv.size()));
    item["form_factor_rms_rel_diff"] =
        (sq_reciprocal > 1e-30) ? std::sqrt(sq_diff / sq_reciprocal) : 0.0;
    item["form_factor_lsq_scale_transformed_over_reciprocal"] =
        (lsq_den > 1e-30) ? (lsq_num / lsq_den) : 0.0;
    item["first_nonzero_q_index"] = first_nonzero_q_index;
    item["first_nonzero_q_bohr_inv"] = first_nonzero_q_bohr_inv;
    item["first_nonzero_reciprocal"] = first_nonzero_reciprocal;
    item["first_nonzero_transformed"] = first_nonzero_transformed;
    item["first_nonzero_ratio_transformed_over_reciprocal"] =
        (std::abs(first_nonzero_reciprocal) > 1e-30)
            ? (first_nonzero_transformed / first_nonzero_reciprocal)
            : 0.0;
    out.append(item);
  }
  return out;
}

bool request_prefers_paw(const py::dict& request) {
  bool has_upf_ref = false;
  bool has_potcar_ref = false;
  bool has_potcar_root_hint = false;

  if (request.contains("runtime_policy") && py::isinstance<py::dict>(request["runtime_policy"])) {
    py::dict runtime_policy = py::cast<py::dict>(request["runtime_policy"]);
    if (runtime_policy.contains("potential_mode") && py::isinstance<py::str>(runtime_policy["potential_mode"])) {
      const std::string mode = to_ascii_upper_local(py::cast<std::string>(runtime_policy["potential_mode"]));
      if (mode == "PAW") {
        return true;
      }
      if (mode == "NC_PP") {
        return false;
      }
    }
    if (runtime_policy.contains("potcar_root") && py::isinstance<py::str>(runtime_policy["potcar_root"])) {
      const std::string root = py::cast<std::string>(runtime_policy["potcar_root"]);
      if (!root.empty()) {
        has_potcar_root_hint = true;
      }
    }
    if (runtime_policy.contains("potcar_set") && py::isinstance<py::str>(runtime_policy["potcar_set"])) {
      const std::string set_name = py::cast<std::string>(runtime_policy["potcar_set"]);
      if (!set_name.empty()) {
        has_potcar_root_hint = true;
      }
    }
  }

  if (request.contains("resources") && py::isinstance<py::dict>(request["resources"])) {
    py::dict resources = py::cast<py::dict>(request["resources"]);
    if (resources.contains("potcar_by_element") && py::isinstance<py::dict>(resources["potcar_by_element"])) {
      py::dict by_element = py::cast<py::dict>(resources["potcar_by_element"]);
      if (py::len(by_element) > 0) {
        has_potcar_ref = true;
      }
    }
    if (resources.contains("potcar_path") && py::isinstance<py::str>(resources["potcar_path"])) {
      const std::string value = py::cast<std::string>(resources["potcar_path"]);
      if (!value.empty()) {
        has_potcar_ref = true;
      }
    }
    if (resources.contains("upf_by_element") && py::isinstance<py::dict>(resources["upf_by_element"])) {
      py::dict by_element = py::cast<py::dict>(resources["upf_by_element"]);
      if (py::len(by_element) > 0) {
        has_upf_ref = true;
      }
    }
    if (resources.contains("upf_path") && py::isinstance<py::str>(resources["upf_path"])) {
      const std::string value = py::cast<std::string>(resources["upf_path"]);
      if (!value.empty()) {
        has_upf_ref = true;
      }
    }
  }

  if (request.contains("input") && py::isinstance<py::dict>(request["input"])) {
    py::dict input = py::cast<py::dict>(request["input"]);
    if (input.contains("potentials") && py::isinstance<py::list>(input["potentials"])) {
      py::list potentials = py::cast<py::list>(input["potentials"]);
      for (const auto& item : potentials) {
        if (!py::isinstance<py::dict>(item)) {
          continue;
        }
        py::dict ref = py::cast<py::dict>(item);
        if (ref.contains("potcar_path") && py::isinstance<py::str>(ref["potcar_path"])) {
          const std::string value = py::cast<std::string>(ref["potcar_path"]);
          if (!value.empty()) {
            has_potcar_ref = true;
          }
        }
        if (ref.contains("upf_path") && py::isinstance<py::str>(ref["upf_path"])) {
          const std::string value = py::cast<std::string>(ref["upf_path"]);
          if (!value.empty()) {
            has_upf_ref = true;
          }
        }
      }
    }
  }

  if (has_potcar_ref) {
    return true;
  }
  if (has_upf_ref) {
    return false;
  }
  if (has_potcar_root_hint) {
    return true;
  }
  return false;
}

std::filesystem::path find_potcar_for_element(const py::dict& request, const std::string& element) {
  std::vector<std::filesystem::path> candidates;
  std::vector<std::string> tag_hints;
  std::filesystem::path source_case_dir;
  bool has_source_case_dir = false;

  if (request.contains("runtime_policy") && py::isinstance<py::dict>(request["runtime_policy"])) {
    py::dict runtime_policy = py::cast<py::dict>(request["runtime_policy"]);
    if (runtime_policy.contains("source_case_dir") && py::isinstance<py::str>(runtime_policy["source_case_dir"])) {
      source_case_dir = std::filesystem::path(py::cast<std::string>(runtime_policy["source_case_dir"]));
      has_source_case_dir = true;
    }
  }

  auto append_candidate = [&](const std::string& raw_path) {
    if (raw_path.empty()) {
      return;
    }
    const std::filesystem::path path = std::filesystem::path(raw_path);
    if (!path.is_absolute() && has_source_case_dir) {
      candidates.emplace_back(source_case_dir / path);
    }
    candidates.emplace_back(path);
  };

  if (request.contains("resources") && py::isinstance<py::dict>(request["resources"])) {
    py::dict resources = py::cast<py::dict>(request["resources"]);
    if (resources.contains("potcar_by_element") && py::isinstance<py::dict>(resources["potcar_by_element"])) {
      py::dict by_element = py::cast<py::dict>(resources["potcar_by_element"]);
      if (by_element.contains(py::str(element)) && py::isinstance<py::str>(by_element[py::str(element)])) {
        append_candidate(py::cast<std::string>(by_element[py::str(element)]));
      }
    }
    if (resources.contains("potcar_path") && py::isinstance<py::str>(resources["potcar_path"])) {
      append_candidate(py::cast<std::string>(resources["potcar_path"]));
    }
  }

  if (request.contains("input") && py::isinstance<py::dict>(request["input"])) {
    py::dict input = py::cast<py::dict>(request["input"]);
    if (input.contains("potentials") && py::isinstance<py::list>(input["potentials"])) {
      py::list potentials = py::cast<py::list>(input["potentials"]);
      for (const auto& item : potentials) {
        if (!py::isinstance<py::dict>(item)) {
          continue;
        }
        py::dict ref = py::cast<py::dict>(item);
        if (!ref.contains("element") || !py::isinstance<py::str>(ref["element"])) {
          continue;
        }
        if (py::cast<std::string>(ref["element"]) != element) {
          continue;
        }
        if (ref.contains("potcar_path") && py::isinstance<py::str>(ref["potcar_path"])) {
          append_candidate(py::cast<std::string>(ref["potcar_path"]));
        }
        if (ref.contains("tag") && py::isinstance<py::str>(ref["tag"])) {
          const std::string raw_tag = py::cast<std::string>(ref["tag"]);
          if (!raw_tag.empty()) {
            std::istringstream iss(raw_tag);
            std::string token;
            std::string last;
            while (iss >> token) {
              last = token;
            }
            if (!last.empty()) {
              tag_hints.push_back(last);
            }
          }
        }
      }
    }
  }

  if (request.contains("runtime_policy") && py::isinstance<py::dict>(request["runtime_policy"])) {
    py::dict runtime_policy = py::cast<py::dict>(request["runtime_policy"]);
    if (runtime_policy.contains("potcar_root") && py::isinstance<py::str>(runtime_policy["potcar_root"])) {
      std::filesystem::path root = std::filesystem::path(py::cast<std::string>(runtime_policy["potcar_root"]));
      if (runtime_policy.contains("potcar_set") && py::isinstance<py::str>(runtime_policy["potcar_set"])) {
        const std::filesystem::path set_candidate = root / py::cast<std::string>(runtime_policy["potcar_set"]);
        std::error_code ec_set;
        if (std::filesystem::exists(set_candidate, ec_set) && std::filesystem::is_directory(set_candidate, ec_set)) {
          root = set_candidate;
        }
      }
      for (const auto& tag : tag_hints) {
        candidates.emplace_back(root / tag / "POTCAR");
      }
      candidates.emplace_back(root / element / "POTCAR");
    }
  }

  for (const auto& candidate : candidates) {
    std::error_code ec;
    if (std::filesystem::exists(candidate, ec) && std::filesystem::is_regular_file(candidate, ec)) {
      return std::filesystem::absolute(candidate);
    }
  }

  std::ostringstream oss;
  oss << "missing POTCAR for element=" << element << "; searched paths:";
  for (const auto& candidate : candidates) {
    oss << " " << candidate.string();
  }
  throw std::runtime_error(oss.str());
}

std::filesystem::path find_upf_for_element(const py::dict& request, const std::string& element) {
  std::vector<std::filesystem::path> candidates;

  if (request.contains("resources") && py::isinstance<py::dict>(request["resources"])) {
    py::dict resources = py::cast<py::dict>(request["resources"]);
    if (resources.contains("upf_by_element") && py::isinstance<py::dict>(resources["upf_by_element"])) {
      py::dict by_element = py::cast<py::dict>(resources["upf_by_element"]);
      if (by_element.contains(py::str(element))) {
        candidates.emplace_back(py::cast<std::string>(by_element[py::str(element)]));
      }
    }
    if (resources.contains("upf_path") && py::isinstance<py::str>(resources["upf_path"])) {
      candidates.emplace_back(py::cast<std::string>(resources["upf_path"]));
    }
  }

  if (request.contains("runtime_policy") && py::isinstance<py::dict>(request["runtime_policy"])) {
    py::dict runtime_policy = py::cast<py::dict>(request["runtime_policy"]);
    if (runtime_policy.contains("upf_root") && py::isinstance<py::str>(runtime_policy["upf_root"])) {
      const std::filesystem::path root = py::cast<std::string>(runtime_policy["upf_root"]);
      candidates.emplace_back(root / (element + ".upf"));
    }
  }

  if (request.contains("input") && py::isinstance<py::dict>(request["input"])) {
    py::dict input = py::cast<py::dict>(request["input"]);
    if (input.contains("potentials") && py::isinstance<py::list>(input["potentials"])) {
      py::list potentials = py::cast<py::list>(input["potentials"]);
      for (const auto& item : potentials) {
        if (!py::isinstance<py::dict>(item)) {
          continue;
        }
        py::dict ref = py::cast<py::dict>(item);
        if (!ref.contains("element") || !py::isinstance<py::str>(ref["element"])) {
          continue;
        }
        if (py::cast<std::string>(ref["element"]) != element) {
          continue;
        }
        if (ref.contains("upf_path") && py::isinstance<py::str>(ref["upf_path"])) {
          candidates.emplace_back(py::cast<std::string>(ref["upf_path"]));
        }
      }
    }
  }

  candidates.emplace_back(std::filesystem::path("data") / "pseudopotentials" / "sg15" / (element + ".upf"));

  const std::filesystem::path source_path = std::filesystem::path(__FILE__).lexically_normal();
  const std::filesystem::path source_repo_root = source_path.parent_path().parent_path().parent_path();
  candidates.emplace_back(
      source_repo_root / "data" / "pseudopotentials" / "sg15" / (element + ".upf"));

  for (const auto& candidate : candidates) {
    std::error_code ec;
    if (std::filesystem::exists(candidate, ec) && std::filesystem::is_regular_file(candidate, ec)) {
      return std::filesystem::absolute(candidate);
    }
  }

  std::ostringstream oss;
  oss << "missing UPF for element=" << element << "; searched paths:";
  for (const auto& candidate : candidates) {
    oss << " " << candidate.string();
  }
  throw std::runtime_error(oss.str());
}


} // namespace materialdft
