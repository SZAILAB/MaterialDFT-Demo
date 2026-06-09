#pragma once

#include "potcar_parser.h"
#include "pseudo_upf.h"

#include <filesystem>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>

namespace materialdft {

const PotcarDataset& select_potcar_dataset_for_element(
    const std::vector<PotcarDataset>& datasets,
    const std::string& element);

pybind11::list build_potcar_bridge_projector_diagnostics(const UpfPseudoData& pseudo);

bool request_prefers_paw(const pybind11::dict& request);

std::filesystem::path find_potcar_for_element(
    const pybind11::dict& request,
    const std::string& element);

std::filesystem::path find_upf_for_element(
    const pybind11::dict& request,
    const std::string& element);

} // namespace materialdft
