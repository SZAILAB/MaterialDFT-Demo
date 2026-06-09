#pragma once

#include <filesystem>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

namespace materialdft {

std::optional<std::filesystem::path> resolve_oszicar_path_from_env();

void write_oszicar_header(std::ostream& out);

void append_oszicar_iteration(
    std::ostream& out,
    int electronic_step,
    double total_energy_ev,
    double energy_change_ev,
    double eval_change_ev,
    int ncg,
    double rms,
    bool has_density_rms = false,
    double density_rms = 0.0);

void append_oszicar_summary(
    std::ostream& out,
    double free_energy_ev,
    double zero_temp_energy_ev,
    double energy_change_ev);

void maybe_initialize_incremental_oszicar();

void maybe_append_incremental_oszicar_iteration(
    int electronic_step,
    double total_energy_ev,
    double energy_change_ev,
    double eval_change_ev,
    int ncg,
    double rms,
    bool has_density_rms = false,
    double density_rms = 0.0);

void write_oszicar_from_histories(
    const std::filesystem::path& output_path,
    const std::vector<double>& free_energy_history_ha,
    const std::vector<double>& e_band_raw_history_ha,
    const std::vector<double>& eval_change_history_ha,
    const std::vector<double>& residual_history_inf,
    const std::vector<double>& wave_rms_history_ha,
    const std::vector<int>& has_density_rms_history,
    const std::vector<double>& density_rms_history,
    const std::vector<int>& ncg_history,
    int iterations,
    double final_free_energy_ha,
    double final_zero_temp_energy_ha,
    double final_summary_delta_ha);

}  // namespace materialdft
