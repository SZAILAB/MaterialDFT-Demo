#include "paw_onsite_hamiltonian_runtime.h"

#include "paw_energy_terms.h"
#include "paw_one_center.h"
#include "paw_overlap_runtime.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace materialdft {
namespace {

bool is_real_one_center_occupancy_source(const std::string& source) {
  return source == "initial_atomic_one_center_occupancy"
      || source == "runtime_augmentation_one_center_occupancy"
      || source == "mixed_runtime_augmentation_one_center_occupancy"
      || source == "mixed_runtime_augmentation_one_center_LM_occupancy";
}

bool flat_occupancy_buffers_complete(
    const std::vector<std::vector<double>>& buffers,
    const std::vector<int>& atom_species,
    const std::vector<PawSpeciesRadialRuntimeData>& species_data,
    bool channel_layout) {
  if (buffers.size() != atom_species.size() || buffers.empty()) {
    return false;
  }
  for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
    const int is = atom_species[ia];
    if (is < 0 || is >= static_cast<int>(species_data.size())) {
      return false;
    }
    const int dim = channel_layout
        ? static_cast<int>(species_data[static_cast<std::size_t>(is)].channel_to_projector.size())
        : static_cast<int>(species_data[static_cast<std::size_t>(is)].qij_radial_profiles.size());
    if (dim <= 0
        || static_cast<int>(buffers[ia].size()) < dim * dim) {
      return false;
    }
  }
  return true;
}

bool flat_projection_density_moment_buffers_complete(
    const std::vector<std::vector<double>>& buffers,
    const std::vector<int>& atom_species,
    const std::vector<PawSpeciesRadialRuntimeData>& species_data) {
  if (buffers.size() != atom_species.size() || buffers.empty()) {
    return false;
  }
  for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
    const int is = atom_species[ia];
    if (is < 0 || is >= static_cast<int>(species_data.size())) {
      return false;
    }
    const int expected =
        onsite_density_moment_carrier_size(species_data[static_cast<std::size_t>(is)]);
    if (expected <= 0 || static_cast<int>(buffers[ia].size()) < expected) {
      return false;
    }
  }
  return true;
}

std::vector<std::vector<double>> compose_symmetric_paw_onsite_hamiltonian_terms(
    const std::vector<std::vector<double>>& base_terms,
    const std::vector<std::vector<double>>& runtime_integral_terms,
    const std::vector<std::vector<double>>& one_center_response_terms,
    const char* context) {
  if (runtime_integral_terms.size() != base_terms.size()
      || one_center_response_terms.size() != base_terms.size()) {
    throw std::runtime_error(std::string(context) + ": PAW Dij term row mismatch");
  }
  auto out = base_terms;
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (runtime_integral_terms[i].size() != out[i].size()
        || one_center_response_terms[i].size() != out[i].size()) {
      throw std::runtime_error(std::string(context) + ": PAW Dij term column mismatch");
    }
    for (std::size_t j = 0; j < out[i].size(); ++j) {
      out[i][j] += runtime_integral_terms[i][j] + one_center_response_terms[i][j];
    }
  }
  for (std::size_t i = 0; i < out.size(); ++i) {
    for (std::size_t j = i + 1; j < out.size() && j < out[i].size(); ++j) {
      if (i >= out[j].size()) {
        continue;
      }
      const double sym = 0.5 * (out[i][j] + out[j][i]);
      out[i][j] = sym;
      out[j][i] = sym;
    }
  }
  return out;
}

}  // namespace

PawBuildOpsCallback make_paw_onsite_hamiltonian_build_ops_callback(
    PawOnsiteHamiltonianRuntimeConfig config,
    PawOnsiteHamiltonianRuntimeState state) {
  return [config = std::move(config), state = std::move(state)](
      const std::vector<double>& v_eff_r_ev,
      int scf_iteration,
      std::vector<materialdft::NonlocalMatvecOp>* h_nonlocal_ops_by_k_out,
      std::vector<materialdft::NonlocalMatvecOp>* overlap_ops_by_k_out,
      double* dij_update_abs_max,
      double* dij_symmetry_max_abs,
      double* paw_dc_left_ha,
      double* paw_dc_right_ha) {
    const auto& base_pseudos = config.base_pseudos;
    const auto& paw_d0_capture = config.paw_d0_capture;
    const auto& paw_species_radial_capture = config.paw_species_radial_capture;
    const auto& paw_overlap_ops_capture = config.paw_overlap_ops_capture;
    const auto& pw_capture = config.pw_capture;
    const auto& kpoint_pw_mappings_capture = config.kpoint_pw_mappings_capture;
    const auto& atom_species_capture = config.atom_species_capture;
    const auto& atom_pos_capture = config.atom_pos_capture;
    const auto& atom_interp_capture = config.atom_interp_capture;
    const auto& species_atom_indices_capture = config.species_atom_indices_capture;
    const auto& kpoints_capture = config.kpoints_capture;
    const auto& h_caches_capture = config.h_caches_capture;
    const auto& initial_rho_r_capture = config.initial_rho_r_capture;
    const auto& xc_functional_buildops_capture = config.xc_functional_buildops_capture;
    const auto& pawaedc_core_xc_shift_source_buildops_capture =
        config.pawaedc_core_xc_shift_source_buildops_capture;
    const bool paw_enable_dij_update_capture = config.paw_enable_dij_update_capture;
    const bool paw_enable_overlap_capture = config.paw_enable_overlap_capture;
    (void)initial_rho_r_capture;
    const auto& paw_last_atom_veff_stddev = state.paw_last_atom_veff_stddev;
    const auto& paw_last_dij_trace_d0_total = state.paw_last_dij_trace_d0_total;
    const auto& paw_last_dij_trace_runtime_total = state.paw_last_dij_trace_runtime_total;
    const auto& paw_last_dij_trace_delta_total = state.paw_last_dij_trace_delta_total;
    const auto& paw_last_dij_frob_d0_total = state.paw_last_dij_frob_d0_total;
    const auto& paw_last_dij_frob_runtime_total = state.paw_last_dij_frob_runtime_total;
    const auto& paw_last_dij_frob_delta_total = state.paw_last_dij_frob_delta_total;
    const auto& paw_last_dij_abs_max_runtime = state.paw_last_dij_abs_max_runtime;
    const auto& paw_last_dij_abs_max_delta = state.paw_last_dij_abs_max_delta;
    const auto& paw_last_dij_trace_d0_by_species = state.paw_last_dij_trace_d0_by_species;
    const auto& paw_last_dij_trace_runtime_by_species = state.paw_last_dij_trace_runtime_by_species;
    const auto& paw_last_dij_trace_delta_by_species = state.paw_last_dij_trace_delta_by_species;
    const auto& paw_last_dij_frob_delta_by_species = state.paw_last_dij_frob_delta_by_species;
    const auto& paw_last_dij_trace_runtime_history = state.paw_last_dij_trace_runtime_history;
    const auto& paw_last_dij_trace_delta_history = state.paw_last_dij_trace_delta_history;
    const auto& paw_last_dij_frob_delta_history = state.paw_last_dij_frob_delta_history;
    const auto& paw_last_dij_abs_max_delta_history = state.paw_last_dij_abs_max_delta_history;
    const auto& paw_last_dij_runtime_by_species = state.paw_last_dij_runtime_by_species;
    const auto& paw_last_dij_runtime_by_atom = state.paw_last_dij_runtime_by_atom;
    const auto& paw_last_dij_integral_by_atom = state.paw_last_dij_integral_by_atom;
    const auto& paw_last_dij_runtime_channels_by_atom = state.paw_last_dij_runtime_channels_by_atom;
    const auto& paw_last_dij_integral_channels_by_atom = state.paw_last_dij_integral_channels_by_atom;
    const auto& paw_last_onsite_hamiltonian_correction_channels_by_atom = state.paw_last_onsite_hamiltonian_correction_channels_by_atom;
    const auto& paw_last_dij_ref_channels_by_species = state.paw_last_dij_ref_channels_by_species;
    const auto& paw_onsite_hamiltonian_matrix_history_scf_steps =
        state.paw_onsite_hamiltonian_matrix_history_scf_steps;
    const auto& paw_onsite_hamiltonian_runtime_channels_by_atom_history =
        state.paw_onsite_hamiltonian_runtime_channels_by_atom_history;
    const auto& paw_onsite_hamiltonian_integral_channels_by_atom_history =
        state.paw_onsite_hamiltonian_integral_channels_by_atom_history;
    const auto& paw_onsite_hamiltonian_correction_channels_by_atom_history =
        state.paw_onsite_hamiltonian_correction_channels_by_atom_history;
    const auto& paw_last_onsite_atom_rho_matrix_with_ref_flat =
        state.paw_last_onsite_atom_rho_matrix_with_ref_flat;
    const auto& paw_last_onsite_atom_rho_channel_with_ref_flat =
        state.paw_last_onsite_atom_rho_channel_with_ref_flat;
    const auto& paw_last_onsite_atom_rho_lm_with_ref_flat =
        state.paw_last_onsite_atom_rho_lm_with_ref_flat;
    const auto& paw_last_one_center_occupancy_source =
        state.paw_last_one_center_occupancy_source;
    const auto& paw_last_one_center_occupancy_generation =
        state.paw_last_one_center_occupancy_generation;
    const auto& paw_hamiltonian_atom_rho_matrix_with_ref_flat =
        state.paw_hamiltonian_atom_rho_matrix_with_ref_flat;
    const auto& paw_hamiltonian_atom_rho_channel_with_ref_flat =
        state.paw_hamiltonian_atom_rho_channel_with_ref_flat;
    const auto& paw_hamiltonian_atom_rho_lm_with_ref_flat =
        state.paw_hamiltonian_atom_rho_lm_with_ref_flat;
    const auto& paw_hamiltonian_outcar_dc_terms = state.paw_hamiltonian_outcar_dc_terms;
    const auto& paw_hamiltonian_outcar_dc_available = state.paw_hamiltonian_outcar_dc_available;
    const auto& paw_hamiltonian_outcar_dc_occupancy_source =
        state.paw_hamiltonian_outcar_dc_occupancy_source;
    const auto& paw_hamiltonian_outcar_dc_left_history =
        state.paw_hamiltonian_outcar_dc_left_history;
    const auto& paw_hamiltonian_outcar_dc_right_history =
        state.paw_hamiltonian_outcar_dc_right_history;

if (!h_nonlocal_ops_by_k_out || !overlap_ops_by_k_out) {
  throw std::invalid_argument("PAW build_ops callback: null output pointer");
}
if (v_eff_r_ev.empty()) {
  throw std::invalid_argument("PAW build_ops callback: empty effective potential");
}
const int n_grid = pw_capture.fft_size[0] * pw_capture.fft_size[1] * pw_capture.fft_size[2];
if (static_cast<int>(v_eff_r_ev.size()) != n_grid) {
  throw std::invalid_argument(
      "PAW build_ops callback: effective potential size mismatch with FFT grid");
}
const double dv = pw_capture.lattice.volume / static_cast<double>(n_grid);

std::vector<materialdft::UpfPseudoData> runtime_pseudos = base_pseudos;
std::vector<std::vector<std::vector<std::vector<double>>>> atom_channel_coupling_by_species(
    runtime_pseudos.size());
double update_max = 0.0;
double symmetry_max = 0.0;
double atom_veff_stddev_max = 0.0;
double dij_trace_d0_total = 0.0;
double dij_trace_runtime_total = 0.0;
double dij_trace_delta_total = 0.0;
double dij_frob_d0_total = 0.0;
double dij_frob_runtime_total = 0.0;
double dij_frob_delta_total = 0.0;
double dij_abs_max_runtime = 0.0;
double dij_abs_max_delta = 0.0;
paw_last_dij_trace_d0_by_species->assign(runtime_pseudos.size(), 0.0);
paw_last_dij_trace_runtime_by_species->assign(runtime_pseudos.size(), 0.0);
paw_last_dij_trace_delta_by_species->assign(runtime_pseudos.size(), 0.0);
paw_last_dij_frob_delta_by_species->assign(runtime_pseudos.size(), 0.0);
paw_last_dij_runtime_by_species->assign(runtime_pseudos.size(), {});
paw_last_dij_runtime_by_atom->assign(atom_species_capture.size(), {});
paw_last_dij_integral_by_atom->assign(atom_species_capture.size(), {});
paw_last_dij_runtime_channels_by_atom->assign(atom_species_capture.size(), {});
paw_last_dij_integral_channels_by_atom->assign(atom_species_capture.size(), {});
paw_last_onsite_hamiltonian_correction_channels_by_atom->assign(atom_species_capture.size(), {});
paw_last_dij_ref_channels_by_species->assign(runtime_pseudos.size(), {});
if (paw_last_onsite_atom_rho_matrix_with_ref_flat->size()
    != atom_species_capture.size()) {
  paw_last_onsite_atom_rho_matrix_with_ref_flat->resize(
      atom_species_capture.size());
}
if (paw_last_onsite_atom_rho_channel_with_ref_flat->size()
    != atom_species_capture.size()) {
  paw_last_onsite_atom_rho_channel_with_ref_flat->resize(
      atom_species_capture.size());
}
if (paw_last_onsite_atom_rho_lm_with_ref_flat->size()
    != atom_species_capture.size()) {
  paw_last_onsite_atom_rho_lm_with_ref_flat->resize(
      atom_species_capture.size());
}
paw_hamiltonian_atom_rho_matrix_with_ref_flat->assign(
    atom_species_capture.size(),
    std::vector<double>{});
paw_hamiltonian_atom_rho_channel_with_ref_flat->assign(
    atom_species_capture.size(),
    std::vector<double>{});
paw_hamiltonian_atom_rho_lm_with_ref_flat->assign(
    atom_species_capture.size(),
    std::vector<double>{});
*paw_hamiltonian_outcar_dc_terms = PawOutcarDoubleCountingTerms{};
*paw_hamiltonian_outcar_dc_available = false;
*paw_hamiltonian_outcar_dc_occupancy_source = "unavailable";
const bool one_center_occupancy_available =
    paw_last_one_center_occupancy_source
    && paw_last_one_center_occupancy_generation
    && *paw_last_one_center_occupancy_generation > 0
    && is_real_one_center_occupancy_source(*paw_last_one_center_occupancy_source);
const auto build_atom_channel_coupling =
    [](const std::vector<std::vector<double>>& dij_matrix,
       const PawSpeciesRadialRuntimeData& species_data) {
      const int nproj = static_cast<int>(dij_matrix.size());
      if (static_cast<int>(species_data.projector_l.size()) != nproj) {
        throw std::runtime_error(
            "PAW build_ops callback: projector_l size mismatch for atom Dij");
      }
      for (const auto& row : dij_matrix) {
        if (static_cast<int>(row.size()) != nproj) {
          throw std::runtime_error(
              "PAW build_ops callback: atom Dij matrix must be square");
        }
      }
      const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
      if (static_cast<int>(species_data.channel_to_m.size()) != n_channels) {
        throw std::runtime_error(
            "PAW build_ops callback: channel_to_projector/channel_to_m size mismatch");
      }
      std::vector<std::vector<double>> coupling(
          static_cast<std::size_t>(n_channels),
          std::vector<double>(static_cast<std::size_t>(n_channels), 0.0));
      for (int ia = 0; ia < n_channels; ++ia) {
        const int ip_a =
            species_data.channel_to_projector[static_cast<std::size_t>(ia)];
        if (ip_a < 0 || ip_a >= nproj) {
          throw std::runtime_error(
              "PAW build_ops callback: channel_to_projector index out of range");
        }
        const int l_a = species_data.projector_l[static_cast<std::size_t>(ip_a)];
        const int m_a = species_data.channel_to_m[static_cast<std::size_t>(ia)];
        for (int ib = 0; ib < n_channels; ++ib) {
          const int ip_b =
              species_data.channel_to_projector[static_cast<std::size_t>(ib)];
          if (ip_b < 0 || ip_b >= nproj) {
            throw std::runtime_error(
                "PAW build_ops callback: channel_to_projector index out of range");
          }
          const int l_b = species_data.projector_l[static_cast<std::size_t>(ip_b)];
          const int m_b = species_data.channel_to_m[static_cast<std::size_t>(ib)];
          if (l_a != l_b || m_a != m_b) {
            continue;
          }
          coupling[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] =
              dij_matrix[static_cast<std::size_t>(ip_a)][static_cast<std::size_t>(ip_b)];
        }
      }
      return coupling;
    };
for (std::size_t is = 0; is < runtime_pseudos.size(); ++is) {
  const auto& d0 = paw_d0_capture[is];
  const auto& species_data = paw_species_radial_capture[is];
  const auto& species_atoms = species_atom_indices_capture[is];
  const int nproj = static_cast<int>(d0.size());
  if (static_cast<int>(species_data.qij_radial_profiles.size()) != nproj) {
    throw std::runtime_error("PAW build_ops callback: species Qij(r) size mismatch");
  }
  const auto d0_channels = expand_projector_matrix_to_channels(
      d0,
      species_data,
      "PAW build_ops callback: D0 channel expansion");
  (*paw_last_dij_ref_channels_by_species)[is] = d0_channels;
  std::vector<std::vector<double>> dij_avg = d0;
  std::vector<std::vector<std::vector<double>>> atom_channel_couplings;
  atom_channel_couplings.reserve(species_atoms.size());
  std::vector<double> atom_center_values;
  atom_center_values.reserve(species_atoms.size());
  if (paw_enable_dij_update_capture) {
    std::vector<std::vector<double>> dij_sum(
        static_cast<std::size_t>(nproj),
        std::vector<double>(static_cast<std::size_t>(nproj), 0.0));
    for (int ia_global : species_atoms) {
      if (ia_global < 0 || ia_global >= static_cast<int>(atom_interp_capture.size())) {
        throw std::runtime_error("PAW build_ops callback: atom index out of range");
      }
      const auto& atom_interp = atom_interp_capture[static_cast<std::size_t>(ia_global)];
      if (atom_interp.species != static_cast<int>(is)) {
        throw std::runtime_error("PAW build_ops callback: atom interpolation species mismatch");
      }
      const auto v_atom_radial = spherical_average_field_on_radial_grid(
          v_eff_r_ev,
          atom_interp,
          species_data.radial_grid_bohr);
      if (!v_atom_radial.empty()) {
        atom_center_values.push_back(v_atom_radial.front());
      }
      const auto dij_integral_channels = integrate_paw_onsite_hamiltonian_channels_on_fft_grid(
          v_eff_r_ev,
          atom_interp,
          species_data,
          dv);
      const auto& dij_integral_channels_for_hamiltonian =
          dij_integral_channels;
      std::vector<std::vector<double>> onsite_hamiltonian_correction_projector = make_zero_square_matrix(
          nproj,
          "PAW build_ops callback: onsite Hamiltonian correction projector");
      auto onsite_hamiltonian_correction_channels = make_zero_square_matrix(
          static_cast<int>(d0_channels.size()),
          "PAW build_ops callback: onsite Hamiltonian correction channels");
      std::vector<double> rho_runtime_for_hamiltonian_flat;
      bool runtime_rho_available = false;
      if (one_center_occupancy_available
          && ia_global >= 0
          && ia_global < static_cast<int>(paw_last_onsite_atom_rho_matrix_with_ref_flat->size())) {
        const auto& rho_flat_prev =
            (*paw_last_onsite_atom_rho_matrix_with_ref_flat)[static_cast<std::size_t>(ia_global)];
        if (static_cast<int>(rho_flat_prev.size()) >= nproj * nproj) {
          rho_runtime_for_hamiltonian_flat.assign(
              static_cast<std::size_t>(nproj * nproj),
              0.0);
          std::copy_n(
              rho_flat_prev.begin(),
              static_cast<std::size_t>(nproj * nproj),
              rho_runtime_for_hamiltonian_flat.begin());
          runtime_rho_available = true;
        }
      }
      if (runtime_rho_available
          && ia_global >= 0
          && ia_global < static_cast<int>(paw_hamiltonian_atom_rho_matrix_with_ref_flat->size())) {
        (*paw_hamiltonian_atom_rho_matrix_with_ref_flat)[static_cast<std::size_t>(ia_global)] =
            std::move(rho_runtime_for_hamiltonian_flat);
      }
      std::vector<double> projection_density_moments;
      if (one_center_occupancy_available
          && ia_global >= 0
          && ia_global < static_cast<int>(paw_last_onsite_atom_rho_lm_with_ref_flat->size())) {
        const auto& rho_lm_prev =
            (*paw_last_onsite_atom_rho_lm_with_ref_flat)[static_cast<std::size_t>(ia_global)];
        const int expected_lm_size = onsite_density_moment_carrier_size(species_data);
        if (expected_lm_size > 0
            && static_cast<int>(rho_lm_prev.size()) >= expected_lm_size) {
          projection_density_moments.assign(
              static_cast<std::size_t>(expected_lm_size),
              0.0);
          std::copy_n(
              rho_lm_prev.begin(),
              static_cast<std::size_t>(expected_lm_size),
              projection_density_moments.begin());
        }
      }
      const int n_channels_rho =
          static_cast<int>(species_data.channel_to_projector.size());
      std::vector<double> projection_density_matrix_flat;
      if (one_center_occupancy_available
          && ia_global >= 0
          && ia_global < static_cast<int>(paw_last_onsite_atom_rho_channel_with_ref_flat->size())) {
        const auto& rho_channel_prev =
            (*paw_last_onsite_atom_rho_channel_with_ref_flat)[static_cast<std::size_t>(ia_global)];
        if (static_cast<int>(rho_channel_prev.size()) >= n_channels_rho * n_channels_rho) {
          projection_density_matrix_flat.assign(
              static_cast<std::size_t>(n_channels_rho * n_channels_rho),
              0.0);
          std::copy_n(
              rho_channel_prev.begin(),
              static_cast<std::size_t>(n_channels_rho * n_channels_rho),
              projection_density_matrix_flat.begin());
        }
      }
      if (!projection_density_moments.empty()) {
        onsite_hamiltonian_correction_channels = build_nonlocal_hamiltonian_correction(
            species_data,
            projection_density_moments,
            xc_functional_buildops_capture,
            "PAW build_ops callback: onsite nonlocal Hamiltonian correction from projection-density moments");
        onsite_hamiltonian_correction_projector = projector_matrix_from_channel_coupling(
            onsite_hamiltonian_correction_channels,
            species_data,
            nproj,
            "PAW build_ops callback: onsite nonlocal correction projector from projection-density moments");
      } else if (!projection_density_matrix_flat.empty()) {
        onsite_hamiltonian_correction_channels =
            build_nonlocal_hamiltonian_correction_from_projection_density_matrix(
                species_data,
                projection_density_matrix_flat,
                xc_functional_buildops_capture,
                "PAW build_ops callback: onsite nonlocal Hamiltonian correction from projection density matrix");
        onsite_hamiltonian_correction_projector = projector_matrix_from_channel_coupling(
            onsite_hamiltonian_correction_channels,
            species_data,
            nproj,
            "PAW build_ops callback: onsite nonlocal correction projector from projection density matrix");
      }
      if (!projection_density_matrix_flat.empty()
          && ia_global >= 0
          && ia_global < static_cast<int>(paw_hamiltonian_atom_rho_channel_with_ref_flat->size())) {
        (*paw_hamiltonian_atom_rho_channel_with_ref_flat)[static_cast<std::size_t>(ia_global)] =
            std::move(projection_density_matrix_flat);
      }
      if (!projection_density_moments.empty()
          && ia_global >= 0
          && ia_global < static_cast<int>(paw_hamiltonian_atom_rho_lm_with_ref_flat->size())) {
        (*paw_hamiltonian_atom_rho_lm_with_ref_flat)[static_cast<std::size_t>(ia_global)] =
            std::move(projection_density_moments);
      }
      const auto dij_atom_channels = compose_symmetric_paw_onsite_hamiltonian_terms(
          d0_channels,
          dij_integral_channels_for_hamiltonian,
          onsite_hamiltonian_correction_channels,
          "PAW build_ops callback: channel Dij composition");
      const auto dij_integral = projector_matrix_from_channel_coupling(
          dij_integral_channels_for_hamiltonian,
          species_data,
          nproj,
          "PAW build_ops callback: projector Dij integral from channels");
      const auto dij_atom = compose_symmetric_paw_onsite_hamiltonian_terms(
          d0,
          dij_integral,
          onsite_hamiltonian_correction_projector,
          "PAW build_ops callback: projector Dij composition");
      symmetry_max = std::max(symmetry_max, matrix_symmetry_max_abs(dij_atom));
      for (int i = 0; i < nproj; ++i) {
        for (int j = 0; j < nproj; ++j) {
          const double delta_ij =
              dij_atom[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
              - d0[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
          update_max = std::max(update_max, std::abs(delta_ij));
          dij_sum[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] +=
              dij_atom[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        }
      }
      (*paw_last_dij_runtime_by_atom)[static_cast<std::size_t>(ia_global)] = dij_atom;
      (*paw_last_dij_integral_by_atom)[static_cast<std::size_t>(ia_global)] =
          dij_integral;
      (*paw_last_dij_runtime_channels_by_atom)[static_cast<std::size_t>(ia_global)] =
          dij_atom_channels;
      (*paw_last_dij_integral_channels_by_atom)[static_cast<std::size_t>(ia_global)] =
          dij_integral_channels_for_hamiltonian;
      (*paw_last_onsite_hamiltonian_correction_channels_by_atom)[static_cast<std::size_t>(ia_global)] =
          onsite_hamiltonian_correction_channels;
      atom_channel_couplings.push_back(dij_atom_channels);
    }
    if (!species_atoms.empty()) {
      const double inv_atoms = 1.0 / static_cast<double>(species_atoms.size());
      for (int i = 0; i < nproj; ++i) {
        for (int j = 0; j < nproj; ++j) {
          dij_avg[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
              inv_atoms * dij_sum[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        }
      }
    }
  } else {
    for (std::size_t ia_local = 0; ia_local < species_atoms.size(); ++ia_local) {
      const int ia_global = species_atoms[ia_local];
      if (ia_global < 0
          || ia_global >= static_cast<int>(paw_last_dij_runtime_by_atom->size())) {
        throw std::runtime_error(
            "PAW build_ops callback: atom index out of range for stored Dij");
      }
      (*paw_last_dij_runtime_by_atom)[static_cast<std::size_t>(ia_global)] = d0;
      (*paw_last_dij_integral_by_atom)[static_cast<std::size_t>(ia_global)] =
          make_zero_square_matrix(nproj, "PAW build_ops callback: zero Dij integral");
      (*paw_last_dij_runtime_channels_by_atom)[static_cast<std::size_t>(ia_global)] =
          d0_channels;
      (*paw_last_dij_integral_channels_by_atom)[static_cast<std::size_t>(ia_global)] =
          std::vector<std::vector<double>>(
              d0_channels.size(),
              std::vector<double>(d0_channels.empty() ? 0 : d0_channels.front().size(), 0.0));
      (*paw_last_onsite_hamiltonian_correction_channels_by_atom)[static_cast<std::size_t>(ia_global)] =
          std::vector<std::vector<double>>(
              d0_channels.size(),
              std::vector<double>(d0_channels.empty() ? 0 : d0_channels.front().size(), 0.0));
      atom_channel_couplings.push_back(d0_channels);
    }
  }
  if (!atom_center_values.empty()) {
    double mean = 0.0;
    for (double v : atom_center_values) {
      mean += v;
    }
    mean /= static_cast<double>(atom_center_values.size());
    double var = 0.0;
    for (double v : atom_center_values) {
      const double dv = v - mean;
      var += dv * dv;
    }
    var /= static_cast<double>(atom_center_values.size());
    atom_veff_stddev_max = std::max(atom_veff_stddev_max, std::sqrt(std::max(0.0, var)));
  }
  if (!paw_enable_dij_update_capture) {
    symmetry_max = std::max(symmetry_max, matrix_symmetry_max_abs(dij_avg));
  }
  double species_trace_d0 = 0.0;
  double species_trace_runtime = 0.0;
  double species_trace_delta = 0.0;
  double species_frob_d0_sq = 0.0;
  double species_frob_runtime_sq = 0.0;
  double species_frob_delta_sq = 0.0;
  double species_abs_max_runtime = 0.0;
  double species_abs_max_delta = 0.0;
  for (int i = 0; i < nproj; ++i) {
    for (int j = 0; j < nproj; ++j) {
      const double d0_ij = d0[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      const double dij_ij = dij_avg[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      const double delta_ij = dij_ij - d0_ij;
      if (i == j) {
        species_trace_d0 += d0_ij;
        species_trace_runtime += dij_ij;
        species_trace_delta += delta_ij;
      }
      species_frob_d0_sq += d0_ij * d0_ij;
      species_frob_runtime_sq += dij_ij * dij_ij;
      species_frob_delta_sq += delta_ij * delta_ij;
      species_abs_max_runtime = std::max(species_abs_max_runtime, std::abs(dij_ij));
      species_abs_max_delta = std::max(species_abs_max_delta, std::abs(delta_ij));
    }
  }
  (*paw_last_dij_trace_d0_by_species)[is] = species_trace_d0;
  (*paw_last_dij_trace_runtime_by_species)[is] = species_trace_runtime;
  (*paw_last_dij_trace_delta_by_species)[is] = species_trace_delta;
  (*paw_last_dij_frob_delta_by_species)[is] = std::sqrt(std::max(0.0, species_frob_delta_sq));
  const double species_weight = species_atoms.empty()
      ? 1.0
      : static_cast<double>(species_atoms.size());
  dij_trace_d0_total += species_weight * species_trace_d0;
  dij_trace_runtime_total += species_weight * species_trace_runtime;
  dij_trace_delta_total += species_weight * species_trace_delta;
  dij_frob_d0_total += species_weight * std::sqrt(std::max(0.0, species_frob_d0_sq));
  dij_frob_runtime_total += species_weight * std::sqrt(std::max(0.0, species_frob_runtime_sq));
  dij_frob_delta_total += species_weight * std::sqrt(std::max(0.0, species_frob_delta_sq));
  dij_abs_max_runtime = std::max(dij_abs_max_runtime, species_abs_max_runtime);
  dij_abs_max_delta = std::max(dij_abs_max_delta, species_abs_max_delta);
  atom_channel_coupling_by_species[is] = std::move(atom_channel_couplings);
  (*paw_last_dij_runtime_by_species)[is] = dij_avg;
  runtime_pseudos[is].dij = std::move(dij_avg);
}
*paw_last_atom_veff_stddev = atom_veff_stddev_max;
*paw_last_dij_trace_d0_total = dij_trace_d0_total;
*paw_last_dij_trace_runtime_total = dij_trace_runtime_total;
*paw_last_dij_trace_delta_total = dij_trace_delta_total;
*paw_last_dij_frob_d0_total = dij_frob_d0_total;
*paw_last_dij_frob_runtime_total = dij_frob_runtime_total;
*paw_last_dij_frob_delta_total = dij_frob_delta_total;
*paw_last_dij_abs_max_runtime = dij_abs_max_runtime;
*paw_last_dij_abs_max_delta = dij_abs_max_delta;
paw_last_dij_trace_runtime_history->push_back(dij_trace_runtime_total);
paw_last_dij_trace_delta_history->push_back(dij_trace_delta_total);
paw_last_dij_frob_delta_history->push_back(dij_frob_delta_total);
paw_last_dij_abs_max_delta_history->push_back(dij_abs_max_delta);
if (paw_onsite_hamiltonian_matrix_history_scf_steps
    && paw_onsite_hamiltonian_runtime_channels_by_atom_history
    && paw_onsite_hamiltonian_integral_channels_by_atom_history
    && paw_onsite_hamiltonian_correction_channels_by_atom_history) {
  paw_onsite_hamiltonian_matrix_history_scf_steps->push_back(scf_iteration);
  paw_onsite_hamiltonian_runtime_channels_by_atom_history->push_back(
      *paw_last_dij_runtime_channels_by_atom);
  paw_onsite_hamiltonian_integral_channels_by_atom_history->push_back(
      *paw_last_dij_integral_channels_by_atom);
  paw_onsite_hamiltonian_correction_channels_by_atom_history->push_back(
      *paw_last_onsite_hamiltonian_correction_channels_by_atom);
}
bool hamiltonian_rho_available =
    one_center_occupancy_available
    && flat_occupancy_buffers_complete(
        *paw_hamiltonian_atom_rho_matrix_with_ref_flat,
        atom_species_capture,
        paw_species_radial_capture,
        false);
bool hamiltonian_channel_rho_available =
    one_center_occupancy_available
    && flat_occupancy_buffers_complete(
        *paw_hamiltonian_atom_rho_channel_with_ref_flat,
        atom_species_capture,
        paw_species_radial_capture,
        true);
bool hamiltonian_projection_moments_available =
    one_center_occupancy_available
    && flat_projection_density_moment_buffers_complete(
        *paw_hamiltonian_atom_rho_lm_with_ref_flat,
        atom_species_capture,
        paw_species_radial_capture);
if (hamiltonian_projection_moments_available) {
  *paw_hamiltonian_outcar_dc_terms = paw_runtime_onsite_energy_correction_terms_ha(
      paw_species_radial_capture,
      atom_species_capture,
      *paw_hamiltonian_atom_rho_lm_with_ref_flat,
      xc_functional_buildops_capture,
      pawaedc_core_xc_shift_source_buildops_capture);
  paw_hamiltonian_outcar_dc_terms->source =
      "hamiltonian_onsite_energy_correction_accounting";
  *paw_hamiltonian_outcar_dc_available = true;
  *paw_hamiltonian_outcar_dc_occupancy_source =
      *paw_last_one_center_occupancy_source;
} else if (hamiltonian_rho_available) {
  *paw_hamiltonian_outcar_dc_terms = paw_runtime_occupancy_outcar_dc_terms_ha(
      paw_species_radial_capture,
      atom_species_capture,
      *paw_hamiltonian_atom_rho_matrix_with_ref_flat,
      xc_functional_buildops_capture,
      pawaedc_core_xc_shift_source_buildops_capture);
  paw_hamiltonian_outcar_dc_terms->source =
      "hamiltonian_projection_density_onsite_correction";
  *paw_hamiltonian_outcar_dc_available = true;
  *paw_hamiltonian_outcar_dc_occupancy_source =
      *paw_last_one_center_occupancy_source;
} else if (hamiltonian_channel_rho_available) {
  *paw_hamiltonian_outcar_dc_terms = paw_runtime_channel_occupancy_outcar_dc_terms_ha(
      paw_species_radial_capture,
      atom_species_capture,
      *paw_hamiltonian_atom_rho_channel_with_ref_flat,
      xc_functional_buildops_capture,
      pawaedc_core_xc_shift_source_buildops_capture);
  paw_hamiltonian_outcar_dc_terms->source =
      "hamiltonian_channel_projection_density_onsite_correction";
  *paw_hamiltonian_outcar_dc_available = true;
  *paw_hamiltonian_outcar_dc_occupancy_source =
      *paw_last_one_center_occupancy_source;
}
if (*paw_hamiltonian_outcar_dc_available) {
  paw_hamiltonian_outcar_dc_left_history->push_back(paw_hamiltonian_outcar_dc_terms->left_ha);
  paw_hamiltonian_outcar_dc_right_history->push_back(paw_hamiltonian_outcar_dc_terms->right_ha);
  if (paw_dc_left_ha != nullptr) {
    *paw_dc_left_ha = paw_hamiltonian_outcar_dc_terms->left_ha;
  }
  if (paw_dc_right_ha != nullptr) {
    *paw_dc_right_ha = paw_hamiltonian_outcar_dc_terms->right_ha;
  }
} else {
  paw_hamiltonian_outcar_dc_left_history->push_back(0.0);
  paw_hamiltonian_outcar_dc_right_history->push_back(0.0);
  if (paw_dc_left_ha != nullptr) {
    *paw_dc_left_ha = 0.0;
  }
  if (paw_dc_right_ha != nullptr) {
    *paw_dc_right_ha = 0.0;
  }
}

h_nonlocal_ops_by_k_out->clear();
h_nonlocal_ops_by_k_out->resize(kpoints_capture.size());
for (std::size_t ik = 0; ik < kpoints_capture.size(); ++ik) {
  const auto pw_k = materialdft::build_kpoint_pw_basis(pw_capture, kpoint_pw_mappings_capture[ik]);
  auto op_data = materialdft::build_nonlocal_hamiltonian_operator_data_multi_species(
      pw_k,
      runtime_pseudos,
      atom_species_capture,
      atom_pos_capture,
      kpoints_capture[ik],
      h_caches_capture,
      &atom_channel_coupling_by_species
  );
  auto op_data_ptr =
      std::make_shared<materialdft::NonLocalHamiltonianOperatorData>(std::move(op_data));
  (*h_nonlocal_ops_by_k_out)[ik] = [op_data_ptr](
      const materialdft::Complex* X,
      materialdft::Complex* HX,
      int n_pw,
      int n_vec) {
    materialdft::apply_nonlocal_hamiltonian_operator(*op_data_ptr, X, HX, n_pw, n_vec);
  };
}
if (paw_enable_overlap_capture) {
  *overlap_ops_by_k_out = paw_overlap_ops_capture;
} else {
  overlap_ops_by_k_out->clear();
}
if (dij_update_abs_max != nullptr) {
  *dij_update_abs_max = update_max;
}
if (dij_symmetry_max_abs != nullptr) {
  *dij_symmetry_max_abs = symmetry_max;
}
  };
}

}  // namespace materialdft
