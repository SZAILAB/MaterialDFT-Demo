#include <string>
#include <array>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

py::dict execute_case(const py::dict& request);

py::dict test_paw_projector_partial_wave_overlap(
    const std::string& potcar_path,
    int dataset_index);
py::dict test_paw_runtime_onsite_matrices(
    const std::string& potcar_path,
    int dataset_index,
    const std::string& xc_functional,
    bool core_density_is_4pir2rho,
    bool local_subtract_z_over_r,
    bool hartree_ps_use_ae_core);
py::dict test_onsite_paw_correction_functional_synthetic(
    const std::string& profile,
    double anisotropy);
py::dict test_projection_density_moment_surface();
py::dict test_paw_onsite_hamiltonian_multipole_grid_unit_conversion();
namespace materialdft {
py::dict test_radial_one_center_hartree_placeholder();
py::dict test_nonspherical_lda_xc_response_surface();
py::dict test_vasp_lda_xc_kernel_surface();
py::dict test_vasp_pbe_gradient_driver_surface();
}

py::dict core_info();
int test_select_effective_nbands(
    int n_pw,
    int n_electrons,
    int n_ions,
    int user_nbands,
    int total_ranks,
    int ncore,
    int kpar,
    int npar);
py::dict test_pw_basis(const py::list& lattice_ang, double ecut_ev);
py::dict test_pw_basis_superset(
    const py::list& lattice_ang,
    double ecut_ev,
    const py::list& kpoints_list);
py::dict test_fft_roundtrip(int nx, int ny, int nz);
py::dict test_lattice(const py::list& lattice_ang);
py::dict test_kpoint_monkhorst_pack(
    const py::sequence& grid_list,
    const py::sequence& shift_list);
py::dict test_kpoint_gamma_grid(
    const py::sequence& grid_list,
    const py::sequence& shift_list);
py::dict test_detect_symmetry(
    const py::list& lattice_list,
    const py::list& elements_list,
    const py::list& frac_list);
py::dict test_reduce_to_ibz(
    const py::list& lattice_list,
    const py::list& elements_list,
    const py::list& frac_list,
    const py::list& kpoints_list,
    const py::list& weights_list,
    bool include_time_reversal,
    const py::list& grid_list,
    const py::str& scheme_obj,
    const py::list& shift_list);
py::dict test_upf_parse(const std::string& upf_path);
py::dict test_potcar_parse(const std::string& potcar_path);
py::dict test_potcar_kinetic_error(
    const std::string& potcar_path,
    double encut_ev,
    int dataset_index);
py::dict test_potcar_atomic_rho_reciprocal_initial_density(
    const std::string& potcar_path,
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    double ecut_ev,
    int dataset_index);
py::dict test_paw_projector_infrastructure(
    const std::string& potcar_path,
    int dataset_index,
    int n_atoms_reference);
py::dict test_paw_hamiltonian_energy(
    const std::string& potcar_path,
    int dataset_index,
    int n_atoms_reference,
    py::object rho_ij_override_obj);
py::dict test_paw_forces_stress(
    const std::string& potcar_path,
    int dataset_index,
    double displacement_bohr,
    double strain_delta);
py::dict test_paw_force_stress_formula_surface();
py::dict test_paw_initial_atomic_density_formula_surface();
py::dict test_paw_energy_double_counting_formula_surface();
py::dict test_ewald_ion_ion(
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    const py::list& ion_charges,
    bool compute_stress,
    double alpha_bohr_inv);
py::dict test_hartree_kernel(const py::list& rho_g_list, const py::list& g2_list);
py::dict test_libxc_lda(const py::list& rho_list);
py::dict test_eigensolver_free_electron(
    const py::list& lattice_ang,
    double ecut_ev,
    int n_compare);
py::dict test_eigensolver_davidson_vs_dense(int n, int n_roots, int seed);
py::dict test_eigensolver_generalized_davidson_vs_dense(int n, int n_roots, int seed);
py::dict test_matfree_generalized_davidson_vs_dense(int n, int n_roots, int seed);
py::dict test_vasp_blocked_generalized_initial_subspace(int n, int n_roots, int seed);
py::dict test_vasp_blocked_davidson_correction_vector_surface(int n);
py::dict test_generalized_vasp_blocked_davidson_contract(
    int n,
    int n_roots,
    int block_size,
    int seed);
py::dict test_paw_side_brpre_metric_surface(
    const py::object& lattice_ang,
    double ecut_ev,
    const py::object& mix_grid,
    int n_paw,
    double bmix_ang_inv,
    double metric_cap);
py::dict test_broyden_wc_policy_surface();
py::dict test_matfree_davidson_vs_dense(
    int n,
    int n_roots,
    int seed,
    bool use_vasp_like_stop,
    int max_iter,
    double eigenvalue_abs_break_ha,
    double eigenvalue_rel_break);
py::dict test_matfree_rmm_diis_vs_dense(int n, int n_roots, int seed);
py::dict test_local_potential_g(
    const std::string& upf_path,
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    const py::list& gvec_list);
py::dict test_local_potential_g_from_potcar(
    const std::string& potcar_path,
    const py::list& lattice_ang,
    double ecut_ev,
    const py::list& atoms_frac,
    int dataset_index);
py::dict test_nonlocal_hamiltonian_stats(
    const std::string& upf_path,
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    double ecut_ev,
    const py::list& kpoint_frac);
py::dict test_nonlocal_potcar_projector_interpolation(
    const py::list& beta_q,
    int l,
    double dq_bohr_inv,
    const py::list& q_samples_bohr_inv);
py::dict test_potcar_projector_cubic_lagrange_surface();
py::dict test_nonlocal_operator_vs_dense(
    const std::string& upf_path,
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    double ecut_ev,
    const py::list& kpoint_frac,
    int n_vec,
    int seed);
py::dict test_ionic_hamiltonian_eigs_single_species(
    const std::string& upf_path,
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    double ecut_ev,
    bool include_kinetic,
    bool include_local,
    bool include_nonlocal,
    int n_compare);
py::dict test_local_hamiltonian_stats(
    const std::string& upf_path,
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    double ecut_ev);
py::dict test_hamiltonian_t_local_constant_diag(
    const py::list& lattice_ang,
    double ecut_ev,
    double v0_ha,
    const py::list& gvec_probe_list);
py::dict test_scf_gamma_hartree(
    const py::list& lattice_ang,
    double ecut_ev,
    int n_electrons,
    int max_iter,
    double rho_tol_inf,
    double mix_beta,
    double v_ext_const_ha,
    bool use_lda_xc,
    bool use_anderson,
    int anderson_memory,
    double anderson_regularization);
py::dict test_scf_kpoints_hartree(
    const py::list& lattice_ang,
    double ecut_ev,
    int n_electrons,
    const py::sequence& k_grid,
    const py::sequence& k_shift,
    int max_iter,
    double rho_tol_inf,
    double mix_beta,
    double v_ext_const_ha,
    bool use_lda_xc,
    bool use_anderson,
    int anderson_memory,
    double anderson_regularization);
py::dict test_compute_raw_spectrum_surface(
    const std::vector<std::vector<double>>& eigenvalues_by_k_ev,
    const std::vector<double>& kpoint_weights,
    double electron_count,
    double sigma_ev,
    int ismear,
    double max_occupation_per_state,
    const std::array<int, 3>& kpoint_grid);
py::dict test_scf_gamma_local_pseudo_single_species(
    const std::string& upf_path,
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    double ecut_ev,
    int n_electrons,
    int max_iter,
    double rho_tol_inf,
    double mix_beta,
    bool use_lda_xc,
    bool use_anderson,
    int anderson_memory,
    double anderson_regularization);

void bind_materialdft_cpp_core(py::module_& m) {
  m.doc() = "Minimal MaterialDFT C++ core vertical slice";
  m.def("execute_case", &execute_case, "Execute a minimal static/relax case", "request"_a);
  m.def("core_info", &core_info, "Return cpp core metadata");
  m.def("test_pw_basis", &test_pw_basis,
        "Build PW basis and return stats (lattice in Ang, ecut in eV)",
        "lattice_ang"_a, "ecut_ev"_a);
  m.def("test_pw_basis_superset", &test_pw_basis_superset,
        "Build superset PW basis for multiple k-points and return stats",
        "lattice_ang"_a, "ecut_ev"_a, "kpoints_list"_a);
  m.def("test_fft_roundtrip", &test_fft_roundtrip,
        "FFT round-trip test: random → FFT → IFFT, return max error",
        "nx"_a, "ny"_a, "nz"_a);
  m.def("test_lattice", &test_lattice,
        "Build lattice and verify reciprocal lattice orthogonality",
        "lattice_ang"_a);
  m.def("test_kpoint_monkhorst_pack", &test_kpoint_monkhorst_pack,
        "Build Monkhorst-Pack k-point grid in fractional reciprocal coordinates",
        "grid"_a, "shift"_a = py::make_tuple(0.0, 0.0, 0.0));
  m.def("test_kpoint_gamma_grid", &test_kpoint_gamma_grid,
        "Build Gamma-centered k-point grid in fractional reciprocal coordinates",
        "grid"_a, "shift"_a = py::make_tuple(0.0, 0.0, 0.0));
  m.def("test_detect_symmetry", &test_detect_symmetry,
        "Detect crystal symmetry operations and return stats",
        "lattice_ang"_a, "elements"_a, "frac_positions"_a);
  m.def("test_reduce_to_ibz", &test_reduce_to_ibz,
        "Detect symmetry and reduce k-mesh to irreducible Brillouin zone",
        "lattice_ang"_a, "elements"_a, "frac_positions"_a,
        "kpoints"_a, "weights"_a, "include_time_reversal"_a,
        "grid"_a, "scheme"_a, "shift"_a);
  m.def("test_upf_parse", &test_upf_parse,
        "Parse UPF and return minimal metadata and array stats",
        "upf_path"_a);
  m.def("test_potcar_parse", &test_potcar_parse,
        "Parse POTCAR and return per-dataset PAW metadata",
        "potcar_path"_a);
  m.def("test_potcar_kinetic_error", &test_potcar_kinetic_error,
        "Interpolate POTCAR kinetic-error table and return VASP-style corrected EATOM magnitude",
        "potcar_path"_a, "ecut_ev"_a, "dataset_index"_a = 0);
  m.def("test_potcar_atomic_rho_reciprocal_initial_density",
        &test_potcar_atomic_rho_reciprocal_initial_density,
        "Diagnostic: reconstruct reciprocal-space atomic-superposition initial density from POTCAR atomic_rho",
        "potcar_path"_a, "lattice_ang"_a, "atom_frac_positions"_a,
        "ecut_ev"_a = 160.0, "dataset_index"_a = 0);
  m.def("test_paw_projector_infrastructure", &test_paw_projector_infrastructure,
        "Step 31 diagnostic: PAW projector form factors, overlaps, and compensation-charge checks",
        "potcar_path"_a, "dataset_index"_a = 0, "n_atoms_reference"_a = 2);
  m.def("test_paw_hamiltonian_energy", &test_paw_hamiltonian_energy,
        "Step 32 diagnostic: PAW Hamiltonian application, onsite-Hamiltonian update, NLCC, and energy decomposition",
        "potcar_path"_a, "dataset_index"_a = 0, "n_atoms_reference"_a = 2,
        "rho_ij_override"_a = py::none());
  m.def("test_paw_projector_partial_wave_overlap", &test_paw_projector_partial_wave_overlap,
        "Diagnostic: bridged PAW projector overlaps against pseudo/AE partial waves",
        "potcar_path"_a, "dataset_index"_a = 0);
  m.def("test_paw_runtime_onsite_matrices", &test_paw_runtime_onsite_matrices,
        "Diagnostic: production PAW runtime onsite matrices built from POTCAR bridge",
        "potcar_path"_a, "dataset_index"_a = 0, "xc_functional"_a = std::string("LDA"),
        "core_density_is_4pir2rho"_a = false, "local_subtract_z_over_r"_a = false,
        "hartree_ps_use_ae_core"_a = false);
  m.def("test_onsite_paw_correction_functional_synthetic",
        &test_onsite_paw_correction_functional_synthetic,
        "Diagnostic: synthetic onsite PAW correction functional invariants",
        "profile"_a, "anisotropy"_a = 0.0);
  m.def("test_projection_density_moment_surface",
        &test_projection_density_moment_surface,
        "Diagnostic: projection density moments and nonlocal Hamiltonian invariants");
  m.def("test_paw_onsite_hamiltonian_multipole_grid_unit_conversion",
        &test_paw_onsite_hamiltonian_multipole_grid_unit_conversion,
        "Diagnostic: PAW onsite-Hamiltonian multipole moments use Bohr-grid units");
  m.def("test_radial_one_center_hartree_placeholder",
        &materialdft::test_radial_one_center_hartree_placeholder,
        "Diagnostic: radial one-center Hartree Green-function implementation surface");
  m.def("test_nonspherical_lda_xc_response_surface",
        &materialdft::test_nonspherical_lda_xc_response_surface,
        "Diagnostic: nonspherical LDA one-center LM response projection surface");
  m.def("test_vasp_lda_xc_kernel_surface",
        &materialdft::test_vasp_lda_xc_kernel_surface,
        "Diagnostic: A.6 LDA XC kernel formula and response surface");
  m.def("test_vasp_pbe_gradient_driver_surface",
        &materialdft::test_vasp_pbe_gradient_driver_surface,
        "Diagnostic: PBE exchange/correlation gradient formula and divergence surface");
  m.def("test_paw_forces_stress", &test_paw_forces_stress,
        "Step 33 diagnostic: PAW force/stress decomposition with finite-difference checks",
        "potcar_path"_a, "dataset_index"_a = 0, "displacement_bohr"_a = 1e-3, "strain_delta"_a = 1e-3);
  m.def("test_paw_force_stress_formula_surface",
        &test_paw_force_stress_formula_surface,
        "Diagnostic: PAW force/stress central-difference and PSTRESS formula surface");
  m.def("test_paw_initial_atomic_density_formula_surface",
        &test_paw_initial_atomic_density_formula_surface,
        "Diagnostic: PAW initial atomic-density superposition and one-center seed formula surface");
  m.def("test_paw_energy_double_counting_formula_surface",
        &test_paw_energy_double_counting_formula_surface,
        "Diagnostic: PAW energy decomposition and double-counting assembly formula surface");
  m.def("test_ewald_ion_ion", &test_ewald_ion_ion,
        "Compute Ewald ion-ion energy, forces and optional stress",
        "lattice_ang"_a, "atom_frac_positions"_a, "ion_charges"_a,
        "compute_stress"_a = false, "alpha_bohr_inv"_a = 0.0);
  m.def("test_hartree_kernel", &test_hartree_kernel,
        "Apply Hartree kernel in G-space for provided rho(G) and |G|^2 arrays",
        "rho_g_list"_a, "g2_list"_a);
  m.def("test_libxc_lda", &test_libxc_lda,
        "Evaluate unpolarized LDA XC (requires MaterialDFT_USE_LIBXC=ON)",
        "rho_list"_a);
  m.def("test_local_potential_g", &test_local_potential_g,
        "Evaluate single-species local pseudopotential V_local(G) with structure factor",
        "upf_path"_a, "lattice_ang"_a, "atom_frac_positions"_a, "gvec_list"_a);
  m.def("test_local_potential_g_from_potcar", &test_local_potential_g_from_potcar,
        "Test local potential from POTCAR q-table interpolation");
  m.def("test_nonlocal_hamiltonian_stats", &test_nonlocal_hamiltonian_stats,
        "Build nonlocal Hamiltonian matrix and return summary statistics",
        "upf_path"_a, "lattice_ang"_a, "atom_frac_positions"_a, "ecut_ev"_a,
        "kpoint_frac"_a = py::make_tuple(0.0, 0.0, 0.0));
  m.def("test_nonlocal_potcar_projector_interpolation", &test_nonlocal_potcar_projector_interpolation,
        "Sample POTCAR reciprocal-projector interpolation against the generic q-grid path",
        "beta_q"_a, "l"_a, "dq_bohr_inv"_a, "q_samples_bohr_inv"_a);
  m.def("test_potcar_projector_cubic_lagrange_surface", &test_potcar_projector_cubic_lagrange_surface,
        "Diagnostic: POTCAR projector four-point interpolation cubic polynomial surface");
  m.def("test_nonlocal_operator_vs_dense", &test_nonlocal_operator_vs_dense,
        "Compare nonlocal matrix-free operator action against dense nonlocal matrix action",
        "upf_path"_a, "lattice_ang"_a, "atom_frac_positions"_a, "ecut_ev"_a,
        "kpoint_frac"_a = py::make_tuple(0.0, 0.0, 0.0), "n_vec"_a = 3, "seed"_a = 7);
  m.def("test_ionic_hamiltonian_eigs_single_species", &test_ionic_hamiltonian_eigs_single_species,
        "Build dense Gamma ionic Hamiltonian (T + V_loc + optional V_NL) and return low eigenvalues",
        "upf_path"_a, "lattice_ang"_a, "atom_frac_positions"_a, "ecut_ev"_a,
        "include_kinetic"_a = true, "include_local"_a = true, "include_nonlocal"_a = true,
        "n_compare"_a = 12);
  m.def("test_local_hamiltonian_stats", &test_local_hamiltonian_stats,
        "Build local Hamiltonian matrix from V_ext(r) and return summary statistics",
        "upf_path"_a, "lattice_ang"_a, "atom_frac_positions"_a, "ecut_ev"_a);
  m.def("test_hamiltonian_t_local_constant_diag", &test_hamiltonian_t_local_constant_diag,
        "Validate H=T+V_local for constant local potential on selected G basis vectors",
        "lattice_ang"_a, "ecut_ev"_a, "v0_ha"_a, "gvec_probe_list"_a);
  m.def("test_eigensolver_free_electron", &test_eigensolver_free_electron,
        "Diagonalize free-electron diagonal Hamiltonian and compare with kinetic energies",
        "lattice_ang"_a, "ecut_ev"_a, "n_compare"_a = 10);
  m.def("test_eigensolver_davidson_vs_dense", &test_eigensolver_davidson_vs_dense,
        "Compare Davidson and dense LAPACK eigenpairs on a deterministic Hermitian matrix",
        "n"_a = 48, "n_roots"_a = 12, "seed"_a = 7);
  m.def("test_eigensolver_generalized_davidson_vs_dense",
        &test_eigensolver_generalized_davidson_vs_dense,
        "Compare generalized Davidson and dense generalized LAPACK eigenpairs on Hx=eSx",
        "n"_a = 48, "n_roots"_a = 12, "seed"_a = 7);
  m.def("test_matfree_generalized_davidson_vs_dense",
        &test_matfree_generalized_davidson_vs_dense,
        "Compare matrix-free generalized Davidson and dense generalized LAPACK eigenpairs on Hx=eSx",
        "n"_a = 48, "n_roots"_a = 12, "seed"_a = 7);
  m.def("test_vasp_blocked_generalized_initial_subspace",
        &test_vasp_blocked_generalized_initial_subspace,
        "Check S-overlap handling for supplied and generated generalized blocked-Davidson seeds",
        "n"_a = 16, "n_roots"_a = 4, "seed"_a = 31);
  m.def("test_vasp_blocked_davidson_correction_vector_surface",
        &test_vasp_blocked_davidson_correction_vector_surface,
        "Check blocked-Davidson preconditioned residual correction-vector construction",
        "n"_a = 12);
  m.def("test_generalized_vasp_blocked_davidson_contract",
        &test_generalized_vasp_blocked_davidson_contract,
        "Diagnostic: generalized VASP-blocked Davidson S-overlap contracts",
        "n"_a = 36, "n_roots"_a = 8, "block_size"_a = 4, "seed"_a = 7);
  m.def("test_paw_side_brpre_metric_surface",
        &test_paw_side_brpre_metric_surface,
        "Check A.2 reciprocal Kerker / PAW-side BRPRE metric surface",
        "lattice_ang"_a = py::none(), "ecut_ev"_a = 300.0,
        "mix_grid"_a = py::none(), "n_paw"_a = 3,
        "bmix_ang_inv"_a = 1.0, "metric_cap"_a = 50.0);
  m.def("test_broyden_wc_policy_surface",
        &test_broyden_wc_policy_surface,
        "Report A.1 Broyden runtime update implementation status");
  m.def("test_matfree_davidson_vs_dense", &test_matfree_davidson_vs_dense,
        "Compare matrix-free Davidson and dense LAPACK eigenpairs on a random Hermitian matrix",
        "n"_a = 48, "n_roots"_a = 12, "seed"_a = 7,
        "use_vasp_like_stop"_a = false, "max_iter"_a = 200,
        "eigenvalue_abs_break_ha"_a = 0.0, "eigenvalue_rel_break"_a = 0.0);
  m.def("test_matfree_rmm_diis_vs_dense", &test_matfree_rmm_diis_vs_dense,
        "Compare matrix-free RMM-DIIS and dense LAPACK eigenpairs on a random Hermitian matrix",
        "n"_a = 48, "n_roots"_a = 12, "seed"_a = 7);
  m.def("test_scf_gamma_hartree", &test_scf_gamma_hartree,
        "Run minimal Gamma-only SCF with external constant potential and Hartree term",
        "lattice_ang"_a, "ecut_ev"_a, "n_electrons"_a, "max_iter"_a = 60,
        "rho_tol_inf"_a = 1e-8, "mix_beta"_a = 0.5, "v_ext_const_ha"_a = 0.0,
        "use_lda_xc"_a = false, "use_anderson"_a = false, "anderson_memory"_a = 5,
        "anderson_regularization"_a = 1e-10);
  m.def("test_scf_kpoints_hartree", &test_scf_kpoints_hartree,
        "Run minimal multi-k SCF with Monkhorst-Pack k-points and constant potential",
        "lattice_ang"_a, "ecut_ev"_a, "n_electrons"_a, "k_grid"_a,
        "k_shift"_a = py::make_tuple(0.0, 0.0, 0.0),
        "max_iter"_a = 60, "rho_tol_inf"_a = 1e-8, "mix_beta"_a = 0.5, "v_ext_const_ha"_a = 0.0,
        "use_lda_xc"_a = false, "use_anderson"_a = false, "anderson_memory"_a = 5,
        "anderson_regularization"_a = 1e-10);
  m.def("test_compute_raw_spectrum_surface", &test_compute_raw_spectrum_surface,
        "Run occupation refresh on a provided eigenvalue surface and export task6-style raw spectrum rows",
        "eigenvalues_by_k_ev"_a, "kpoint_weights"_a, "electron_count"_a, "sigma_ev"_a,
        "ismear"_a, "max_occupation_per_state"_a = 2.0, "kpoint_grid"_a = std::array<int, 3>{0, 0, 0});
  m.def("test_scf_gamma_local_pseudo_single_species", &test_scf_gamma_local_pseudo_single_species,
        "Build local pseudopotential V_ext(r) from UPF and run Gamma-only SCF",
        "upf_path"_a, "lattice_ang"_a, "atom_frac_positions"_a, "ecut_ev"_a, "n_electrons"_a,
        "max_iter"_a = 60, "rho_tol_inf"_a = 1e-8, "mix_beta"_a = 0.5, "use_lda_xc"_a = false,
        "use_anderson"_a = false, "anderson_memory"_a = 5, "anderson_regularization"_a = 1e-10);
  m.def("test_select_effective_nbands", &test_select_effective_nbands,
      py::arg("n_pw"),
      py::arg("n_electrons"),
      py::arg("n_ions"),
      py::arg("user_nbands"),
      py::arg("total_ranks") = 1,
      py::arg("ncore") = 0,
      py::arg("kpar") = 0,
      py::arg("npar") = 0);
}
