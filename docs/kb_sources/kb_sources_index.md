# kb-fix-justified Phase 1.5 KB Sources Index

Status: complete; human audit accepted
Last updated: 2026-05-29

This index maps MaterialDFT write targets to locally archived public sources.
Every claim below must be checkable in the referenced local files.

## Added Target: ISMEAR=-5 Bloechl Tetrahedron Occupations

**MaterialDFT target surface**: `cpp_core/src/occupations.cpp` tetrahedron
occupancy path, plus k-point symmetry/full-grid mapping through
`cpp_core/src/module_impl.cpp` and `cpp_core/src/scf.cpp`.

**Public KB sources**:
1. `docs/kb_sources/vasp_wiki/ISMEAR.html` and
   `docs/kb_sources/vasp_wiki/ISMEAR_tetrahedron.md`. Proof: VASP Wiki states
   that `ISMEAR=-5` is the tetrahedron method with Bloechl corrections and no
   smearing, and notes that tetrahedron methods should use a Gamma-centered
   k-mesh.
2. `docs/kb_sources/open_source_dft_docs/quantum_espresso/ISMEAR_minus5_tetra_blochl.md`,
   `docs/kb_sources/open_source_dft_docs/quantum_espresso/INPUT_PW.def`,
   `docs/kb_sources/open_source_dft_docs/quantum_espresso/set_occupations.f90`,
   `docs/kb_sources/open_source_dft_docs/quantum_espresso/setup.f90`,
   `docs/kb_sources/open_source_dft_docs/quantum_espresso/weights.f90`,
   `docs/kb_sources/open_source_dft_docs/quantum_espresso/tetra.f90`,
   `docs/kb_sources/open_source_dft_docs/quantum_espresso/efermit.f90`, and
   `docs/kb_sources/open_source_dft_docs/quantum_espresso/sumkt.f90`. Proof:
   Quantum ESPRESSO maps `occupations='tetrahedra'` to `ltetra=.true.`,
   `tetra_type=0`, no smearing, initializes six tetrahedra per regular k-grid
   cell, solves Fermi energy by tetrahedral electron counting, and computes
   Bloechl-corrected weights with the characteristic
   `dosef * (sum(e_i) - 4*e_k) / 40` correction term.

**Specific reusable elements**:
- `ISMEAR=-5` must bypass normal smearing kernels and compute occupations from
  tetrahedron weights.
- The tetrahedron integration grid is the full regular mesh, while a
  symmetry-reduced eigensolve must retain a full-grid to reduced-k mapping and
  accumulate vertex contributions back to the reduced k points.
- The current implementation scope covers non-spin-polarized static occupations;
  spin-polarized tetrahedron semantics remain a separate contract.

## Bucket A: Existing Phase 1 Targets

### A.1 Broyden runtime update (`cpp_core/src/scf.cpp:VaspCombinedBroydenMixer::run_broyd_runtime`)

**Public KB sources**:
1. `docs/kb_sources/notes/mixing_broyden_kerker_audit.md` — sections
   "IMIX and Kerker mixing", "WC", and "MAXMIX and removal policy". Local source
   archives: `docs/kb_sources/vasp_wiki/IMIX.html`,
   `docs/kb_sources/vasp_wiki/WC.html`, and
   `docs/kb_sources/vasp_wiki/MAXMIX.html`. Proof: these local VASP wiki pages
   document IMIX=4 Broyden/Pulay behavior, WC weight semantics, MAXMIX history
   storage, and smooth removal of five oldest history vectors.
2. `docs/kb_sources/wikipedia/broyden_method.html` and
   `docs/kb_sources/wikipedia/anderson_acceleration.html`. Proof: these local
   pages document the general public algorithm family for Broyden/Anderson-type
   fixed-point acceleration; use them only as background, not as VASP-specific
   constants.
3. `docs/kb_sources/papers/broyden_1965_secant_method.pdf` and
   `docs/kb_sources/papers/johnson_1988_modified_broyden.pdf` and
   `docs/kb_sources/papers/pulay_1980_scf_convergence_acceleration.pdf`.
   Proof: Broyden 1965 PDF pages 3, 5, and 6 document inverse-Jacobian
   quasi-Newton updates; Johnson 1988 PDF pages 1-4 document `F(n)=0`,
   weighted modified Broyden history, and the finite-vector practical update;
   Pulay 1980 PDF pages 2-3 document DIIS as a constrained linear combination
   of iterates minimizing a residual, and page 5 ties DIIS history size to
   stored Fock matrices/differences.
4. `docs/kb_sources/open_source_dft_docs/gpaw/densitymix.rst`,
   `docs/kb_sources/open_source_dft_docs/gpaw/basic.rst`,
   `docs/kb_sources/open_source_dft_docs/gpaw/convergence.rst`,
   `docs/kb_sources/open_source_dft_docs/gpaw/releasenotes.rst`,
   `docs/kb_sources/open_source_dft_docs/gpaw/mixer.py`, and
   `docs/kb_sources/open_source_dft_docs/quantum_espresso/mix_rho.f90`.
   Proof role: third-party probe evidence only. GPAW documents Pulay mixing,
   special metrics, and `beta`/`nmaxold`/`weight`; GPAW docs/source provide
   mixer-weight examples/defaults `50`, `70`, and `100`; GPAW source implements
   bounded history and residual-matrix updates; QE source implements Johnson
   modified Broyden mixing with a finite circular history.

### A.2 Kerker / PAW-side BRPRE metric (`cpp_core/src/scf.cpp:build_paw_side_brpre_metric`)

**Public KB sources**:
1. `docs/kb_sources/notes/mixing_broyden_kerker_audit.md` — sections
   "IMIX and Kerker mixing" and "MIXPRE inverse Kerker metric". Local source
   archives: `docs/kb_sources/vasp_wiki/IMIX.html` and
   `docs/kb_sources/vasp_wiki/MIXPRE.html`. Proof: these local VASP wiki pages
   document Kerker mixing, the inverse Kerker Broyden metric, and the factor-20
   `MIXPRE=1` preconditioning-weight range.
2. `docs/kb_sources/papers/kerker_1981_efficient_iteration.pdf` and
   `docs/kb_sources/papers/johnson_1988_modified_broyden.pdf`. Proof: Kerker
   1981 PDF pages 1-2 document long-wavelength charge-density overshoot,
   attenuated reciprocal-space mixing, and the screened Coulomb update behind
   the Kerker preconditioner; Johnson 1988 PDF pages 3-4 document the weighted
   modified Broyden update.
3. `docs/kb_sources/open_source_dft_docs/abinit/m_frskerker1.F90`,
   `docs/kb_sources/open_source_dft_docs/abinit/m_frskerker2.F90`,
   `docs/kb_sources/open_source_dft_docs/gpaw/mixer.py`, and
   `docs/kb_sources/open_source_dft_docs/quantum_espresso/mix_rho.f90`.
   Proof role: third-party probe evidence only. ABINIT computes
   preconditioned residual penalty functions with a Laplacian/dielectric
   length; GPAW implements a reciprocal metric `1+q1/k2`; QE implements
   `1/(G^2+G0^2)` residual products and Thomas-Fermi preconditioning.

### A.3 Radial Hartree (`cpp_core/src/paw_one_center.cpp`)

**Public KB sources**:
1. `docs/kb_sources/notes/paw_one_center_sources_audit.md` — section
   "Radial Poisson / Green-function multipoles". Local source archive:
   `docs/kb_sources/math_refs/poisson_spherical_coordinates_fitzpatrick.html`.
   Proof: the archived public lecture notes give the spherical-harmonic
   Green-function expansion and the inner/outer radial moment integrals.
2. `docs/kb_sources/notes/paw_one_center_sources_audit.md` — section
   "VASP PAW angular controls". Local source archive:
   `docs/kb_sources/vasp_wiki/LMAXPAW.html`. Proof: VASP wiki documents that
   PAW one-center terms are evaluated on radial grids up to `LMAXPAW`.
3. `docs/kb_sources/open_source_dft_docs/abinit/m_pawrad.F90`,
   `docs/kb_sources/open_source_dft_docs/abinit/m_paw_denpot.F90`, and
   `docs/kb_sources/open_source_dft_docs/gpaw/setup.py`. Proof role:
   third-party probe evidence only. ABINIT/libPAW implements generalized-grid
   Simpson integration, finite radial integration cutoffs, radial Poisson
   moments, and PAW spherical Hartree terms; GPAW implements PAW radial Poisson
   calls and compensation-charge multipoles.

### A.4 Nonspherical LDA response (`cpp_core/src/paw_one_center.cpp:add_nonspherical_lda_xc_response`)

**Public KB sources**:
1. `docs/kb_sources/notes/paw_one_center_sources_audit.md` — section
   "VASP PAW angular controls". Local source archives:
   `docs/kb_sources/vasp_wiki/LASPH.html`,
   `docs/kb_sources/vasp_wiki/LMAXPAW.html`, and
   `docs/kb_sources/vasp_wiki/LMAXMIX.html`. Proof: these VASP wiki pages
   document nonspherical contributions inside PAW spheres and angular limits for
   one-center PAW charges.
2. `docs/kb_sources/math_refs/dlmf_spherical_harmonics_lm_basis.md` and
   `docs/kb_sources/wikipedia/spherical_harmonics.html`. Proof: these local
   archives provide spherical-harmonic basis and orthogonality background.
3. `docs/kb_sources/open_source_dft_docs/abinit/m_paw_denpot.F90`,
   `docs/kb_sources/open_source_dft_docs/gpaw/setup.py`,
   `docs/kb_sources/open_source_dft_docs/gpaw/pawxml.rst`, and
   `docs/kb_sources/open_source_dft_docs/gpaw/shapefunc.py`. Proof role:
   third-party probe evidence only. These files show comparable PAW monopole/
   multipole density, compensation-charge, and radial one-center workflows.


### A.5 LM one-center double-counting (`cpp_core/src/paw_one_center.cpp:build_paw_lm_one_center_dc_terms`)

**Public KB sources**:
1. `docs/kb_sources/papers/bloechl_1994_paw.pdf`. Proof target: PAW
   one-center all-electron minus pseudo correction and energy-decomposition
   formulas. Blöchl 1994 PDF pages 3-6 index the partial-wave/projector
   one-center expansion, operator decomposition, `E = smooth + E1 - E1tilde`
   total-energy split, compensation charges, and one-center XC expansion.
2. `docs/kb_sources/papers/vasp_workshop_pseudopotentials_part2_paw.pdf`.
   Proof target: supplemental VASP-family PAW decomposition background; not
   required for the A.5 primary formula citation now that Blöchl 1994 is
   page-indexed.
3. `docs/kb_sources/notes/paw_one_center_sources_audit.md` — sections "VASP PAW
   angular controls" and "General PAW method background". Proof: local VASP wiki
   and Wikipedia archives provide PAW one-center/radial-grid and partial-wave
   context.

### A.6 LDA XC kernel (`cpp_core/src/paw_one_center.cpp:vasp_xc_excor_der_para`)

**Public KB sources**:
1. `docs/kb_sources/notes/xc_functional_sources_audit.md` — sections "VASP XC
   surface" and "LDA exchange and PW92 correlation". Local source archives:
   `docs/kb_sources/vasp_wiki/GGA.html`,
   `docs/kb_sources/open_source_dft_docs/libxc/lda_x.c`,
   `docs/kb_sources/open_source_dft_docs/libxc/lda_c_pw.c`,
   `docs/kb_sources/open_source_dft_docs/libxc/maple2c/lda_exc/lda_x.c`, and
   `docs/kb_sources/open_source_dft_docs/libxc/maple2c/lda_exc/lda_c_pw.c`.
   Proof: these local files identify VASP LDA/PW options, Slater exchange,
   Perdew-Wang correlation, PW92 coefficients, and generated first/second
   density derivatives from the same formula family.
2. `docs/kb_sources/papers/archived_papers.md` and
   `docs/kb_sources/papers/perdew_wang_1992_electron_gas_correlation.pdf`.
   Proof target: the archived PDF is the primary PW92 paper behind the LibXC
   `XC_LDA_C_PW` and `XC_LDA_C_PW_MOD` source files. For Phase 1.6, prefer the
   archived LibXC source/formula files for implementation-grade citations unless
   the rewrite explicitly needs to cite the PW92 PDF itself.
3. `docs/kb_sources/papers/ceperley_alder_1980_electron_gas.pdf`. Proof target:
   local PDF archive for the Ceperley-Alder electron-gas data referenced by the
   VASP LDA table. Use as background unless a human extracts page-level
   citation details.
4. `docs/kb_sources/open_source_dft_docs/quantum_espresso/funct.f90`,
   `docs/kb_sources/open_source_dft_docs/quantum_espresso/more_functionals.f90`,
   and `docs/kb_sources/open_source_dft_docs/quantum_espresso/qe_constants.f90`.
   Proof role: third-party probe evidence only. QE maps `pz`/`pw`/`pbe`
   functionals to the same LDA/GGA families and shows public code-level density
   and gradient guards, but it is not VASP-direct evidence for MaterialDFT floors.


### A.7 Smooth PBE gradient (`cpp_core/src/paw_one_center.cpp:vasp_pbe_xc_unpolarized_grid`)

**Public KB sources**:
1. `docs/kb_sources/notes/xc_functional_sources_audit.md` — sections "VASP XC
   surface" and "PBE exchange and correlation". Local source archives:
   `docs/kb_sources/vasp_wiki/GGA.html`,
   `docs/kb_sources/vasp_wiki/GGA_COMPAT.html`,
   `docs/kb_sources/open_source_dft_docs/libxc/gga_x_pbe.c`,
   `docs/kb_sources/open_source_dft_docs/libxc/gga_c_pbe.c`,
   `docs/kb_sources/open_source_dft_docs/libxc/maple2c/gga_exc/gga_x_pbe.c`,
   and `docs/kb_sources/open_source_dft_docs/libxc/maple2c/gga_exc/gga_c_pbe.c`.
   Proof: VASP documents PBE/PBE_X/PBE_C selection and GGA compatibility
   behavior; LibXC source provides public PBE exchange/correlation parameters,
   generated enhancement/gradient formulas, and derivative outputs.
2. `docs/kb_sources/papers/archived_papers.md`,
   `docs/kb_sources/papers/perdew_burke_ernzerhof_1996_pbe.pdf`, and
   `docs/kb_sources/papers/perdew_burke_wang_1996_pbe_correlation.pdf`. Proof
   target: local PDF archives for the PBE 1996 and PBW 1996 sources cited by
   the Phase 1 commit. Exact page/formula citations still need manual
   extraction if the PDFs themselves are cited.
3. `docs/kb_sources/wikipedia/generalized_gradient_approximation.html`. Proof:
   local background page for the GGA functional family; use only as
   orientation, not as a source of constants.
4. `docs/kb_sources/open_source_dft_docs/quantum_espresso/funct.f90`,
   `docs/kb_sources/open_source_dft_docs/quantum_espresso/more_functionals.f90`,
   `docs/kb_sources/open_source_dft_docs/quantum_espresso/qe_funct_exch_gga.f90`,
   and `docs/kb_sources/open_source_dft_docs/quantum_espresso/qe_constants.f90`.
   Proof role: third-party probe evidence only. QE provides a public PBE
   implementation and numerical guard examples, useful for probe design but not
   for claiming VASP-compatible floor/unit placement.


### A.10 Bessel moment closed form (`cpp_core/src/paw_one_center.cpp:bessel_compensation_basis_moment`)

**Public KB sources**:
1. `docs/kb_sources/math_refs/dlmf_spherical_bessel_recurrences.md` — sections
   "DLMF 10.51.E1a" and "DLMF 10.51.E2b". Local source archives:
   `docs/kb_sources/dlmf/dlmf_10_51_spherical_bessel_recurrences.html`,
   `docs/kb_sources/dlmf/dlmf_10_51_E1a.tex`, and
   `docs/kb_sources/dlmf/dlmf_10_51_E2b.tex`. Original URL:
   https://dlmf.nist.gov/10.51. Proof: the archived formulas give the
   spherical-Bessel three-term recurrence and derivative recurrence needed to
   derive the moment antiderivative.
2. `docs/kb_sources/math_refs/spherical_bessel_moment_identity.md` — section
   "Derivation from DLMF recurrences". Proof: this local derivation combines the
   archived DLMF formulas to derive the exact integral used by the MaterialDFT helper.


### A.8 Bessel zero recurrence (`cpp_core/src/paw_one_center.cpp:build_bessel_compensation_shape_parameters`)

**Public KB sources**:
1. `docs/kb_sources/math_refs/dlmf_spherical_bessel_recurrences.md` — section
   "DLMF 10.51.E2b". Local source archives:
   `docs/kb_sources/dlmf/dlmf_10_51_spherical_bessel_recurrences.html` and
   `docs/kb_sources/dlmf/dlmf_10_51_E2b.tex`. Original URL:
   https://dlmf.nist.gov/10.51. Proof: this derivative recurrence gives
   `x_i*j'_L(x_i) = -x_i*j_{L+1}(x_i)` at roots of `j_L`.
2. `docs/kb_sources/math_refs/spherical_bessel_moment_identity.md` — sections
   "Target Identity" and "MaterialDFT Substitution". Proof: this gives the closed
   moment normalization for each Bessel root.


### A.9 LM occupancy size (`cpp_core/src/paw_one_center.cpp:paw_lm_occupancy_size`)

**Public KB sources**:
1. `docs/kb_sources/math_refs/dlmf_spherical_harmonics_lm_basis.md` — sections
   "DLMF 14.30.E1" and "LM cardinality". Local source archives:
   `docs/kb_sources/dlmf/dlmf_14_30_spherical_harmonics.html`,
   `docs/kb_sources/dlmf/dlmf_14_30_E1.tex`, and
   `docs/kb_sources/dlmf/dlmf_14_30_E8.tex`. Original URL:
   https://dlmf.nist.gov/14.30. Proof: DLMF defines spherical harmonics with
   degree `l` and integer order `m` satisfying `|m| <= l`, giving `2l+1`
   components at fixed `l`.


### A.11 q-grid arithmetic progression check (`cpp_core/src/nonlocal.cpp:cache_uses_uniform_q_step`)

**Public KB sources**:
1. `docs/kb_sources/math_refs/arithmetic_progression_definition.md` — section
   "Definition". Local source archive:
   `docs/kb_sources/wikipedia/arithmetic_progression.html`. Original URL:
   https://en.wikipedia.org/wiki/Arithmetic_progression. Proof: the source
   states the standard model of a sequence with one initial value and a
   constant common difference.


## Bucket B: Davidson Backfill

### B.1 Davidson original method and blocked Davidson context (`cpp_core/src/davidson.cpp`)

**Public KB sources**:
1. `docs/kb_sources/notes/davidson_linear_algebra_audit.md` — section "VASP
   blocked-Davidson surface". Local source archives:
   `docs/kb_sources/vasp_wiki/ALGO.html`,
   `docs/kb_sources/vasp_wiki/IALGO.html`,
   `docs/kb_sources/vasp_wiki/Blocked-Davidson_algorithm.html`, and
   `docs/kb_sources/vasp_wiki/NRMM.html`. Proof: VASP documents `ALGO=Normal`
   / `IALGO=38`, the blocked-Davidson subspace-extension and Rayleigh-Ritz
   cycle, and `NRMM` as the iteration-depth control.
2. `docs/kb_sources/papers/davidson_1975_lowest_eigenvalues.pdf`. Proof:
   Davidson 1975 PDF page 1 defines the Rayleigh quotient and the diagonal
   correction `delta_I=(p-A_II)^(-1)q_I`; pages 4-5 define the correction-vector
   subspace expansion, orthonormal basis construction, projected small-matrix
   diagonalization, residual test, and repeated subspace update.


### B.2 Cholesky and generalized Rayleigh-Ritz linear algebra (`cpp_core/src/davidson.cpp`)

**Public KB sources**:
1. `docs/kb_sources/notes/davidson_linear_algebra_audit.md` — sections
   "Cholesky and generalized Hermitian-definite projection" and "Rayleigh-Ritz
   and S-overlap background". Local source archives:
   `docs/kb_sources/math_refs/lapack/dpotrf_netlib.html`,
   `docs/kb_sources/math_refs/lapack/zhegv_netlib.html`,
   `docs/kb_sources/wikipedia/rayleigh_ritz_method.html`, and
   `docs/kb_sources/wikipedia/cholesky_decomposition.html`. Proof: LAPACK
   documents Cholesky factorization of positive-definite matrices and the
   generalized Hermitian-definite eigenproblem `A*x=lambda*B*x`; Rayleigh-Ritz
   documents projection into an orthonormal subspace and residual checks.


### B.3 S-overlap orthonormalization (`cpp_core/src/davidson.cpp`)

**Public KB sources**:
1. `docs/kb_sources/notes/davidson_linear_algebra_audit.md` — sections
   "Cholesky and generalized Hermitian-definite projection" and "Rayleigh-Ritz
   and S-overlap background". Local source archives:
   `docs/kb_sources/math_refs/lapack/dpotrf_netlib.html`,
   `docs/kb_sources/math_refs/lapack/zhegv_netlib.html`,
   `docs/kb_sources/wikipedia/generalized_eigenvalue_problem.html`, and
   `docs/kb_sources/wikipedia/lobpcg.html`. Proof: public sources describe
   positive-definite overlap matrices, generalized eigenproblems
   `A*x=lambda*B*x`, and matrix-free/block eigensolvers for symmetric
   generalized problems.
2. `docs/kb_sources/papers/knyazev_2001_lobpcg.pdf`. Proof target:
   user-supplied local PDF for LOBPCG background. PDF page 1 defines the
   generalized symmetric-definite problem and orthogonality; pages 7-8 give the
   locally optimal PCG recurrence and Rayleigh-Ritz trial subspace; pages 10-11
   give block LOBPCG; pages 12-13 discuss Gram-matrix conditioning and
   orthogonalization.
