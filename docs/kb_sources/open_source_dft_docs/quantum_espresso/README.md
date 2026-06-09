# Quantum ESPRESSO Third-Party Probe Archive

Access date: 2026-05-20; initial-wavefunction files added 2026-05-29
Source root: `/home/gpu-test/vasp_project/q-e`
Role: third-party probe evidence only; not VASP-direct evidence.

Archived files:
- `initial_wavefunctions.md`: local summary of Quantum ESPRESSO documentation/source evidence for PW initial wave-function construction.
- `mix_rho.f90` from `PW/src/mix_rho.f90`: Johnson modified-Broyden charge-density mixing, history storage, residual norms, and Thomas-Fermi preconditioning.
- `funct.f90` from `Modules/funct.f90`: XC functional labels and references, including LDA/PW/PBE mappings.
- `more_functionals.f90` from `Modules/more_functionals.f90`: legacy PBE/PW91/PZ/PW implementation code with density/gradient guards.
- `qe_funct_exch_gga.f90` from `XClib/qe_funct_exch_gga.f90`: PBE exchange and related GGA exchange implementation details.
- `qe_constants.f90` from `XClib/qe_constants.f90`: numerical constants including `gsmall`.
- `ISMEAR_minus5_tetra_blochl.md`: analysis showing that QE `occupations='tetrahedra'` implements the Bloechl-corrected tetrahedron method corresponding in algorithmic semantics to VASP `ISMEAR=-5`.
- `INPUT_PW.def` from `PW/Doc/INPUT_PW.def`: QE input documentation for `occupations='tetrahedra'`, `tetrahedra_lin`, and `tetrahedra_opt`.
- `set_occupations.f90` from `PW/src/set_occupations.f90`: maps `occupations='tetrahedra'` to `ltetra=.true.`, `tetra_type=0`, `smearing='none'`, `degauss=0`.
- `setup.f90` from `PW/src/setup.f90`: initializes tetrahedra and dispatches `tetra_type==0` to `tetra_init`.
- `weights.f90` from `PW/src/weights.f90`: dispatches `tetra_type==0` to Bloechl tetrahedra via `tetra_weights`.
- `tetra.f90` from `PW/src/tetra.f90`: tetrahedron module implementing Linear, Optimized, and Bloechl variants; `tetra_type=0` is Bloechl's correction.
- `efermit.f90` from `PW/src/efermit.f90`: Fermi-energy search for the tetrahedron method.
- `sumkt.f90` from `PW/src/sumkt.f90`: integrated state count used by tetrahedron Fermi-energy search.

These files are useful for probe design and source-arbitration around mixing, Thomas-Fermi/Kerker-like factors, PBE formula paths, and numerical floors. They do not prove VASP/MaterialDFT-specific floor values or unit-placement choices.
The tetrahedron files additionally provide third-party evidence for the `ISMEAR=-5` algorithmic contract, but they do not prove bitwise or force/stress equivalence with VASP.
- `INPUT_PW.def` from `PW/Doc/INPUT_PW.def`: input documentation for `startingwfc` and restart behavior.
- `input_parameters.f90` from `Modules/input_parameters.f90`: input variable declarations and inline documentation for `startingwfc`.
- `read_namelists.f90` from `Modules/read_namelists.f90`: default-setting logic for PW scratch, nscf/bands, restart, and CP starts.
- `starting_scf_mod.f90` from `PW/src/starting_scf_mod.f90`: SCF-start control variables and documented `starting_wfc` options.
- `wfcinit.f90` from `PW/src/wfcinit.f90`: main PW starting-wavefunction workflow, file fallback, atomic/random branches, randomization, and subspace rotation.
- `atomic_wfc.f90` from `PW/src/atomic_wfc.f90`: wrapper for computing atomic wavefunctions at a k point.
- `atomic_wfc_mod.f90` from `Modules/atomic_wfc_mod.f90`: construction of pseudo-atomic wavefunctions in reciprocal space from radial atomic orbitals, spherical harmonics, structure factors, and spin branches.
- `rotate_wfc.f90` from `PW/src/rotate_wfc.f90`: Hamiltonian diagonalization in the subspace spanned by atomic/random starting states.
- `random_numbers.f90` from `Modules/random_numbers.f90`: uniform random-number generator used by CPU random wavefunction paths.
- `c_bands.f90` from `PW/src/c_bands.f90`: per-k-point deferred initialization path for non-SCF/band calculations.

These files are useful for probe design and source-arbitration around mixing,
Thomas-Fermi/Kerker-like factors, PBE formula paths, numerical floors, and PW
initial wave-function construction from pseudo-atomic orbitals plus random
fallback states. They do not prove VASP/MaterialDFT-specific floor values,
unit-placement choices, random streams, or initial-state constants.
