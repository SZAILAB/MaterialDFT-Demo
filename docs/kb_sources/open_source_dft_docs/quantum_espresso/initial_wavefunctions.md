# Quantum ESPRESSO Initial Wave-Function Construction

Access date: 2026-05-29
Source root: `/home/gpu-test/vasp_project/q-e`
Role: third-party probe evidence only; not VASP-direct evidence.

## Archived Source Files

- `INPUT_PW.def` from `PW/Doc/INPUT_PW.def`
- `input_parameters.f90` from `Modules/input_parameters.f90`
- `read_namelists.f90` from `Modules/read_namelists.f90`
- `starting_scf_mod.f90` from `PW/src/starting_scf_mod.f90`
- `wfcinit.f90` from `PW/src/wfcinit.f90`
- `atomic_wfc.f90` from `PW/src/atomic_wfc.f90`
- `atomic_wfc_mod.f90` from `Modules/atomic_wfc_mod.f90`
- `rotate_wfc.f90` from `PW/src/rotate_wfc.f90`
- `random_numbers.f90` from `Modules/random_numbers.f90`
- `c_bands.f90` from `PW/src/c_bands.f90`

## Confirmed Local-Source Facts

- `INPUT_PW.def` lines 2349-2373: `startingwfc` defaults to
  `atomic+random`; `atomic` starts from a superposition of atomic orbitals and
  fills missing wavefunctions with random numbers; `atomic+random` adds a
  randomization of atomic orbitals to avoid state loss; `random` starts from
  random wavefunctions; `file` reads an existing wavefunction file.
- `INPUT_PW.def` lines 193-214: `restart_mode='restart'` changes the defaults
  for `startingwfc` and `startingpot` to `file`.
- `input_parameters.f90` lines 794-803 and `starting_scf_mod.f90` lines
  18-20: the input/module-level allowed `startingwfc` values are `random`,
  `atomic`, `file`, and `atomic+random`; `starting_scf_mod` documents
  `atomic+random` as the default at the SCF-starting-state level.
- `read_namelists.f90` lines 2314-2331: for PW calculations, `nscf`/`bands`
  and `restart_mode='from_scratch'` set `startingwfc='atomic+random'`; restart
  mode sets `startingwfc='file'`.
- `wfcinit.f90` lines 12-22 and 54-56: `wfcinit` computes an estimate of
  starting wavefunctions from atomic and/or random wavefunctions and obtains
  the number of atomic wavefunctions through `n_atom_wfc`.
- `wfcinit.f90` lines 85-187: if `starting_wfc='file'`, QE tries to read saved
  wavefunctions and falls back to `atomic+random` when files are missing or not
  readable; the routine prints whether it will use file, atomic, randomized
  atomic, atomic plus random, or random wavefunctions.
- `wfcinit.f90` lines 187-221 and `c_bands.f90` lines 950-964: for non-SCF or
  file starts, initialization can be deferred until band diagonalization; if
  not reading from file, `c_bands` calls `init_wfc(ik)` for the current k point.
- `wfcinit.f90` lines 290-304: atomic starts allocate
  `n_starting_wfc=max(natomwfc, nbnd)` with `n_starting_atomic_wfc=natomwfc`;
  random starts allocate `nbnd` random starting states and zero atomic states.
- `wfcinit.f90` lines 318-356: when atomic wavefunctions are available, QE
  calls `atomic_wfc`; for `atomic+random` with no surplus random states, QE
  multiplies atomic wavefunctions by a small complex random factor
  `1 + 0.05 * random`.
- `wfcinit.f90` lines 369-403: when atomic wavefunctions are insufficient, QE
  fills the missing states with random complex coefficients damped by
  `1 / (|k+G|^2 + 1)`.
- `wfcinit.f90` lines 425-450 and `rotate_wfc.f90` lines 13-17: QE diagonalizes
  the Hamiltonian in the subspace spanned by the atomic/random starting states;
  `rotate_wfc` produces the final `nbnd` starting eigenvectors in `evc`.
- `atomic_wfc.f90` lines 10-44: `atomic_wfc` wraps `atomic_wfc_acc` to compute
  the non-orthogonal superposition of atomic wavefunctions for one k point.
- `atomic_wfc_mod.f90` lines 19-20, 107-118, and 130-142: `atomic_wfc_acc`
  computes the superposition of atomic wavefunctions, forms spherical
  harmonics, interpolates radial Fourier transforms of atomic orbitals, and
  loops over atoms/species with structure factors.
- `atomic_wfc_mod.f90` lines 142-186 and 458-493: only pseudo-atomic states
  with nonnegative occupations are used; in the LSDA/nonmagnetic branch, each
  angular component contributes `i^l * structure_factor * Y_lm(k+G) *
  chi_l(|k+G|)`.
- `random_numbers.f90` lines 26-71: `randy()` supplies uniform random numbers
  in `[0,1]` and supports explicit reseeding.

## Reusable Probe Elements

- QE's PW default scratch-start strategy is `atomic+random`, not purely
  random: start from pseudo-atomic wavefunctions, randomize them slightly, and
  add random states only when more bands are requested than atomic states.
- QE constructs atomic starting states directly in the plane-wave basis using
  radial Fourier-transformed pseudo-atomic orbitals, spherical harmonics,
  structure factors, and spin/noncollinear branches.
- QE does not use the raw atomic/random vectors as the final initial
  eigenvectors. It first diagonalizes the Hamiltonian in their subspace through
  `rotate_wfc`, producing `nbnd` wavefunctions and eigenvalues.
- Missing random states are reciprocal-space damped by `1 / (|k+G|^2 + 1)`,
  which is useful as third-party probe evidence for smooth random initial
  plane-wave guesses.

## Limits

- These files are third-party implementation evidence only. They can guide
  MaterialDFT implementation-shape reasoning and runtime probes, but they do not
  prove VASP-specific `INIWAV` behavior, random streams, normalization,
  ordering, or exact constants.
