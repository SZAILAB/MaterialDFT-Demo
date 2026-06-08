# GPAW Initial Wave-Function Construction

Access date: 2026-05-29
Source root: `/home/gpu-test/vasp_project/gpaw`
Role: third-party probe evidence only; not VASP-direct evidence.

## Archived Source Files

- `basic.rst` from `doc/documentation/basic.rst`
- `pawxml.rst` from `doc/setups/pawxml.rst`
- `setup.py` from `gpaw/setup.py`
- `fdpw.py` from `gpaw/old/wavefunctions/fdpw.py`
- `fd.py` from `gpaw/old/wavefunctions/fd.py`
- `pw.py` from `gpaw/old/wavefunctions/pw.py`
- `lcao_wavefunctions.py` from `gpaw/old/wavefunctions/lcao.py`
- `lcao_eigensolver.py` from `gpaw/lcao/eigensolver.py`

## Confirmed Local-Source Facts

- `basic.rst` lines 605-611: GPAW documents that the default initial
  wave-function guess is a linear combination of atomic orbitals; if more bands
  are requested than there are precalculated atomic orbitals, random numbers are
  used for the remaining bands.
- `basic.rst` lines 869-874: the `basis` keyword affects LCAO initialization
  in FD or PW mode, where initial wave functions are constructed by solving the
  Kohn-Sham equations in the LCAO basis.
- `pawxml.rst` lines 220-228: PAW XML bound partial waves with occupation and
  principal quantum-number attributes are identified as the states used for
  constructing an initial wave-function guess.
- `setup.py` lines 1180-1237: GPAW builds LCAO basis functions from partial
  waves for the initial guess, smoothly cutting off the radial functions and
  reporting "Using partial waves ... as LCAO basis".
- `fdpw.py` lines 281-323: the shared FD/PW initialization path returns counts
  for bands initialized from LCAO and from random numbers; if no restart
  wave-functions exist, it builds `BasisFunctions` from `setup.basis_functions_J`,
  initializes density from atomic densities, updates the Hamiltonian, then
  initializes wave functions from basis functions.
- `fdpw.py` lines 331-392: GPAW creates temporary LCAO wave functions, runs
  `DirectLCAO`, transfers the LCAO coefficients to the FD/PW wave-function
  object, converts them to the target representation, and fills extra collinear
  bands with random wave functions when the requested band count exceeds the
  LCAO band count.
- `lcao_eigensolver.py` lines 32-143: `DirectLCAO` constructs Hamiltonian and
  overlap matrices in the LCAO basis, includes atomic PAW corrections,
  diagonalizes the generalized eigenproblem into `C_nM` and `eps_n`, and
  calculates projections.
- `fd.py` lines 272-344: in finite-difference mode, LCAO coefficients are
  mapped to the real-space grid with `basis_functions.lcao_to_grid`; random
  extra bands are generated on one or two coarser grids when appropriate and
  interpolated to the working grid, with amplitudes scaled by the grid volume.
- `pw.py` lines 808-871: in plane-wave mode, LCAO coefficients are first mapped
  to the real-space grid and then FFT-transformed to plane-wave coefficients;
  random extra bands use a rank-seeded random state and a reciprocal-space
  damping factor `1 / (1 + G^2)`, with the Gamma coefficient made real.
- `lcao_wavefunctions.py` lines 277-320: in LCAO mode, if no density is
  available GPAW initializes from atomic densities; when grid wave functions
  are needed, it builds them from current LCAO coefficients using
  `lcao_to_grid`.

## Reusable Probe Elements

- GPAW's public workflow supports an initial-orbital strategy based on atomic
  orbitals / partial waves rather than purely random orbitals.
- For FD and PW modes, GPAW first solves a small LCAO Kohn-Sham generalized
  eigenproblem, then converts the resulting LCAO coefficients to real-space or
  plane-wave wave functions.
- Random wave functions are a fallback for requested bands that exceed the
  number of available LCAO / atomic-orbital bands, not the primary documented
  default.
- GPAW pairs the LCAO initial wave-function construction with an initial
  density from atomic densities before updating the Hamiltonian.

## Limits

- These files are third-party implementation evidence only. They can guide
  MaterialDFT runtime probes and implementation-shape reasoning, but they do not
  establish VASP-specific constants, random-number streams, ordering of bands,
  or exact normalization conventions.
