# GPAW Third-Party Probe Archive

Access date: 2026-05-20; initial-wavefunction files added 2026-05-29
Source root: `/home/gpu-test/vasp_project/gpaw`
Role: third-party probe evidence only; not VASP-direct evidence.

Archived files:
- `initial_wavefunctions.md`: local summary of GPAW documentation/source
  evidence for initial wave-function construction.
- `densitymix.rst` from `doc/documentation/densitymix/densitymix.rst`: Pulay mixing formulas, special metric, and documented mixer parameters.
- `basic.rst` from `doc/documentation/basic.rst`: GPAW user documentation with `weight=50.0` as a periodic/big-molecule mixer suggestion.
- `convergence.rst` from `doc/documentation/convergence.rst`: GPAW convergence documentation with `weight=100` as a suggested damping-term adjustment.
- `releasenotes.rst` from `doc/releasenotes.rst`: GPAW release notes documenting a PBC mixer default change from `weight=50` to `weight=70`.
- `mixer.py` from `gpaw/mixer.py`: implementation of Pulay/Broyden density mixing, history-window handling, finite-difference metric, and reciprocal-space metric.
- `setup.py` from `gpaw/setup.py`: PAW setup construction, compensation charges, radial Poisson calls, and one-center radial integrals.
- `pawxml.rst` from `doc/setups/pawxml.rst`: PAW XML documentation for partial waves, shape functions, and compensation charges.
- `shapefunc.py` from `gpaw/atom/shapefunc.py`: compensation-charge shape-function construction and normalization.
- `fdpw.py` from `gpaw/old/wavefunctions/fdpw.py`: shared FD/PW initialization path using atomic basis functions, LCAO initialization, and random fallback bands.
- `fd.py` from `gpaw/old/wavefunctions/fd.py`: finite-difference conversion from LCAO coefficients to grid wave functions and random grid wave-function generation.
- `pw.py` from `gpaw/old/wavefunctions/pw.py`: plane-wave conversion from LCAO coefficients through real-space FFT and reciprocal-space random fallback generation.
- `lcao_wavefunctions.py` from `gpaw/old/wavefunctions/lcao.py`: LCAO wave-function initialization and conversion from LCAO coefficients to grid wave functions.
- `lcao_eigensolver.py` from `gpaw/lcao/eigensolver.py`: direct LCAO Hamiltonian/overlap construction and generalized diagonalization.

These files support public/probe-level reasoning about Pulay metrics, PAW
compensation-charge multipoles, radial Poisson workflows, and initial
wave-function construction from atomic orbitals/LCAO followed by random
fallback bands. They are not direct evidence for VASP-compatible numerical
constants.
