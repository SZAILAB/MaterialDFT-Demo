# ABINIT Initial Wave-Function Construction

Access date: 2026-05-29
Source root: `/home/gpu-test/vasp_project/abinit`
Role: third-party probe evidence only; not VASP-direct evidence.

## Archived Source Files

- `m_inwffil.F90` from `src/79_seqpar_mpi/m_inwffil.F90`
- `m_vtorho.F90` from `src/79_seqpar_mpi/m_vtorho.F90`
- `m_wvl_wfsinp.F90` from `src/79_seqpar_mpi/m_wvl_wfsinp.F90`
- `m_gstate.F90` from `src/95_drive/m_gstate.F90`
- `m_dtset.F90` from `src/44_abitypes_defs/m_dtset.F90`
- `m_dtfil.F90` from `src/44_abitypes_defs/m_dtfil.F90`
- `m_invars1.F90` from `src/57_iovars/m_invars1.F90`
- `m_invars2.F90` from `src/57_iovars/m_invars2.F90`
- `variables_abinit.py` from `abimkdocs/variables_abinit.py`
- `abinit_guide.md` from `doc/guide/abinit.md`
- `PseudosPAW.md` from `doc/topics/_PseudosPAW.md`

## Confirmed Local-Source Facts

- `m_dtset.F90` line 748 and `variables_abinit.py` lines 23289-23304:
  `wfinit` defaults to `0`; documented values are `0` for random
  wavefunctions, `1` for atomic orbitals plus random numbers, and `2` for
  atomic orbitals without random numbers.
- `variables_abinit.py` lines 9981-9999: in ground-state calculations, if both
  `irdwfk` and `getwfk` are zero, ABINIT initializes wavefunctions with random
  numbers; if `irdwfk=1`, it reads prior `_WFK` wavefunctions from disk.
- `variables_abinit.py` lines 7188-7221 and 24876-24888: `getwfk` and
  `getwfk_filepath` are alternatives for taking starting wavefunctions from a
  previous dataset or explicitly named WFK file.
- `m_dtfil.F90` lines 570-585 and 819-841: ABINIT builds the WFK filename from
  `getwfk`, `irdwfk`, and `getwfk_filepath`; the resulting `will_read` flag is
  stored as `dtfil%ireadwf`, and `fnamewffk` is passed forward.
- `m_gstate.F90` lines 745-779: the ground-state driver allocates `cg` and
  `eigen`, then calls `inwffil` with `dtfil%ireadwf` and `dtfil%fnamewffk`.
- `m_inwffil.F90` lines 149-152: `ireadwf=0` means initialize with random
  numbers or zeros; `ireadwf=1` means read from disk and initialize missing
  higher bands with random numbers or zeros.
- `m_inwffil.F90` lines 144-149 and 3091-3190: for ground-state eigenvectors
  (`formeig=0`), missing/new bands are initialized with random coefficients;
  for response-function eigenvectors (`formeig=1`), missing/new bands are set
  to zero.
- `m_inwffil.F90` lines 246-252: when `wfoptalg` is `1` or `111`, ABINIT uses a
  newer random-number algorithm because Chebyshev filtering is more sensitive
  to random-number quality; otherwise it uses a compatibility algorithm.
- `m_inwffil.F90` lines 3091-3184: `wfconv` fills missing bands with complex
  random coefficients based on deterministic seeds from band, spinor, plane
  wave, and, in parallel cases, G-vector data; it then applies `cg_envlop` to
  reduce high-kinetic-energy content.
- `m_inwffil.F90` lines 3213-3219: ground-state wavefunctions are
  orthogonalized before leaving `wfconv` when `optorth=1` and the parallel mode
  permits the local orthogonalization path.
- `m_vtorho.F90` lines 1141-1148: at the first ground-state iteration of the
  first relaxation step, if `wfinit` is nonzero, ABINIT calls `cg_from_atoms` to
  replace/improve the initialized wavefunctions with atomic-orbital Bloch sums.
- `m_inwffil.F90` lines 3395-3578: `cg_from_atoms` constructs Bloch sums of
  pseudo-atomic orbitals in the plane-wave basis using structure factors,
  spherical harmonics, and radial pseudopotential tabulated functions; for
  `wfinit=1`, it applies a small random complex perturbation to the atomic
  orbital phase/amplitude.
- `m_inwffil.F90` lines 3483-3490: the atomic-orbital path is limited; it
  returns without action for unsupported cases, including spinor calculations,
  PAW, or pseudopotentials without required pseudized atomic wavefunctions.
- `m_inwffil.F90` lines 3602-3603: after constructing atomic-orbital starting
  states, ABINIT performs a subspace rotation/diagonalization with the current
  Hamiltonian.
- `PseudosPAW.md` lines 44-46: ABINIT documentation says UPF2 can contain
  atomic orbitals from which ABINIT can compute an initial Hamiltonian,
  diagonalize it, and generate a good starting density and potential; this is
  activated with `wfinit=2`.
- `m_wvl_wfsinp.F90` lines 398-560: in the wavelet path, scratch initialization
  is delegated to BigDFT-style `input_wf_diag`, which allocates/calculates the
  wavefunctions rather than using the plane-wave `wfconv` random fill path.

## Reusable Probe Elements

- ABINIT's documented default ground-state scratch start is random
  wavefunctions, not atomic orbitals. This is useful as a third-party contrast
  against QE/GPAW, whose defaults prefer atomic-orbital starts.
- The ordinary plane-wave scratch path flows through `gstate -> inwffil ->
  newkpt/wfconv`; with no input WFK bands, `wfconv` generates random
  coefficients, damps them with an envelope, and orthogonalizes them.
- ABINIT also has an explicit `wfinit` atomic-orbital path. When enabled and
  supported by the pseudopotential data, it builds Bloch sums of pseudized
  atomic orbitals, optionally randomizes them (`wfinit=1`), and diagonalizes
  the Hamiltonian in that subspace.
- Disk-start behavior is controlled by `irdwfk`, `getwfk`, or
  `getwfk_filepath`; missing bands beyond the read WFK content fall back to the
  same random-or-zero completion policy.


