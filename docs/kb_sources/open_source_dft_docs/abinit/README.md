# ABINIT Third-Party Probe Archive

Access date: 2026-05-20; initial-wavefunction files added 2026-05-29
Source root: `/home/gpu-test/vasp_project/abinit`
Role: third-party probe evidence only; not VASP-direct evidence.

Archived files:
- `initial_wavefunctions.md`: local summary of ABINIT documentation/source evidence for initial wave-function construction.
- `m_frskerker1.F90` from `src/62_cg_noabirule/m_frskerker1.F90`: real-space Kerker-like residual preconditioning with a dielectric length and Laplacian.
- `m_frskerker2.F90` from `src/62_cg_noabirule/m_frskerker2.F90`: local dielectric-length variant of the same preconditioned residual machinery.
- `m_pawrad.F90` from `shared/libpaw/src/m_pawrad.F90`: PAW radial meshes, generalized Simpson integration, radius lookup, and radial Poisson solver.
- `m_paw_denpot.F90` from `src/65_paw/m_paw_denpot.F90`: PAW one-center density/potential construction, spherical Hartree calls, and `r=0` extrapolation usage.
- `m_inwffil.F90` from `src/79_seqpar_mpi/m_inwffil.F90`: main plane-wave wavefunction initialization, WFK read/restart, random/zero completion, envelope damping, orthogonalization, and optional atomic-orbital `cg_from_atoms` helper.
- `m_vtorho.F90` from `src/79_seqpar_mpi/m_vtorho.F90`: first-iteration `wfinit` hook that calls `cg_from_atoms` before `vtowfk`.
- `m_wvl_wfsinp.F90` from `src/79_seqpar_mpi/m_wvl_wfsinp.F90`: wavelet scratch/disk/reformat wavefunction initialization wrappers.
- `m_gstate.F90` from `src/95_drive/m_gstate.F90`: ground-state driver allocation and call into `inwffil`.
- `m_dtset.F90` from `src/44_abitypes_defs/m_dtset.F90`: dataset defaults including `wfinit=0`, `getwfk=0`, and `irdwfk=0`.
- `m_dtfil.F90` from `src/44_abitypes_defs/m_dtfil.F90`: WFK file-name/read-flag construction from `irdwfk`, `getwfk`, and `getwfk_filepath`.
- `m_invars1.F90` and `m_invars2.F90` from `src/57_iovars/`: defaults and parsing for wavefunction-start input variables.
- `variables_abinit.py` from `abimkdocs/variables_abinit.py`: generated input-variable documentation for `irdwfk`, `getwfk`, `getwfk_filepath`, and `wfinit`.
- `abinit_guide.md` from `doc/guide/abinit.md`: user-guide output description mentioning `inwffil` wavefunction initialization reports.
- `PseudosPAW.md` from `doc/topics/_PseudosPAW.md`: documentation of UPF2 atomic-orbital data and `wfinit=2` startup.

These files are useful for designing probes around mixing metrics, radial-grid quadrature, finite radial meshes, and PAW one-center conventions. They do not prove VASP/MaterialDFT-specific constants.
The initial-wavefunction files are useful for comparing third-party DFT
scratch-start policies: ABINIT defaults to random ground-state wavefunctions,
with an explicit `wfinit` atomic-orbital path when pseudized atomic orbitals
are available.
