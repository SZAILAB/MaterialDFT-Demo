# LibXC Local Source Archives

Access date: 2026-05-20

These files are local archives of public LibXC source files from the upstream
`devel` branch. They are used only as public, open-source formula references
for MaterialDFT Phase 1.5/1.6 source collection. Original format: C source files
downloaded from GitLab raw URLs. No conversion was applied.

Upstream project:
- https://gitlab.com/libxc/libxc
- https://libxc.gitlab.io/

Archived files:

- `lda_x.c`
  - URL: https://gitlab.com/libxc/libxc/-/raw/devel/src/lda_x.c
  - Purpose: LibXC metadata and wrapper for Slater LDA exchange.

- `lda_c_pw.c`
  - URL: https://gitlab.com/libxc/libxc/-/raw/devel/src/lda_c_pw.c
  - Purpose: LibXC metadata and coefficients for Perdew-Wang LDA
    correlation, including the modified constants used by the original PBE
    routine.

- `gga_x_pbe.c`
  - URL: https://gitlab.com/libxc/libxc/-/raw/devel/src/gga_x_pbe.c
  - Purpose: LibXC metadata and default PBE exchange parameters.

- `gga_c_pbe.c`
  - URL: https://gitlab.com/libxc/libxc/-/raw/devel/src/gga_c_pbe.c
  - Purpose: LibXC metadata and default PBE correlation parameters.

- `maple2c/lda_exc/lda_x.c`
  - URL:
    https://gitlab.com/libxc/libxc/-/raw/devel/src/maple2c/lda_exc/lda_x.c
  - Purpose: generated Slater LDA exchange formula and derivatives.

- `maple2c/lda_exc/lda_c_pw.c`
  - URL:
    https://gitlab.com/libxc/libxc/-/raw/devel/src/maple2c/lda_exc/lda_c_pw.c
  - Purpose: generated Perdew-Wang LDA correlation formula and derivatives.

- `maple2c/gga_exc/gga_x_pbe.c`
  - URL:
    https://gitlab.com/libxc/libxc/-/raw/devel/src/maple2c/gga_exc/gga_x_pbe.c
  - Purpose: generated PBE exchange enhancement formula and derivatives.

- `maple2c/gga_exc/gga_c_pbe.c`
  - URL:
    https://gitlab.com/libxc/libxc/-/raw/devel/src/maple2c/gga_exc/gga_c_pbe.c
  - Purpose: generated PBE correlation formula and derivatives.

- `libxc_manual.html`
  - URL: https://libxc.gitlab.io/
  - Purpose: local landing page for LibXC documentation/provenance.

Notes:

- These files are not MaterialDFT implementation sources.
- The generated `maple2c` files are large and mechanically generated. Prefer
  using them to verify constants, formula structure, and derivative availability
  rather than copying generated algebra into MaterialDFT.
