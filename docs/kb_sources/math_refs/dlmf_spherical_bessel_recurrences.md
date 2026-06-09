# DLMF Spherical Bessel Recurrences

Source: NIST Digital Library of Mathematical Functions, section 10.51,
https://dlmf.nist.gov/10.51
Local archive:
- `docs/kb_sources/dlmf/dlmf_10_51_spherical_bessel_recurrences.html`
- `docs/kb_sources/dlmf/dlmf_10_51_E1a.tex`
- `docs/kb_sources/dlmf/dlmf_10_51_E2b.tex`
Access date: 2026-05-20
Original format: HTML with per-equation TeX endpoints
Conversion method: downloaded the full HTML page and the exact per-equation TeX
endpoints; this note mirrors only the formulas needed for indexing.

Copyright/provenance note: this file contains only short mathematical formulas
and local paraphrase for provenance. Use the local archives above as the
offline source of record; use the URL only as provenance.

## DLMF 10.51.E1a

Endpoint checked and archived locally:
`docs/kb_sources/dlmf/dlmf_10_51_E1a.tex`

Formula archived:

```tex
f_{n-1}(z)+f_{n+1}(z)=((2n+1)/z)f_{n}(z)
```

For spherical Bessel functions, take `f_n = j_n`. Applying this with index
`n+1` gives:

```text
j_n(z) + j_{n+2}(z) = ((2n+3)/z) j_{n+1}(z)
```

## DLMF 10.51.E2b

Endpoint checked and archived locally:
`docs/kb_sources/dlmf/dlmf_10_51_E2b.tex`

Formula archived:

```tex
f_{n}^{\prime}(z)=-f_{n+1}(z)+(n/z)f_{n}(z)
```

For spherical Bessel functions, take `f_n = j_n`.
