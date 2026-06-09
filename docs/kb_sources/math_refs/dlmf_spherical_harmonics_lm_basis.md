# DLMF Spherical Harmonics LM Basis Cardinality

Source: NIST Digital Library of Mathematical Functions, section 14.30,
https://dlmf.nist.gov/14.30
Local archive:
- `docs/kb_sources/dlmf/dlmf_14_30_spherical_harmonics.html`
- `docs/kb_sources/dlmf/dlmf_14_30_E1.tex`
- `docs/kb_sources/dlmf/dlmf_14_30_E8.tex`
Access date: 2026-05-20
Original format: HTML with per-equation TeX endpoints
Conversion method: downloaded the full HTML page and the exact per-equation TeX
endpoints; this note mirrors only the facts needed for indexing.

Copyright/provenance note: this file contains only short mathematical formulas
and local paraphrase for provenance. Use the local archives above as the
offline source of record; use the URL only as provenance.

## DLMF 14.30.E1

Endpoint checked and archived locally:
`docs/kb_sources/dlmf/dlmf_14_30_E1.tex`

Formula archived:

```tex
Y_{{l},{m}}(\theta,\phi)=
\left(\frac{(l-m)!(2l+1)}{4\pi(l+m)!}\right)^{1/2}
e^{im\phi}\mathsf{P}^{m}_{l}(\cos\theta)
```

DLMF section 14.30 defines spherical harmonics with nonnegative integer degree
`l` and integer order `m` satisfying `|m| <= l`.

## DLMF 14.30.E8

Endpoint checked and archived locally:
`docs/kb_sources/dlmf/dlmf_14_30_E8.tex`

Formula archived:

```tex
\int_0^{2\pi}\int_0^\pi
\overline{Y_{l_1,m_1}(\theta,\phi)}Y_{l_2,m_2}(\theta,\phi)
\sin\theta\,d\theta\,d\phi
= \delta_{l_1,l_2}\delta_{m_1,m_2}
```

This gives the orthonormality convention for the complex spherical harmonics.
The MaterialDFT LM occupancy size helper only needs the cardinality of the `(L,M)`
basis, not a specific real-vs-complex ordering.

## LM Cardinality

At fixed `L`, the integer `M` values are:

```text
-L, -L+1, ..., L-1, L
```

That set has `2L+1` elements. Therefore the number of LM components through
`lmax` is:

```text
sum_{L=0}^{lmax} (2L+1) = (lmax+1)^2
```
