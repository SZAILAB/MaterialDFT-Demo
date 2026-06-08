# MaterialDFT kb-fix-justified KB Sources

This directory is the Phase 1.5 offline public-KB library for the
`kb-fix-justified` campaign.

Each archived source should include provenance: original URL or DOI, access
date, original format, and any conversion method used.

Layout:

- `kb_sources_index.md`: primary lookup table from MaterialDFT target area to
  archived public sources.
- `math_refs/`: mathematical identities, special-function references, and
  numerical-analysis references.
- `dlmf/`: locally archived DLMF HTML pages and exact per-equation TeX endpoint
  files used by `math_refs/`.
- `vasp_wiki/`: locally archived VASP wiki pages.
- `papers/`: locally archived public papers or legal citation notes for papers
  that cannot be redistributed.
- `open_source_dft_docs/`: public documentation from open-source DFT projects.
- `wikipedia/`: archived general algorithm or physics background pages.
- `notes/`: synthesis and audit notes for target areas.

Phase 1.6 should start from `kb_sources_index.md`, verify the cited archived
source text, and then write new KB-rewrite commits that cite the exact local
source files and sections used.

Offline rule: every source cited by `kb_sources_index.md` must have a local
archive file under this directory. External URLs and DOIs are provenance only;
Phase 1.6 should not need network access to verify a cited source.
