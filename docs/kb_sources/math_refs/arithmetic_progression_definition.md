# Arithmetic Progression Definition

Source: Wikipedia, "Arithmetic progression",
https://en.wikipedia.org/wiki/Arithmetic_progression
Local archive:
- `docs/kb_sources/wikipedia/arithmetic_progression.html`
Access date: 2026-05-20
Original format: HTML article
Conversion method: downloaded the full HTML page; this note paraphrases the
definition needed for MaterialDFT Phase 1.5 indexing.

Copyright/provenance note: Wikipedia text is available under CC BY-SA. This
file paraphrases the relevant definition instead of copying article text.
Use the local archive above as the offline source of record; use the URL only
as provenance.

## Definition

An arithmetic progression is a sequence whose successive terms differ by a
constant common difference.

Equivalently, with initial value `a0` and common difference `d`, zero-based
terms satisfy:

```text
a_i = a0 + i*d
```

For `cache_uses_uniform_q_step`, the q-grid predicate is this finite-sequence
model plus MaterialDFT-specific numerical guards and tolerances.
