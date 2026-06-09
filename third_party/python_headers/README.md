# Vendored Python C Headers

This directory contains vendored Python 3.12 C headers used only as a
fallback for compiling `cpp_core` when system `python3-dev` headers
are unavailable.

Build policy:

- Prefer system Python development headers (`find_package(Python3 ... Development.Module)`).
- Use these vendored headers only as fallback to keep constrained/offline
  environments buildable.

Source used for this snapshot:

- Ubuntu package `libpython3.12-dev` version `3.12.3-1ubuntu0.11`
- Header roots:
  - `usr/include/python3.12`
  - `usr/include/x86_64-linux-gnu/python3.12`

These headers are part of CPython and are distributed under the Python
Software Foundation License.
