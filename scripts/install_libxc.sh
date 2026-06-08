#!/bin/bash
set -euo pipefail

LIBXC_SRC="${1:-${MaterialDFT_LIBXC_SRC:-}}"
PREFIX="${2:-${MaterialDFT_LIBXC_PREFIX:-$HOME/.local}}"

if [[ -z "${LIBXC_SRC}" ]]; then
  echo "usage: $0 <libxc-source-dir> [install-prefix]" >&2
  echo "or set MaterialDFT_LIBXC_SRC and optionally MaterialDFT_LIBXC_PREFIX" >&2
  exit 2
fi

if [[ ! -d "${LIBXC_SRC}" ]]; then
  echo "libxc source directory not found: ${LIBXC_SRC}" >&2
  exit 2
fi

cd "$LIBXC_SRC"
cmake -B build -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
cmake --install build
echo "Libxc installed to $PREFIX"
