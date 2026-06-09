from __future__ import annotations

from pathlib import Path

from materialdft.backends.cpp_core import CppCoreBackend
from materialdft.backends.types import Backend
from materialdft.backends.vasp_wrapper import VaspWrapperBackend
from materialdft.config import SUPPORTED_BACKENDS


def create_backend(
    name: str,
    *,
    vasp_bin: Path,
    default_potcar_root: Path | None,
    default_potcar_set: str | None,
) -> Backend:
    normalized = (name or "vasp_wrapper").strip().lower()
    if normalized == "vasp_wrapper":
        return VaspWrapperBackend(
            vasp_bin=vasp_bin,
            default_potcar_root=default_potcar_root,
            default_potcar_set=default_potcar_set,
        )
    if normalized == "cpp_core":
        return CppCoreBackend(
            default_potcar_root=default_potcar_root,
            default_potcar_set=default_potcar_set,
        )
    supported = ", ".join(SUPPORTED_BACKENDS)
    raise ValueError(f"unsupported backend={name!r}; expected one of: {supported}")
