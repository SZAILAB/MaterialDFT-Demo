from __future__ import annotations

import os
import shutil
from pathlib import Path

API_VERSION = "replica-api-v1"
BEHAVIOR_TARGET = "vasp-6.5.1"
CONTRACT_VERSION = "vasp-contract-v0"
SUPPORTED_BACKENDS = ("vasp_wrapper", "cpp_core")


def default_runs_dir() -> Path:
    return Path(os.environ.get("MaterialDFT_RUNS_DIR", "runs")).resolve()


def default_vasp_bin() -> Path:
    for item in (os.environ.get("MaterialDFT_VASP_BIN"), os.environ.get("VASP_STD_BIN")):
        if not item:
            continue
        path = Path(item)
        if path.is_absolute():
            return path.expanduser().resolve()
        if "/" in item:
            return path.expanduser().resolve()
        resolved = shutil.which(item)
        if resolved:
            return Path(resolved).resolve()
        return path
    resolved = shutil.which("vasp_std")
    if resolved:
        return Path(resolved).resolve()
    return Path("vasp_std")


def default_potcar_root() -> Path | None:
    value = os.environ.get("MaterialDFT_POTCAR_ROOT") or os.environ.get("POTCAR_LIB")
    if not value:
        return None
    return Path(value).resolve()


def default_potcar_set() -> str | None:
    return os.environ.get("MaterialDFT_POTCAR_SET") or os.environ.get("POTCAR_SET")


def default_backend() -> str:
    raw = (os.environ.get("MaterialDFT_BACKEND") or "vasp_wrapper").strip().lower()
    if raw in SUPPORTED_BACKENDS:
        return raw
    return "vasp_wrapper"
