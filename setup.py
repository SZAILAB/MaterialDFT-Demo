from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    def __init__(self, name: str, sourcedir: str = ""):
        super().__init__(name, sources=[])
        self.sourcedir = str(Path(sourcedir).resolve())


class CMakeBuild(build_ext):
    def build_extension(self, ext: Extension) -> None:
        if not isinstance(ext, CMakeExtension):
            super().build_extension(ext)
            return

        ext_fullpath = Path(self.get_ext_fullpath(ext.name)).resolve()
        extdir = ext_fullpath.parent
        cfg = "Debug" if self.debug else "Release"

        build_temp = Path(self.build_temp) / ext.name
        build_temp.mkdir(parents=True, exist_ok=True)

        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-DCMAKE_BUILD_TYPE={cfg}",
        ]
        use_libxc_raw = os.environ.get("MaterialDFT_USE_LIBXC")
        if use_libxc_raw is not None:
            use_libxc = use_libxc_raw.strip().lower() not in {"0", "false", "no", "off"}
            cmake_args.append(f"-DMaterialDFT_USE_LIBXC={'ON' if use_libxc else 'OFF'}")
            if use_libxc:
                prefix_raw = os.environ.get("MaterialDFT_LIBXC_PREFIX", "").strip()
                if prefix_raw:
                    expanded = Path(os.path.expandvars(prefix_raw)).expanduser().resolve()
                    cmake_args.append(f"-DMaterialDFT_LIBXC_PREFIX={expanded}")
                else:
                    default_prefix = Path(ext.sourcedir) / "third_party" / "libxc"
                    if default_prefix.exists():
                        cmake_args.append(f"-DMaterialDFT_LIBXC_PREFIX={default_prefix.resolve()}")
        cmake_args_env = os.environ.get("CMAKE_ARGS", "").strip()
        if cmake_args_env:
            cmake_args.extend(shlex.split(cmake_args_env))
        build_args = ["--config", cfg]

        subprocess.run(["cmake", ext.sourcedir, *cmake_args], cwd=build_temp, check=True)
        subprocess.run(["cmake", "--build", ".", *build_args], cwd=build_temp, check=True)


def _build_cpp_core_enabled() -> bool:
    raw = os.environ.get("MaterialDFT_BUILD_CPP_CORE", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


_ENABLE_CPP_CORE = _build_cpp_core_enabled()


setup(
    ext_modules=[CMakeExtension("materialdft_cpp_core._materialdft_cpp_core")] if _ENABLE_CPP_CORE else [],
    cmdclass={"build_ext": CMakeBuild} if _ENABLE_CPP_CORE else {},
)
