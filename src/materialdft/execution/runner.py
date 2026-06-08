from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExecutionOutcome:
    return_code: int
    timed_out: bool
    elapsed_sec: float
    stdout_path: Path
    stderr_path: Path


def run_vasp(
    workdir: Path,
    vasp_bin: Path,
    timeout_sec: int,
    omp_num_threads: int,
) -> ExecutionOutcome:
    if timeout_sec < 1:
        raise ValueError("timeout_sec must be >= 1")
    if omp_num_threads < 1:
        raise ValueError("omp_num_threads must be >= 1")

    stdout_path = workdir / "vasp.stdout"
    stderr_path = workdir / "vasp.stderr"

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_num_threads)

    timed_out = False
    return_code = 1
    start = time.perf_counter()
    with stdout_path.open("w", encoding="utf-8") as out, stderr_path.open("w", encoding="utf-8") as err:
        try:
            proc = subprocess.run(
                [str(vasp_bin)],
                cwd=str(workdir),
                stdout=out,
                stderr=err,
                check=False,
                timeout=timeout_sec,
                env=env,
            )
            return_code = int(proc.returncode)
        except subprocess.TimeoutExpired:
            timed_out = True
            return_code = 124
    elapsed = time.perf_counter() - start

    return ExecutionOutcome(
        return_code=return_code,
        timed_out=timed_out,
        elapsed_sec=round(elapsed, 3),
        stdout_path=stdout_path,
        stderr_path=stderr_path,
    )
