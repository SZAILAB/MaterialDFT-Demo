from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from materialdft.backends.types import BackendExecutionError, BackendRunResult
from materialdft.core.store import RunPaths
from materialdft.execution.io import PreparationError, prepare_inputs
from materialdft.execution.runner import run_vasp
from materialdft.models import SimulationSpec
from materialdft.parsers.vasprun import (
    ParserError,
    extract_effective_settings_from_vasprun,
    parse_vasprun_output,
)


class VaspWrapperBackend:
    name = "vasp_wrapper"

    def __init__(
        self,
        *,
        vasp_bin: Path,
        default_potcar_root: Path | None,
        default_potcar_set: str | None,
    ):
        self.vasp_bin = vasp_bin
        self.default_potcar_root = default_potcar_root
        self.default_potcar_set = default_potcar_set

    def _tail(self, path: Path, lines: int = 60) -> str:
        if not path.exists():
            return ""
        content = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        return "\n".join(content[-lines:])

    def _extract_termination_msg(self, *, stderr_tail: str, stdout_tail: str) -> str:
        for blob in (stderr_tail, stdout_tail):
            for line in reversed(blob.splitlines()):
                cleaned = line.strip()
                if cleaned:
                    return cleaned
        return ""

    def _resolve_vasp_bin(self) -> Path:
        candidate = self.vasp_bin
        raw = str(candidate)
        if candidate.exists():
            return candidate
        # Treat plain executable names as PATH lookups.
        if "/" not in raw and "\\" not in raw:
            resolved = shutil.which(raw)
            if resolved:
                return Path(resolved).resolve()
        return candidate

    def _error_output(
        self,
        error_type: str,
        stage: str,
        message: str,
        *,
        exit_code: int | None = None,
        raw_message: str | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": "error",
            "error": {
                "type": error_type,
                "stage": stage,
                "message": message,
            },
        }
        if exit_code is not None:
            out["error"]["exit_code"] = int(exit_code)
        if raw_message:
            out["raw_vasp_termination_msg"] = raw_message
        return out

    def _scf_diagnostics(self, output: dict[str, Any]) -> dict[str, Any]:
        return {
            "steps": output.get("scf_steps"),
            "converged": output.get("converged_electronic"),
            "stop_reason": output.get("electronic_stop_reason"),
        }

    def _ionic_diagnostics(self, mode: str, output: dict[str, Any]) -> dict[str, Any]:
        if mode != "relax":
            return {"available": False, "reason": "mode_is_static"}
        return {
            "available": True,
            "steps": output.get("ionic_steps"),
            "converged": output.get("converged_ionic"),
            "stop_reason": output.get("ionic_stop_reason"),
        }

    def _error_diagnostics(self, output: dict[str, Any]) -> list[dict[str, Any]]:
        if output.get("status") != "error":
            return []
        err = output.get("error", {})
        return [
            {
                "type": err.get("type"),
                "stage": err.get("stage"),
                "message": err.get("message"),
                "exit_code": err.get("exit_code"),
                "raw_vasp_termination_msg": output.get("raw_vasp_termination_msg"),
            }
        ]

    def execute(self, spec: SimulationSpec, paths: RunPaths) -> BackendRunResult:
        vasp_bin = self._resolve_vasp_bin()
        if not vasp_bin.exists():
            raise BackendExecutionError(f"VASP binary not found: {vasp_bin}", "RUNTIME_ERROR", "PREPARE")

        try:
            prepared = prepare_inputs(
                spec=spec,
                workdir=paths.artifacts_dir,
                default_potcar_root=self.default_potcar_root,
                default_potcar_set=self.default_potcar_set,
            )
        except PreparationError as exc:
            raise BackendExecutionError(str(exc), exc.error_type, exc.stage) from exc

        timeout_sec = int(spec.runtime_policy.get("timeout_sec", 1800))
        omp_num_threads = int(
            spec.runtime_policy.get("omp_num_threads", spec.resources.get("omp_num_threads", 1))
        )
        outcome = run_vasp(
            workdir=prepared.workdir,
            vasp_bin=vasp_bin,
            timeout_sec=timeout_sec,
            omp_num_threads=omp_num_threads,
        )
        stdout_tail = self._tail(outcome.stdout_path)
        stderr_tail = self._tail(outcome.stderr_path)
        termination_msg = self._extract_termination_msg(stderr_tail=stderr_tail, stdout_tail=stdout_tail)

        run_meta: dict[str, Any] = {
            "backend": self.name,
            "vasp_bin": str(vasp_bin),
            "workdir": str(prepared.workdir),
            "timeout_sec": timeout_sec,
            "omp_num_threads": omp_num_threads,
            "return_code": outcome.return_code,
            "timed_out": outcome.timed_out,
            "elapsed_sec": outcome.elapsed_sec,
        }
        diagnostics: dict[str, Any] = {
            "backend": self.name,
            "execution": {
                "return_code": outcome.return_code,
                "timed_out": outcome.timed_out,
                "elapsed_sec": outcome.elapsed_sec,
                "stdout_tail": stdout_tail,
                "stderr_tail": stderr_tail,
            },
        }

        if outcome.timed_out:
            output = self._error_output(
                "TIMEOUT",
                "SCF",
                f"VASP run timed out after {timeout_sec} seconds",
                exit_code=outcome.return_code,
                raw_message=termination_msg,
            )
            diagnostics["scf"] = {"steps": None, "converged": False, "stop_reason": "other"}
            diagnostics["ionic"] = self._ionic_diagnostics(spec.mode, output)
            diagnostics["errors"] = self._error_diagnostics(output)
            return BackendRunResult(output=output, diagnostics=diagnostics, run_meta=run_meta)

        vasprun_path = prepared.workdir / "vasprun.xml"
        if not vasprun_path.exists():
            output = self._error_output(
                "RUNTIME_ERROR",
                "POSTPROCESS",
                "vasprun.xml not found after VASP execution",
                exit_code=outcome.return_code,
                raw_message=termination_msg,
            )
            diagnostics["scf"] = {"steps": None, "converged": False, "stop_reason": "other"}
            diagnostics["ionic"] = self._ionic_diagnostics(spec.mode, output)
            diagnostics["errors"] = self._error_diagnostics(output)
            return BackendRunResult(output=output, diagnostics=diagnostics, run_meta=run_meta)

        atom_count = len(spec.input.get("structure", {}).get("atoms", []))
        settings = spec.input.get("settings", {})
        try:
            output = parse_vasprun_output(
                vasprun_path=vasprun_path,
                mode=spec.mode,
                settings=settings,
                atom_count=atom_count,
            )
        except ParserError as exc:
            raise BackendExecutionError(str(exc), "RUNTIME_ERROR", "POSTPROCESS") from exc
        run_meta.update(extract_effective_settings_from_vasprun(vasprun_path=vasprun_path, settings=settings))

        if outcome.return_code != 0 and output.get("status") == "ok":
            output = self._error_output(
                "RUNTIME_ERROR",
                "SCF",
                "VASP exited with non-zero return code",
                exit_code=outcome.return_code,
                raw_message=termination_msg,
            )

        if output.get("status") == "error":
            if "raw_vasp_termination_msg" not in output and termination_msg:
                output["raw_vasp_termination_msg"] = termination_msg
        elif termination_msg and "raw_vasp_termination_msg" not in output:
            output["raw_vasp_termination_msg"] = termination_msg

        diagnostics["scf"] = self._scf_diagnostics(output)
        diagnostics["ionic"] = self._ionic_diagnostics(spec.mode, output)
        diagnostics["errors"] = self._error_diagnostics(output)
        return BackendRunResult(output=output, diagnostics=diagnostics, run_meta=run_meta)
