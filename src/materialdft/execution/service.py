from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from materialdft.backends import BackendExecutionError, create_backend
from materialdft.contracts.manifest import build_manifest
from materialdft.core.store import RunStore
from materialdft.models import RunResultEnvelope, RunStatus


class RunExecutionService:
    def __init__(
        self,
        store: RunStore,
        vasp_bin: Path,
        default_potcar_root: Path | None,
        default_potcar_set: str | None,
        *,
        backend_name: str = "vasp_wrapper",
    ):
        self.store = store
        self.backend_name = backend_name
        self.backend = create_backend(
            backend_name,
            vasp_bin=vasp_bin,
            default_potcar_root=default_potcar_root,
            default_potcar_set=default_potcar_set,
        )

    def _utcnow(self) -> datetime:
        return datetime.now(timezone.utc)

    def _extract_termination_msg(self, *, stderr_tail: str, stdout_tail: str) -> str:
        for blob in (stderr_tail, stdout_tail):
            for line in reversed(blob.splitlines()):
                cleaned = line.strip()
                if cleaned:
                    return cleaned
        return ""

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

    def _derive_run_status(self, output: dict[str, Any]) -> RunStatus:
        if output.get("status") == "ok":
            return RunStatus.SUCCEEDED
        if output.get("status") != "error":
            return RunStatus.FAILED
        err = output.get("error", {})
        return RunStatus.TIMEOUT if err.get("type") == "TIMEOUT" else RunStatus.FAILED

    def _normalize_backend_output(self, output: dict[str, Any]) -> dict[str, Any]:
        status = output.get("status")
        if status in {"ok", "error"}:
            return output
        return self._error_output(
            "RUNTIME_ERROR",
            "POSTPROCESS",
            f"backend returned invalid output.status={status!r}; expected 'ok' or 'error'",
        )

    def _augment_diagnostics(
        self,
        output: dict[str, Any],
        diagnostics: dict[str, Any],
        mode: str,
    ) -> dict[str, Any]:
        merged = dict(diagnostics)
        merged["backend"] = self.backend.name

        merged.setdefault(
            "scf",
            {
                "steps": output.get("scf_steps"),
                "converged": output.get("converged_electronic"),
                "stop_reason": output.get("electronic_stop_reason"),
            },
        )

        if mode == "relax":
            merged.setdefault(
                "ionic",
                {
                    "available": True,
                    "steps": output.get("ionic_steps"),
                    "converged": output.get("converged_ionic"),
                    "stop_reason": output.get("ionic_stop_reason"),
                },
            )
        else:
            merged.setdefault("ionic", {"available": False, "reason": "mode_is_static"})

        errors = merged.get("errors")
        if not isinstance(errors, list):
            errors = []
        if output.get("status") == "error":
            err = output.get("error", {})
            new_error = {
                "type": err.get("type"),
                "stage": err.get("stage"),
                "message": err.get("message"),
                "exit_code": err.get("exit_code"),
                "raw_vasp_termination_msg": output.get("raw_vasp_termination_msg"),
            }
            duplicate = False
            for item in errors:
                if not isinstance(item, dict):
                    continue
                if (
                    item.get("type") == new_error["type"]
                    and item.get("stage") == new_error["stage"]
                    and item.get("message") == new_error["message"]
                ):
                    duplicate = True
                    break
            if not duplicate:
                errors.append(new_error)
        merged["errors"] = errors
        return merged

    def execute_run(self, run_id: str) -> None:
        spec = self.store.get_spec(run_id)
        summary = self.store.get_summary(run_id)
        if summary.status == RunStatus.CANCELED:
            return

        self.store.update_status(run_id, RunStatus.RUNNING)
        paths = self.store.get_paths(run_id)

        start = self._utcnow()
        diagnostics: dict[str, Any]
        run_meta: dict[str, Any] = {
            "run_id": run_id,
            "start_utc": start.isoformat(),
            "backend": self.backend.name,
        }

        output: dict[str, Any]

        try:
            backend_result = self.backend.execute(spec, paths)
            output = self._normalize_backend_output(dict(backend_result.output))
            diagnostics = self._augment_diagnostics(output, backend_result.diagnostics, spec.mode)
            run_meta.update(backend_result.run_meta)
        except BackendExecutionError as exc:
            output = self._error_output(
                exc.error_type,
                exc.stage,
                str(exc),
                exit_code=exc.exit_code,
                raw_message=exc.raw_message,
            )
            diagnostics = self._augment_diagnostics(output, {}, spec.mode)
        except Exception as exc:
            output = self._error_output("RUNTIME_ERROR", "POSTPROCESS", f"unexpected execution error: {exc}")
            diagnostics = self._augment_diagnostics(output, {}, spec.mode)

        end = self._utcnow()
        run_meta["backend"] = self.backend.name
        run_meta["end_utc"] = end.isoformat()
        run_env = {
            "omp_threads": int(spec.runtime_policy.get("omp_num_threads", spec.resources.get("omp_num_threads", 1))),
            "backend": self.backend.name,
        }

        manifest = build_manifest(
            spec=spec,
            output=output,
            paths=paths,
            oracle_version=spec.behavior_target,
            run_env=run_env,
        )

        envelope = RunResultEnvelope(
            run_id=run_id,
            status=self._derive_run_status(output),
            output=manifest["output"],
            diagnostics=diagnostics,
            artifacts={"run_dir": str(paths.run_dir), "artifacts_dir": str(paths.artifacts_dir)},
            run_meta=run_meta,
            contract=manifest,
        )
        self.store.write_result(run_id, envelope)
