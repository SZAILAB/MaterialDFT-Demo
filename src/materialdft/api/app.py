from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException

from materialdft.config import (
    API_VERSION,
    BEHAVIOR_TARGET,
    CONTRACT_VERSION,
    default_backend,
    default_potcar_root,
    default_potcar_set,
    default_runs_dir,
    default_vasp_bin,
)
from materialdft.core.store import RunNotFoundError, RunNotReadyError, RunStore
from materialdft.execution.service import RunExecutionService
from materialdft.models import ManifestRunRequest, RunStatus, RunSummary, SimulationSpec

VASP_DEFAULT_EDIFF = 1.0e-4


def _load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _spec_from_manifest(req: ManifestRunRequest) -> SimulationSpec:
    manifest_path = Path(req.manifest_path).expanduser().resolve()
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail=f"manifest not found: {manifest_path}")

    raw = _load_manifest(manifest_path)
    mode = raw.get("mode")
    if mode not in {"static", "relax"}:
        raise HTTPException(status_code=422, detail=f"unsupported mode in manifest: {mode}")

    runtime_policy = {
        "source_case_dir": str(manifest_path.parent),
        "description": raw.get("description"),
        "tags": raw.get("tags", []),
    }
    if req.timeout_sec is not None:
        runtime_policy["timeout_sec"] = req.timeout_sec
    if req.omp_num_threads is not None:
        runtime_policy["omp_num_threads"] = req.omp_num_threads
    if req.potcar_root is not None:
        runtime_policy["potcar_root"] = req.potcar_root
    if req.potcar_set is not None:
        runtime_policy["potcar_set"] = req.potcar_set

    return SimulationSpec(
        api_version=API_VERSION,
        behavior_target=BEHAVIOR_TARGET,
        contract_version=CONTRACT_VERSION,
        case_id=raw.get("case_id", manifest_path.parent.name),
        mode=mode,
        input=raw.get("input", {}),
        runtime_policy=runtime_policy,
        resources={"omp_num_threads": req.omp_num_threads or 1},
    )


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {}


def _as_list_of_dicts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    out: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, dict):
            out.append(item)
    return out


def _dict_has_str_key_case_insensitive(mapping: dict[str, Any], key: str) -> bool:
    key_lower = key.lower()
    for existing_key in mapping:
        if isinstance(existing_key, str) and existing_key.lower() == key_lower:
            return True
    return False


def _parse_inputs_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    input_obj = _as_dict(payload.get("input"))
    structure = _as_dict(input_obj.get("structure"))
    settings = _as_dict(input_obj.get("settings"))
    files = _as_dict(input_obj.get("files"))
    potentials = input_obj.get("potentials")
    if not isinstance(potentials, list):
        potentials = []

    if not structure:
        warnings.append("input.structure is missing or empty")
    if not settings:
        warnings.append("input.settings is missing or empty")
    if not files:
        warnings.append("input.files is missing or empty")

    parsed = {
        "case_id": payload.get("case_id"),
        "mode": payload.get("mode"),
        "input": {
            "structure": structure,
            "settings": settings,
            "files": files,
            "potentials": potentials,
        },
    }
    return parsed, warnings


def _validate_inputs_payload(payload: dict[str, Any]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    parsed, parse_warnings = _parse_inputs_payload(payload)
    warnings.extend(parse_warnings)

    mode = parsed.get("mode")
    if mode not in {"static", "relax"}:
        errors.append("mode must be either 'static' or 'relax'")

    input_obj = _as_dict(parsed.get("input"))
    structure = _as_dict(input_obj.get("structure"))
    settings = _as_dict(input_obj.get("settings"))
    files = _as_dict(input_obj.get("files"))

    atoms = structure.get("atoms")
    if not isinstance(atoms, list) or not atoms:
        errors.append("input.structure.atoms must be a non-empty list")

    ediff = settings.get("ediff")
    if ediff is not None and (not isinstance(ediff, (int, float)) or float(ediff) <= 0):
        errors.append("input.settings.ediff must be a positive number when provided")
    rho_tol_inf = settings.get("rho_tol_inf")
    if rho_tol_inf is not None and (not isinstance(rho_tol_inf, (int, float)) or float(rho_tol_inf) <= 0):
        errors.append("input.settings.rho_tol_inf must be a positive number when provided")
    nelmdl = settings.get("nelmdl", settings.get("NELMDL"))
    if nelmdl is not None and not isinstance(nelmdl, int):
        errors.append("input.settings.nelmdl must be an integer when provided")

    for name in ("POSCAR", "INCAR", "KPOINTS"):
        ref = _as_dict(files.get(name))
        path = ref.get("path")
        if not isinstance(path, str) or not path.strip():
            errors.append(f"input.files.{name}.path is required")

    return errors, warnings


def _normalize_inputs_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    normalized = copy.deepcopy(payload)
    changes: list[str] = []

    if normalized.get("api_version") != API_VERSION:
        if "api_version" not in normalized:
            changes.append(f"set api_version={API_VERSION}")
        normalized["api_version"] = API_VERSION
    if normalized.get("behavior_target") != BEHAVIOR_TARGET:
        if "behavior_target" not in normalized:
            changes.append(f"set behavior_target={BEHAVIOR_TARGET}")
        normalized["behavior_target"] = BEHAVIOR_TARGET
    if normalized.get("contract_version") != CONTRACT_VERSION:
        if "contract_version" not in normalized:
            changes.append(f"set contract_version={CONTRACT_VERSION}")
        normalized["contract_version"] = CONTRACT_VERSION

    mode = normalized.get("mode")
    if mode not in {"static", "relax"}:
        normalized["mode"] = "static"
        changes.append("set mode=static")

    input_obj = _as_dict(normalized.get("input"))
    normalized["input"] = input_obj
    settings = _as_dict(input_obj.get("settings"))
    input_obj["settings"] = settings
    files = _as_dict(input_obj.get("files"))
    input_obj["files"] = files

    defaults: dict[str, Any] = {
        "xc": "PBE",
        "encut_ev": 520,
        "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
        "ediff": VASP_DEFAULT_EDIFF,
        "ismear": 0,
        "prec": "Normal",
        "lreal": False,
    }
    for key, value in defaults.items():
        if not _dict_has_str_key_case_insensitive(settings, key):
            settings[key] = copy.deepcopy(value)
            changes.append(f"set input.settings.{key}")

    resources = _as_dict(normalized.get("resources"))
    normalized["resources"] = resources
    if "omp_num_threads" not in resources:
        resources["omp_num_threads"] = 1
        changes.append("set resources.omp_num_threads=1")

    runtime_policy = _as_dict(normalized.get("runtime_policy"))
    normalized["runtime_policy"] = runtime_policy
    if "timeout_sec" not in runtime_policy:
        runtime_policy["timeout_sec"] = 1800
        changes.append("set runtime_policy.timeout_sec=1800")

    return normalized, changes


def _resolve_potentials_payload(payload: dict[str, Any]) -> dict[str, Any]:
    input_obj = _as_dict(payload.get("input"))
    structure = _as_dict(input_obj.get("structure"))
    atoms = structure.get("atoms")
    if not isinstance(atoms, list):
        atoms = []

    elements: list[str] = []
    for atom in atoms:
        if not isinstance(atom, dict):
            continue
        element = atom.get("element")
        if not isinstance(element, str) or not element:
            continue
        if element not in elements:
            elements.append(element)

    hints: dict[str, str] = {}
    for item in input_obj.get("potentials", []):
        if not isinstance(item, dict):
            continue
        element = item.get("element")
        tag = item.get("tag")
        if not isinstance(element, str) or not isinstance(tag, str):
            continue
        hints[element] = tag.split()[-1]

    runtime_policy = _as_dict(payload.get("runtime_policy"))
    root_raw = runtime_policy.get("potcar_root") or payload.get("potcar_root")
    potcar_set = runtime_policy.get("potcar_set") or payload.get("potcar_set")
    root_path: Path | None = None
    if isinstance(root_raw, str) and root_raw.strip():
        root_path = Path(root_raw).expanduser().resolve()
    else:
        root_path = default_potcar_root()
    if root_path is not None and isinstance(potcar_set, str) and potcar_set.strip():
        candidate = root_path / potcar_set
        if candidate.exists():
            root_path = candidate

    resolved: list[dict[str, Any]] = []
    missing: list[str] = []
    for element in elements:
        tag = hints.get(element, element)
        candidate = root_path / tag / "POTCAR" if root_path is not None else None
        exists = bool(candidate and candidate.exists())
        resolved.append(
            {
                "element": element,
                "tag": tag,
                "candidate_path": str(candidate) if candidate else None,
                "exists": exists,
            }
        )
        if not exists:
            missing.append(element)

    status = "ok"
    if not elements:
        status = "error"
    elif missing:
        status = "partial"

    return {
        "status": status,
        "potcar_root": str(root_path) if root_path else None,
        "potcar_set": potcar_set,
        "resolved": resolved,
        "missing_elements": missing,
    }


def create_app(runs_dir: Path | None = None, *, auto_execute: bool = True) -> FastAPI:
    app = FastAPI(title="MaterialDFT Replica API", version=API_VERSION)
    store = RunStore(runs_dir or default_runs_dir())
    backend_name = default_backend()
    executor = RunExecutionService(
        store=store,
        vasp_bin=default_vasp_bin(),
        default_potcar_root=default_potcar_root(),
        default_potcar_set=default_potcar_set(),
        backend_name=backend_name,
    )

    def _get_ready_result(run_id: str) -> Any:
        try:
            return store.get_result(run_id)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"run not found: {exc}") from exc
        except RunNotReadyError as exc:
            raise HTTPException(status_code=409, detail=f"result not ready: {exc}") from exc

    def _execute_calc(spec: SimulationSpec, *, mode: str) -> dict[str, Any]:
        normalized = spec.model_copy(update={"mode": mode})
        summary = store.create_run(normalized)
        executor.execute_run(summary.run_id)
        result = _get_ready_result(summary.run_id)
        return result.model_dump(mode="json")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {
            "status": "ok",
            "api_version": API_VERSION,
            "behavior_target": BEHAVIOR_TARGET,
            "contract_version": CONTRACT_VERSION,
            "vasp_bin": str(default_vasp_bin()),
            "backend": backend_name,
        }

    @app.post("/v1/inputs/parse")
    async def parse_inputs(payload: dict[str, Any]) -> dict[str, Any]:
        parsed, warnings = _parse_inputs_payload(payload)
        return {"status": "ok", "parsed": parsed, "warnings": warnings}

    @app.post("/v1/inputs/validate")
    async def validate_inputs(payload: dict[str, Any]) -> dict[str, Any]:
        errors, warnings = _validate_inputs_payload(payload)
        return {
            "status": "ok" if not errors else "error",
            "valid": not errors,
            "errors": errors,
            "warnings": warnings,
        }

    @app.post("/v1/inputs/normalize")
    async def normalize_inputs(payload: dict[str, Any]) -> dict[str, Any]:
        normalized, changes = _normalize_inputs_payload(payload)
        return {"status": "ok", "normalized": normalized, "changes": changes}

    @app.post("/v1/potentials/resolve")
    async def resolve_potentials(payload: dict[str, Any]) -> dict[str, Any]:
        return _resolve_potentials_payload(payload)

    @app.post("/v1/calc/static")
    async def calc_static(spec: SimulationSpec) -> dict[str, Any]:
        return _execute_calc(spec, mode="static")

    @app.post("/v1/calc/relax")
    async def calc_relax(spec: SimulationSpec) -> dict[str, Any]:
        return _execute_calc(spec, mode="relax")

    @app.get("/v1/runs/{run_id}/diagnostics/scf")
    async def diagnostics_scf(run_id: str) -> Any:
        result = _get_ready_result(run_id)
        diagnostics = _as_dict(result.diagnostics)
        scf = _as_dict(diagnostics.get("scf"))
        if not scf:
            output = _as_dict(result.output)
            scf = {
                "steps": output.get("scf_steps"),
                "converged": output.get("converged_electronic"),
                "stop_reason": output.get("electronic_stop_reason"),
            }
        return {
            "run_id": run_id,
            "backend": result.run_meta.get("backend"),
            "scf": scf,
        }

    @app.get("/v1/runs/{run_id}/diagnostics/ionic")
    async def diagnostics_ionic(run_id: str) -> Any:
        result = _get_ready_result(run_id)
        diagnostics = _as_dict(result.diagnostics)
        ionic = _as_dict(diagnostics.get("ionic"))
        if not ionic:
            output = _as_dict(result.output)
            if result.contract.get("mode") == "relax":
                ionic = {
                    "available": True,
                    "steps": output.get("ionic_steps"),
                    "converged": output.get("converged_ionic"),
                    "stop_reason": output.get("ionic_stop_reason"),
                }
            else:
                ionic = {"available": False, "reason": "mode_is_static"}
        return {
            "run_id": run_id,
            "backend": result.run_meta.get("backend"),
            "ionic": ionic,
        }

    @app.get("/v1/runs/{run_id}/diagnostics/errors")
    async def diagnostics_errors(run_id: str) -> Any:
        result = _get_ready_result(run_id)
        diagnostics = _as_dict(result.diagnostics)
        errors = _as_list_of_dicts(diagnostics.get("errors"))
        if not errors and result.output.get("status") == "error":
            err = _as_dict(result.output.get("error"))
            errors.append(
                {
                    "type": err.get("type"),
                    "stage": err.get("stage"),
                    "message": err.get("message"),
                    "exit_code": err.get("exit_code"),
                    "raw_vasp_termination_msg": result.output.get("raw_vasp_termination_msg"),
                }
            )
        return {
            "run_id": run_id,
            "backend": result.run_meta.get("backend"),
            "status": result.output.get("status"),
            "errors": errors,
        }

    @app.post("/v1/runs", status_code=201, response_model=RunSummary)
    async def create_run(spec: SimulationSpec, background_tasks: BackgroundTasks) -> RunSummary:
        summary = store.create_run(spec)
        if auto_execute:
            background_tasks.add_task(executor.execute_run, summary.run_id)
        return summary

    @app.post("/v1/runs/from-manifest", status_code=201, response_model=RunSummary)
    async def create_run_from_manifest(req: ManifestRunRequest, background_tasks: BackgroundTasks) -> RunSummary:
        spec = _spec_from_manifest(req)
        summary = store.create_run(spec)
        if auto_execute:
            background_tasks.add_task(executor.execute_run, summary.run_id)
        return summary

    @app.post("/v1/runs/{run_id}/start", response_model=RunSummary)
    async def start_run(run_id: str, background_tasks: BackgroundTasks) -> RunSummary:
        try:
            summary = store.get_summary(run_id)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"run not found: {exc}") from exc

        if summary.status != RunStatus.QUEUED:
            return summary

        background_tasks.add_task(executor.execute_run, run_id)
        return summary

    @app.get("/v1/runs/{run_id}", response_model=RunSummary)
    async def get_run(run_id: str) -> RunSummary:
        try:
            return store.get_summary(run_id)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"run not found: {exc}") from exc

    @app.post("/v1/runs/{run_id}/cancel", response_model=RunSummary)
    async def cancel_run(run_id: str) -> RunSummary:
        try:
            return store.cancel_run(run_id)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"run not found: {exc}") from exc

    @app.get("/v1/runs/{run_id}/result")
    async def get_result(run_id: str) -> dict:
        result = _get_ready_result(run_id)
        return result.model_dump(mode="json")

    @app.get("/v1/runs/{run_id}/contract")
    async def get_contract(run_id: str) -> dict:
        result = _get_ready_result(run_id)
        contract = result.contract
        if not contract:
            raise HTTPException(status_code=409, detail="contract payload is empty")
        return contract

    @app.get("/v1/runs/{run_id}/artifacts")
    async def list_artifacts(run_id: str) -> dict:
        try:
            artifacts = store.list_artifacts(run_id)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"run not found: {exc}") from exc
        return {"run_id": run_id, "artifacts": artifacts}

    return app


app = create_app()
