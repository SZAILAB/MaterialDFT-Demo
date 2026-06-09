#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
materialdft_root="$repo_root/MaterialDFT-demo"

python_bin="${PYTHON_BIN:-$repo_root/.venv/bin/python}"
case_dir="${CASE_DIR:-}"
runs_dir="${RUNS_DIR:-$materialdft_root/runs}"
potcar_root="${POTCAR_ROOT:-$repo_root/potpaw_PBE.64}"
potcar_set="${POTCAR_SET:-}"
timeout_sec="${TIMEOUT_SEC:-1800}"
omp_threads="${OMP_THREADS:-1}"
paw_runtime_experimental="${PAW_RUNTIME_EXPERIMENTAL:-1}"
paw_radial_onsite_average_m_degeneracy="${PAW_RADIAL_ONSITE_AVERAGE_M_DEGENERACY:-1}"
paw_radial_onsite_core_density_mode="${PAW_RADIAL_ONSITE_CORE_DENSITY_MODE:-rho}"
return_first_step_spectrum_on_nonconvergence="${RETURN_FIRST_STEP_SPECTRUM_ON_NONCONVERGENCE:-False}"
show_log_tail="${SHOW_LOG_TAIL:-1}"
cpp_core_build_dir="${CPP_CORE_BUILD_DIR:-}"

if [[ ! -x "$python_bin" ]]; then
  echo "python not found: $python_bin" >&2
  exit 1
fi
if [[ ! -d "$potcar_root" ]]; then
  echo "potcar root not found: $potcar_root" >&2
  exit 1
fi
if ! [[ "$timeout_sec" =~ ^[0-9]+$ ]] || [[ "$timeout_sec" -lt 1 ]]; then
  echo "TIMEOUT_SEC must be a positive integer" >&2
  exit 1
fi
if ! [[ "$omp_threads" =~ ^[0-9]+$ ]] || [[ "$omp_threads" -lt 1 ]]; then
  echo "OMP_THREADS must be a positive integer" >&2
  exit 1
fi

mkdir -p "$runs_dir"

pythonpath_entries=()
if [[ -n "$cpp_core_build_dir" ]]; then
  if [[ ! -d "$cpp_core_build_dir" ]]; then
    echo "CPP_CORE_BUILD_DIR does not exist: $cpp_core_build_dir" >&2
    exit 1
  fi
else
  for candidate_dir in \
    "$materialdft_root/build-debug-libxc" \
    "$materialdft_root/build-debug" \
    "$materialdft_root/build"
  do
    if compgen -G "$candidate_dir/_materialdft_cpp_core*.so" >/dev/null; then
      cpp_core_build_dir="$candidate_dir"
      break
    fi
  done
fi
if [[ -n "$cpp_core_build_dir" ]]; then
  pythonpath_entries+=("$cpp_core_build_dir")
fi
pythonpath_entries+=("$materialdft_root/src")
if [[ -n "${PYTHONPATH:-}" ]]; then
  pythonpath_entries+=("$PYTHONPATH")
fi
export PYTHONPATH
PYTHONPATH="$(IFS=:; echo "${pythonpath_entries[*]}")"

if [[ -n "$case_dir" ]]; then
  if [[ -n "${CASE_MANIFEST:-}" ]]; then
    echo "CASE_DIR and CASE_MANIFEST are mutually exclusive" >&2
    exit 1
  fi
  if [[ ! -d "$case_dir" ]]; then
    echo "case dir not found: $case_dir" >&2
    exit 1
  fi
  case_manifest="$case_dir/manifest.json"
  if [[ ! -f "$case_manifest" ]]; then
    for required_input in INCAR KPOINTS POSCAR; do
      if [[ ! -f "$case_dir/$required_input" ]]; then
        echo "case dir missing required input: $case_dir/$required_input" >&2
        exit 1
      fi
    done
    echo "[info] manifest not found; generating from VASP inputs in $case_dir"
    CASE_DIR="$case_dir" POTCAR_ROOT="$potcar_root" POTCAR_SET="$potcar_set" "$python_bin" - <<'PY'
import os
from pathlib import Path

from materialdft.contracts.vasp_input_manifest import build_manifest_from_vasp_inputs

manifest = build_manifest_from_vasp_inputs(
    Path(os.environ["CASE_DIR"]),
    Path(os.environ["POTCAR_ROOT"]),
    potcar_set=(os.environ.get("POTCAR_SET") or None),
)
print(f"[info] generated_manifest={manifest}")
PY
  fi
fi

if [[ ! -f "$case_manifest" ]]; then
  echo "manifest not found: $case_manifest" >&2
  exit 1
fi

if ! "$python_bin" - <<'PY' >/dev/null 2>&1
import materialdft  # noqa: F401
import materialdft_cpp_core
raise SystemExit(0 if materialdft_cpp_core.is_available() else 1)
PY
then
  echo "materialdft/materialdft_cpp_core unavailable in $python_bin" >&2
  echo "Try:" >&2
  echo "  $python_bin -m pip install -e \"$materialdft_root[dev]\"" >&2
  if [[ -n "$cpp_core_build_dir" ]]; then
    echo "  or verify local build artifact under: $cpp_core_build_dir" >&2
  fi
  exit 1
fi

echo "[info] backend=cpp_core"
echo "[info] pythonpath=$PYTHONPATH"
echo "[info] manifest=$case_manifest"
echo "[info] runs_dir=$runs_dir"
echo "[info] potcar_root=$potcar_root"
if [[ -n "$potcar_set" ]]; then
  echo "[info] potcar_set=$potcar_set"
fi
if [[ -n "$cpp_core_build_dir" ]]; then
  echo "[info] cpp_core_build_dir=$cpp_core_build_dir"
fi
echo "[info] paw_radial_onsite_average_m_degeneracy=$paw_radial_onsite_average_m_degeneracy"
echo "[info] paw_radial_onsite_core_density_mode=$paw_radial_onsite_core_density_mode"

CASE_MANIFEST="$case_manifest" \
RUNS_DIR="$runs_dir" \
POTCAR_ROOT="$potcar_root" \
POTCAR_SET="$potcar_set" \
TIMEOUT_SEC="$timeout_sec" \
OMP_THREADS="$omp_threads" \
PAW_RUNTIME_EXPERIMENTAL="$paw_runtime_experimental" \
PAW_RADIAL_ONSITE_AVERAGE_M_DEGENERACY="$paw_radial_onsite_average_m_degeneracy" \
PAW_RADIAL_ONSITE_CORE_DENSITY_MODE="$paw_radial_onsite_core_density_mode" \
RETURN_FIRST_STEP_SPECTRUM_ON_NONCONVERGENCE="$return_first_step_spectrum_on_nonconvergence" \
SHOW_LOG_TAIL="$show_log_tail" \
"$python_bin" -u - <<'PY'
import json
import os
from pathlib import Path
import sys

from materialdft.config import API_VERSION, BEHAVIOR_TARGET, CONTRACT_VERSION
from materialdft.core.store import RunStore
from materialdft.execution.service import RunExecutionService
from materialdft.models import SimulationSpec


def as_bool(raw: str, default: bool) -> bool:
    low = raw.strip().lower()
    if low in {"1", "true", "yes", "on"}:
        return True
    if low in {"0", "false", "no", "off"}:
        return False
    return default


manifest_path = Path(os.environ["CASE_MANIFEST"]).expanduser().resolve()
runs_dir = Path(os.environ["RUNS_DIR"]).expanduser().resolve()
potcar_root = Path(os.environ["POTCAR_ROOT"]).expanduser().resolve()
potcar_set = os.environ.get("POTCAR_SET", "").strip() or None
timeout_sec = int(os.environ["TIMEOUT_SEC"])
omp_threads = int(os.environ["OMP_THREADS"])
paw_runtime_experimental = as_bool(os.environ.get("PAW_RUNTIME_EXPERIMENTAL", "1"), True)
paw_radial_onsite_average_m_degeneracy = as_bool(
    os.environ.get("PAW_RADIAL_ONSITE_AVERAGE_M_DEGENERACY", "0"),
    False,
)
paw_radial_onsite_core_density_mode = os.environ.get(
    "PAW_RADIAL_ONSITE_CORE_DENSITY_MODE", "rho"
).strip()
if paw_radial_onsite_core_density_mode not in {
    "rho",
    "fourpi_r2_rho",
    "y00_r2_rho",
    "y00_r2_rho_ang",
}:
    raise SystemExit(
        "PAW_RADIAL_ONSITE_CORE_DENSITY_MODE must be one of "
        "rho|fourpi_r2_rho|y00_r2_rho|y00_r2_rho_ang"
    )
show_log_tail = as_bool(os.environ.get("SHOW_LOG_TAIL", "1"), True)
return_first_step_spectrum_on_nonconvergence = as_bool(
    os.environ.get("RETURN_FIRST_STEP_SPECTRUM_ON_NONCONVERGENCE", "False"),
    False,
)

raw = json.loads(manifest_path.read_text(encoding="utf-8"))
mode = raw.get("mode")
if mode not in {"static", "relax"}:
    raise SystemExit(f"unsupported mode in manifest: {mode!r}")

input_obj = raw.get("input")
if not isinstance(input_obj, dict):
    input_obj = {}

manifest_runtime_policy = raw.get("runtime_policy")
if not isinstance(manifest_runtime_policy, dict):
    manifest_runtime_policy = {}

runtime_policy = dict(manifest_runtime_policy)
runtime_policy.update({
    "source_case_dir": str(manifest_path.parent),
    "description": raw.get("description"),
    "tags": raw.get("tags", []),
    "timeout_sec": timeout_sec,
    "omp_num_threads": omp_threads,
    "mpi_num_ranks": 1,
    "potcar_root": str(potcar_root),
    "paw_runtime_experimental": paw_runtime_experimental,
    "paw_radial_onsite_average_m_degeneracy": paw_radial_onsite_average_m_degeneracy,
    "paw_radial_onsite_core_density_mode": paw_radial_onsite_core_density_mode,
    "return_first_step_spectrum_on_nonconvergence": return_first_step_spectrum_on_nonconvergence,
})
if potcar_set:
    runtime_policy["potcar_set"] = potcar_set

spec = SimulationSpec(
    api_version=API_VERSION,
    behavior_target=BEHAVIOR_TARGET,
    contract_version=CONTRACT_VERSION,
    case_id=raw.get("case_id", manifest_path.parent.name),
    mode=mode,
    input=input_obj,
    resources={"omp_num_threads": omp_threads},
    runtime_policy=runtime_policy,
)

store = RunStore(runs_dir)
service = RunExecutionService(
    store=store,
    vasp_bin=Path("vasp_std"),
    default_potcar_root=potcar_root,
    default_potcar_set=potcar_set,
    backend_name="cpp_core",
)

summary = store.create_run(spec)
run_id = summary.run_id
paths = store.get_paths(run_id)
stdout_path = paths.artifacts_dir / "vasp.stdout"
stderr_path = paths.artifacts_dir / "vasp.stderr"

print(f"[info] run_id={run_id}")
print(f"[info] run_dir={paths.run_dir}")
sys.stdout.flush()

old_stdout_fd = os.dup(1)
old_stderr_fd = os.dup(2)
with stdout_path.open("w", encoding="utf-8", buffering=1) as out, stderr_path.open(
    "w", encoding="utf-8", buffering=1
) as err:
    os.dup2(out.fileno(), 1)
    os.dup2(err.fileno(), 2)
    try:
        service.execute_run(run_id)
    finally:
        os.dup2(old_stdout_fd, 1)
        os.dup2(old_stderr_fd, 2)
        os.close(old_stdout_fd)
        os.close(old_stderr_fd)

result = store.get_result(run_id)
status = result.status.value
result_file = paths.result_file
result_alias = runs_dir / f"{run_id}_result.json"
result_alias.write_text(json.dumps(result.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")

print(f"[info] status={status}")
print(f"[info] result={result_file}")
print(f"[info] result_alias={result_alias}")
print(f"[info] stdout={stdout_path}")
print(f"[info] stderr={stderr_path}")

if show_log_tail:
    for label, log_path in (("stdout", stdout_path), ("stderr", stderr_path)):
        if not log_path.exists():
            continue
        print(f"[info] tail {label}:")
        lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in lines[-30:]:
            print(line)

if status != "succeeded":
    raise SystemExit(f"[error] run finished with status={status}")
print("[ok] cpp_core run succeeded")
PY
