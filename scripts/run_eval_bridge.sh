#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-$repo_root/.venv/bin/python}"

cases_root="${1:-$repo_root/../vasp_eval_phase1_train18_trainonly_bundle_20260225T092904Z/cases/v1_coverage_300}"
replica_root="${2:-$repo_root/runs/eval_bridge/replica_manifests}"
evaluate_out="${3:-$repo_root/runs/eval_bridge/evaluate_batch_summary.json}"
evaluate_batch="${EVALUATE_BATCH:-}"
schema_path="${SCHEMA_PATH:-$repo_root/schema/contract.schema.json}"
runs_dir="${RUNS_DIR:-$repo_root/runs/eval_bridge/backend_runs}"
upf_root="${UPF_ROOT:-$repo_root/data/pseudopotentials/sg15}"
potential_mode="${POTENTIAL_MODE:-${MaterialDFT_EVAL_POTENTIAL_MODE:-NC_PP}}"
potcar_root="${POTCAR_ROOT:-${MaterialDFT_POTCAR_ROOT:-}}"
potcar_set="${POTCAR_SET:-${MaterialDFT_POTCAR_SET:-}}"
paw_runtime_experimental="${PAW_RUNTIME_EXPERIMENTAL:-${MaterialDFT_PAW_RUNTIME_EXPERIMENTAL:-1}}"
clean_replica_root="${CLEAN_REPLICA_ROOT:-1}"
timeout_sec="${TIMEOUT_SEC:-${MaterialDFT_EVAL_BRIDGE_TIMEOUT_SEC:-}}"

mkdir -p "$replica_root" "$(dirname "$evaluate_out")" "$runs_dir"

cmd=(
  "$python_bin" "$repo_root/scripts/run_eval_bridge.py"
  --cases-root "$cases_root" \
  --replica-root "$replica_root" \
  --runs-dir "$runs_dir" \
  --schema "$schema_path" \
  --potential-mode "$potential_mode" \
)
if [[ "$potential_mode" == "PAW" ]]; then
  if [[ -n "$potcar_root" ]]; then
    cmd+=(--potcar-root "$potcar_root")
  fi
  if [[ -n "$potcar_set" ]]; then
    cmd+=(--potcar-set "$potcar_set")
  fi
  if [[ "$paw_runtime_experimental" == "0" ]]; then
    cmd+=(--no-paw-runtime-experimental)
  else
    cmd+=(--paw-runtime-experimental)
  fi
else
  cmd+=(--upf-root "$upf_root")
fi
if [[ -n "$evaluate_batch" ]]; then
  cmd+=(--evaluate-batch "$evaluate_batch" --evaluate-out "$evaluate_out" --python-bin "$python_bin")
fi
if [[ "$clean_replica_root" == "0" ]]; then
  cmd+=(--no-clean-replica-root)
fi
if [[ -n "$timeout_sec" ]]; then
  cmd+=(--timeout-sec "$timeout_sec")
fi

"${cmd[@]}"
