#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
materialdft_root="$repo_root/MaterialDFT-demo"

python_bin="${PYTHON_BIN:-$repo_root/.venv/bin/python}"
if [[ ! -x "$python_bin" && -x "$repo_root/../.venv/bin/python" ]]; then
  python_bin="$repo_root/../.venv/bin/python"
fi
if [[ -n "${CASES_ROOT:-}" ]]; then
  cases_root="$CASES_ROOT"
elif [[ -d "$repo_root/vasp-eval/cases/static_nonspin_edge_30" ]]; then
  cases_root="$repo_root/vasp-eval/cases/static_nonspin_edge_30"
else
  cases_root="$repo_root/../vasp-eval/cases/static_nonspin_edge_30"
fi
runs_dir="${RUNS_DIR:-$materialdft_root/runs/static_nonspin_edge_30_cpp_core}"
potcar_root="${POTCAR_ROOT:-$repo_root/../potpaw_PBE.64}"
if [[ ! -d "$potcar_root" && -d "$repo_root/potpaw_PBE.64" ]]; then
  potcar_root="$repo_root/potpaw_PBE.64"
fi
potcar_set="${POTCAR_SET:-}"
timeout_sec="${TIMEOUT_SEC:-7200}"
ompi="${OMPI:-1}"
omp_threads="${OMP_THREADS:-1}"
show_log_tail="${SHOW_LOG_TAIL:-1}"

if [[ ! -x "$python_bin" ]]; then
  echo "python not found: $python_bin" >&2
  exit 1
fi
if [[ ! -d "$materialdft_root" ]]; then
  echo "MaterialDFT-demo root not found: $materialdft_root" >&2
  exit 1
fi
if [[ ! -d "$cases_root" ]]; then
  echo "cases root not found: $cases_root" >&2
  exit 1
fi
if [[ ! -d "$potcar_root" ]]; then
  echo "potcar root not found: $potcar_root" >&2
  exit 1
fi
if ! [[ "$ompi" =~ ^[0-9]+$ ]] || [[ "$ompi" -ne 1 ]]; then
  echo "OMPI must be 1 for the current cpp_core single-rank runner" >&2
  exit 1
fi
if ! [[ "$omp_threads" =~ ^[0-9]+$ ]] || [[ "$omp_threads" -lt 1 ]]; then
  echo "OMP_THREADS must be a positive integer" >&2
  exit 1
fi
cases=(
  E01_static_al_fcc_primitive_shifted_001
  E02_static_c_diamond_primitive_shifted_001
  E03_static_bn_zincblende_primitive_shifted_003
  E01_static_ag_fcc_primitive_shifted_003
  E03_static_gaas_zincblende_primitive_shifted_001
  E01_static_cu_fcc_primitive_shifted_002
  E09_static_natao3_heavy_paw_shifted_001
  E03_static_sic_zincblende_primitive_shifted_002
  E04_static_hbn_hex_nonorthogonal_001
  E02_static_ge_diamond_primitive_shifted_003
  E02_static_si_diamond_primitive_shifted_002
  E04_static_graphite_hex_nonorthogonal_002
  E07_static_laalo3_perovskite_shifted_001
  E07_static_natao3_perovskite_shifted_002
  E04_static_mg_hcp_nonorthogonal_003
  E07_static_pbtio3_perovskite_shifted_003
  E08_static_pbtio3_tetragonal_multielement_001
  E08_static_laalo3_tetragonal_multielement_003
  E10_static_namno2_orthorhombic_multielement_003
  E08_static_bifeo3_polar_multielement_002
  E05_static_alpha_quartz_sio2_low_sym_001
  E09_static_hfo2_heavy_oxide_002
  E06_static_monoclinic_moo2_low_sym_002
  E06_static_monoclinic_hfo2_low_sym_001
  E05_static_mgsio3_low_sym_003
)
mkdir -p "$runs_dir"
progress_dir="$runs_dir/progress"
mkdir -p "$progress_dir"
summary_json="$runs_dir/progress.json"
progress_tsv="$runs_dir/progress.tsv"
progress_lock="$runs_dir/.progress.lock"
total_cases="${#cases[@]}"

write_case_progress() {
  local index="$1"
  local total="$2"
  local case_id="$3"
  local status="$4"
  local start_utc="$5"
  local end_utc="${6:-}"
  local exit_code="${7:-}"

  cat > "$progress_dir/$case_id.json" <<EOF
{
  "current_index": $index,
  "total": $total,
  "case_id": "$case_id",
  "status": "$status",
  "start_utc": "$start_utc",
  "end_utc": "$end_utc",
  "exit_code": "$exit_code",
  "runs_dir": "$runs_dir"
}
EOF

  {
    flock 9
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      "$index" \
      "$total" \
      "$case_id" \
      "$status" \
      "$start_utc" \
      "$exit_code" >> "$progress_tsv"
  } 9>> "$progress_lock"
}

{
  printf 'event_utc\tindex\ttotal\tcase_id\tstatus\tstart_utc\texit_code\n'
} > "$progress_tsv"

echo "[start] materialdft baseline_40_static_nonspin_selected_cpp_core"
echo "[start] cases_root=$cases_root"
echo "[start] runs_dir=$runs_dir"
echo "[start] python_bin=$python_bin"
echo "[start] potcar_root=$potcar_root"
echo "[start] OMPI=$ompi OMP_THREADS=$omp_threads"
echo "[start] execution=sequential"

for case_id in "${cases[@]}"; do
  manifest="$cases_root/$case_id/manifest.json"
  if [[ ! -f "$manifest" ]]; then
    echo "manifest not found: $manifest" >&2
    exit 1
  fi
done

run_case() {
  local case_index="$1"
  local case_id="$2"
  local case_dir="$cases_root/$case_id"
  local case_out_dir="$runs_dir/$case_id"
  local case_log="$case_out_dir/batch.log"
  local case_start_utc
  local case_end_utc
  local status=0

  echo "[run] $case_id"
  case_start_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  write_case_progress "$case_index" "$total_cases" "$case_id" "running" "$case_start_utc"

  if [[ -e "$case_out_dir" ]]; then
    case_end_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    write_case_progress "$case_index" "$total_cases" "$case_id" "failed" "$case_start_utc" "$case_end_utc" "output_exists"
    echo "[fail] $case_id output already exists: $case_out_dir"
    printf 'output already exists: %s\n' "$case_out_dir" > "$case_log"
    printf '%s\n' "output_exists" > "$progress_dir/$case_id.exit"
    return 1
  fi

  mkdir -p "$case_out_dir"
  set +e
  PYTHON_BIN="$python_bin" \
  CASE_DIR="$case_dir" \
  RUNS_DIR="$case_out_dir" \
  POTCAR_ROOT="$potcar_root" \
  POTCAR_SET="$potcar_set" \
  TIMEOUT_SEC="$timeout_sec" \
  OMPI="$ompi" \
  OMP_THREADS="$omp_threads" \
  OMP_NUM_THREADS="$omp_threads" \
  SHOW_LOG_TAIL="$show_log_tail" \
  bash "$script_dir/run_cpp_core.sh" > "$case_log" 2>&1
  status=$?
  set -e

  case_end_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if [[ "$status" -ne 0 ]]; then
    write_case_progress "$case_index" "$total_cases" "$case_id" "failed" "$case_start_utc" "$case_end_utc" "$status"
    echo "[fail] $case_id exit_code=$status log=$case_log"
    printf '%s\n' "$status" > "$progress_dir/$case_id.exit"
    return "$status"
  fi

  write_case_progress "$case_index" "$total_cases" "$case_id" "ok" "$case_start_utc" "$case_end_utc" "$status"
  echo "[ok] $case_id log=$case_log"
  printf '%s\n' "$status" > "$progress_dir/$case_id.exit"
}

trap 'echo "[stop] terminating current case"; exit 130' INT TERM

case_index=0
for case_id in "${cases[@]}"; do
  case_index=$((case_index + 1))
  if ! run_case "$case_index" "$case_id"; then
    :
  fi
done

failed_cases=()
for case_id in "${cases[@]}"; do
  exit_file="$progress_dir/$case_id.exit"
  if [[ ! -f "$exit_file" ]]; then
    failed_cases+=("$case_id:missing_exit")
    continue
  fi
  exit_code="$(< "$exit_file")"
  if [[ "$exit_code" != "0" ]]; then
    failed_cases+=("$case_id:$exit_code")
  fi
done

cat > "$summary_json" <<EOF
{
  "total": $total_cases,
  "failed": ${#failed_cases[@]},
  "runs_dir": "$runs_dir",
  "execution": "sequential"
}
EOF

if [[ "${#failed_cases[@]}" -ne 0 ]]; then
  echo "[done] materialdft baseline_40_static_nonspin_selected_cpp_core runs_dir=$runs_dir failed=${#failed_cases[@]}"
  printf '[failed] %s\n' "${failed_cases[@]}"
  exit 1
fi

echo "[done] materialdft baseline_40_static_nonspin_selected_cpp_core runs_dir=$runs_dir"
