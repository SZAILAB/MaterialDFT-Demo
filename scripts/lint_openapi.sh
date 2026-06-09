#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-$repo_root/.venv/bin/python}"
spec_path="$repo_root/openapi/replica-api-v1.yaml"

"$python_bin" - <<'PY' "$spec_path"
from pathlib import Path
import sys
import yaml
from openapi_spec_validator import validate_spec

spec_path = Path(sys.argv[1])
spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
validate_spec(spec)
print(f"OpenAPI validation OK: {spec_path}")
PY
