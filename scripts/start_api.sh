#!/usr/bin/env bash
set -euo pipefail

HOST="${MaterialDFT_HOST:-127.0.0.1}"
PORT="${MaterialDFT_PORT:-8000}"

exec uvicorn materialdft.api.app:app --host "$HOST" --port "$PORT"
