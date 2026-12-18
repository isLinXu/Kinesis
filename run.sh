#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ -n "${KINESIS_PYTHON:-}" ] && [ -x "${KINESIS_PYTHON}" ]; then
  PY="${KINESIS_PYTHON}"
elif [ -x ".venv/bin/python3" ]; then
  PY=".venv/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "Error: python3 not found. Please install Python 3.10+ or set KINESIS_PYTHON." >&2
  exit 1
fi

exec "$PY" server.py --open "$@"
