#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${TYPEPRINT_PYTHON:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    printf '%s\n' 'Create .venv and install requirements-demo.txt, or supply TYPEPRINT_PYTHON=/path/to/python.' >&2
    exit 1
fi
exec "$python_bin" -B -m app.server "$@"
