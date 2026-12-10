#!/usr/bin/env bash
# Compatibility wrapper. The cross-platform entry point is main.py.
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: $0 /path/to/export_or.zip [additional main.py all options]" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_INPUT="$1"
shift
PYTHON="${PYTHON:-python}"
exec "$PYTHON" "$REPO_ROOT/main.py" all --run-dir "$RUN_INPUT" --paper-mlp-labels "$@"
