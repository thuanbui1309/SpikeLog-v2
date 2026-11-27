#!/usr/bin/env bash
# Usage: bash setup.sh bgl [--smoke]; omit datasets to prepare all four.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GENSIM_DATA_DIR="${GENSIM_DATA_DIR:-$PWD/data/gensim}"
if command -v uv >/dev/null 2>&1; then
    uv sync --locked --no-cache
    exec uv run --no-sync python scripts/prepare_data.py "$@"
else
    python -m pip install --no-cache-dir -e .
    exec python scripts/prepare_data.py "$@"
fi
