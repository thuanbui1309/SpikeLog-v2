#!/usr/bin/env bash
# Revision only: bash run.sh --revision --dataset bgl
# Preview matrix: bash run.sh --revision --dry-run
# Local smoke: bash run.sh --revision --dataset bgl --smoke
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GENSIM_DATA_DIR="${GENSIM_DATA_DIR:-$PWD/data/gensim}"
if command -v uv >/dev/null 2>&1; then
    exec uv run --locked python scripts/run_variant.py "$@"
else
    exec python scripts/run_variant.py "$@"
fi
