#!/usr/bin/env bash
# Revision only: bash run.sh --revision --dataset bgl
# Preview matrix: bash run.sh --revision --dry-run
# Local smoke: bash run.sh --revision --dataset bgl --smoke
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GENSIM_DATA_DIR="${GENSIM_DATA_DIR:-$PWD/data/gensim}"
runner="scripts/run_variant.py"
if [[ "${1:-}" == "--reproduce-legacy" ]]; then
    runner="scripts/reproduce_legacy.py"
    shift
elif [[ "${1:-}" == "--monitor-runs" ]]; then
    runner="scripts/monitor_runs.py"
    shift
elif [[ "${1:-}" == "--report-results" ]]; then
    runner="scripts/report_results.py"
    shift
elif [[ "${1:-}" == "--table5-60" || "${1:-}" == "--table5-40" ]]; then
    runner="scripts/run_depth4_controls.py"
    shift
    set -- --campaign table5-40 "$@"
elif [[ "${1:-}" == "--table5" ]]; then
    runner="scripts/run_depth4_controls.py"
    shift
    set -- --campaign table5 "$@"
elif [[ "${1:-}" == "--additional108" ]]; then
    runner="scripts/run_depth4_controls.py"
    shift
    set -- --campaign additional108 "$@"
elif [[ "${1:-}" == "--additional72" ]]; then
    runner="scripts/run_depth4_controls.py"
    shift
    set -- --campaign additional72 "$@"
elif [[ "${1:-}" == "--normalization-controls" ]]; then
    runner="scripts/run_depth4_controls.py"
    shift
    set -- --campaign normalization "$@"
elif [[ "${1:-}" == "--depth6-controls" ]]; then
    runner="scripts/run_depth4_controls.py"
    shift
    set -- --depth 6 "$@"
elif [[ "${1:-}" == "--depth4-controls" ]]; then
    runner="scripts/run_depth4_controls.py"
    shift
elif [[ "${1:-}" == "--spirit-hybrid-pilot" ]]; then
    runner="scripts/run_context_pilot.py"
    shift
    set -- --hybrid "$@"
elif [[ "${1:-}" == "--spirit-pruning-pilot" ]]; then
    runner="scripts/run_context_pilot.py"
    shift
fi
if command -v uv >/dev/null 2>&1; then
    exec uv run --locked python "$runner" "$@"
else
    exec python "$runner" "$@"
fi
