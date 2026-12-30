#!/usr/bin/env bash
# Run from the code checkout inside the project's GPU container.
set -euo pipefail
cd -- "$(dirname -- "$0")"
: "${DYN_ROOT:?Set DYN_ROOT to the parent of the four complete research archives}"
: "${IMAGENET1K_DIR:?Set IMAGENET1K_DIR to the original ImageNet tree}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
if [[ -n "${DYN_ENV:-}" ]]; then
    export PYTHONPATH="$DYN_ENV${PYTHONPATH:+:$PYTHONPATH}"
fi

run=fidelity_three_stage_live
if [[ $# -eq 1 && $1 == --exhaustive ]]; then
    run=fidelity_three_stage_live_exhaustive
elif [[ $# -gt 0 ]]; then
    echo "Usage: bash run_fidelity_three_stage.sh [--exhaustive]" >&2
    exit 2
fi

cmd=(python -u -m dynamics.fidelity_three_stage_live
     --out-root "$DYN_ROOT" --imagenet-dir "$IMAGENET1K_DIR" --workers 8)
"${cmd[@]}" --check "$@"
"${cmd[@]}" --smoke
"${cmd[@]}" --live "$@"
cat "$DYN_ROOT/$run/summary.md"
