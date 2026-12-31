#!/usr/bin/env bash
# Inside the GPU container, from the code checkout.
set -euo pipefail
cd -- "$(dirname -- "$0")"
: "${DYN_ROOT:?Set DYN_ROOT to the parent of the four original archives}"
: "${IMAGENET1K_DIR:?Set IMAGENET1K_DIR to the parent of the original val/ tree}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
if [[ -n "${DYN_ENV:-}" ]]; then
    export PYTHONPATH="$DYN_ENV${PYTHONPATH:+:$PYTHONPATH}"
fi
cmd=(python -u -m dynamics.fidelity_spatial --out-root "$DYN_ROOT"
     --imagenet-dir "$IMAGENET1K_DIR" --workers "${DYN_WORKERS:-8}")
"${cmd[@]}" --check
"${cmd[@]}" --smoke
"${cmd[@]}" --run
cat "$DYN_ROOT/fidelity_spatial_dev/summary.md"
