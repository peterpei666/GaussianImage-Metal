#!/bin/sh
set -eu

repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo"
unset GI_BENCH_SOURCE_ROOT GSPLAT_METAL_PROFILE_MODE

# The fixed directory allows a repeated invocation to resume completed scenes.
# Additional arguments can select another output directory or a smoke subset.
set -- "$repo/.venv/bin/python" "$repo/benchmarks/paper_full_suite.py" \
    --output "$repo/runs/full50k-kodak-div2k-20261126" \
    --limit 0 --iterations 50000 --threads 1 --train-batch 8 \
    --wait-mode blocking --roofline --full-gpu-batch \
    --rounds 5 --warmup 100 --batch 100 --batches 10 "$@"

if command -v caffeinate >/dev/null 2>&1; then
    exec caffeinate -i "$@"
fi
exec "$@"
