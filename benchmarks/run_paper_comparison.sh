#!/bin/sh
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo"
unset GI_BENCH_SOURCE_ROOT GSPLAT_METAL_PROFILE_MODE
set -- "$repo/.venv/bin/python" "$repo/benchmarks/paper_products.py" "$@"
if command -v caffeinate >/dev/null 2>&1; then
    exec caffeinate -i "$@"
fi
exec "$@"
