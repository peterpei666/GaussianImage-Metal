#!/bin/sh
set -eu
project_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$project_root"
unset GI_BENCH_SOURCE_ROOT GSPLAT_METAL_PROFILE_MODE GSPLAT_METAL_RASTER GSPLAT_METAL_FORWARD
set -- "$project_root/.venv/bin/python" "$project_root/benchmarks/continuations/paper_20261129.py" "$@"
if command -v caffeinate >/dev/null 2>&1; then
    exec caffeinate -i "$@"
fi
exec "$@"
