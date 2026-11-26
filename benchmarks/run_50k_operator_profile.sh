#!/bin/sh
set -eu

repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec "$repo/.venv/bin/python" "$repo/benchmarks/paper_full_suite.py" \
    --output "$repo/runs/paper50k-kodak-div30-operators" \
    --limit 30 --iterations 50000 --train-batch 8 --wait-mode blocking --roofline "$@"
