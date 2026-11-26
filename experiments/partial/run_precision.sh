set -eu
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
base=runs/reproduction
.venv/bin/python "$base/fit_with_snapshots.py" "$1" "$base/$2" --backend metal \
  --milestones 200 1000 3000 5000 10000 20000 35000 50000 > "$base/$2.log" 2>&1
