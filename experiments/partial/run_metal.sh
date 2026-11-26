set -eu
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
run() {
  .venv/bin/python runs/reproduction/fit_with_snapshots.py "$@"
}
base=runs/reproduction
run dataset/kodak/kodim01.png "$base/metal-kodim01" --backend metal --milestones 200 1000 3000 5000 10000 20000 35000 50000 > "$base/metal-kodim01.log" 2>&1
