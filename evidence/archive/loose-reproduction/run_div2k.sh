set -eu
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
run() {
  .venv/bin/python runs/reproduction/fit_with_snapshots.py "$@"
}
base=runs/reproduction
run dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png "$base/metal-0801x2" --backend metal --milestones 200 1000 3000 5000 10000 20000 35000 50000 > "$base/metal-0801x2.log" 2>&1
