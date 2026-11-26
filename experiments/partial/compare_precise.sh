set -eu
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
base=runs/reproduction
step=$1
.venv/bin/python "$base/check_backend_agreement.py" dataset/kodak/kodim01.png "$base/metal-precise-kodim01/step-$step.pth.tar" --output "$base/metal-precise-kodim01/compare-$step.json"
.venv/bin/python "$base/check_backend_agreement.py" dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png "$base/metal-precise-0801x2/step-$step.pth.tar" --output "$base/metal-precise-0801x2/compare-$step.json"
