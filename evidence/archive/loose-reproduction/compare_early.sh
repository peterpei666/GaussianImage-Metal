set -eu
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
base=runs/reproduction
.venv/bin/python "$base/check_backend_agreement.py" dataset/kodak/kodim01.png "$base/metal-kodim01/step-1000.pth.tar" --output "$base/metal-kodim01/compare-1000.json"
.venv/bin/python "$base/check_backend_agreement.py" dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png "$base/metal-0801x2/step-1000.pth.tar" --output "$base/metal-0801x2/compare-1000.json"
