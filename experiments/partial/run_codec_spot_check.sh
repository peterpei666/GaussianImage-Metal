set -eu
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
base=runs/reproduction
img=dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png
fit="$base/codec-fit-0801x2"
quant="$base/codec-quant-0801x2"
.venv/bin/python -m gaussianimage train "$img" --backend metal --points 4000 --iterations 5000 -o "$fit"
.venv/bin/python -m gaussianimage quantize "$img" --backend metal --checkpoint "$fit/gaussian_model.pth.tar" --iterations 3000 -o "$quant"
.venv/bin/python "$base/check_backend_agreement.py" "$img" "$quant/gaussian_model.best.pth.tar" --output "$quant/backend-comparison.json"
