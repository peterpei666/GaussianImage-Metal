# GaussianImage Metal & CPU

基于 ECCV 2024 的 [GaussianImage](https://github.com/Xinjie-Q/GaussianImage/tree/main)，在 macOS 上可用 Metal GPU 或纯 CPU 训练和重建。保留 Cholesky、Scale-Rotation 和 3DGS 三种模型。两种 2D 模型支持上游的量化感知训练和重建。

## 安装

需要 Python 3.11 和 C++17 编译器。macOS 可用 `xcode-select --install` 安装 Command Line Tools。Metal 后端通过系统 Metal 框架在首次调用时编译着色器。C++ 后端只构建 CPU 动态库。首次运行会将动态库缓存到项目的 `.gsplat-build/`，可用 `GSPLAT_BUILD_DIR` 指定其他目录。

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

命令默认使用 C++ 后端。macOS 上可在任意子命令中加 `--backend metal`。

## 单图训练、量化和重建

```sh
python -m gaussianimage train photo.png -o runs/photo --points 2000 --iterations 1000

python -m gaussianimage quantize photo.png -o runs/photo-quantized \
  --checkpoint runs/photo/gaussian_model.pth.tar --iterations 1000

python -m gaussianimage render --backend metal \
  --checkpoint runs/photo-quantized/gaussian_model.best.pth.tar -o runs/photo.png

python -m gaussianimage evaluate photo.png -o runs/photo-eval \
  --checkpoint runs/photo-quantized/gaussian_model.best.pth.tar --benchmark 10
```

- `train` 默认用 Cholesky。用 `--model rs` 选择 Scale-Rotation，或用 `--model 3dgs` 运行 3DGS 对照。可用 `--checkpoint` 从已有的未量化权重开始拟合。训练保存权重、重建 PNG、逐步损失和 PSNR，以及最终指标。
- `quantize` 从已拟合的 2D 模型开始训练，保存最终权重和训练期间 PSNR 最高的权重。量化评估使用上游的无熵编码路径，bpp 由量化参数和索引估算。
- `render` 直接从 checkpoint 重建。上游的裸 `state_dict` 缺少分辨率，使用这类文件时需传入 `--size WIDTH HEIGHT`。
- `evaluate` 用原图计算 PSNR 和 MS-SSIM，并保存重建图和 `metrics.json`。短边不超过 160 像素时，MS-SSIM 在 JSON 中记为 `null`。可选的 `--benchmark` 报告重建端到端的耗时。

## 批量运行

`train`、`quantize` 和 `evaluate` 都接受图片目录。每张图单独拟合，结果位于输出目录的同名子目录下。批量加载权重时，`--checkpoint` 指向原运行目录。用 `--checkpoint-name` 选取每张图目录中的最佳权重。

```sh
python -m gaussianimage train ./photos --backend metal --model rs \
  --points 5000 --iterations 3000 -o runs/rs

python -m gaussianimage quantize ./photos --backend metal \
  --checkpoint runs/rs --iterations 3000 -o runs/rs-quantized

python -m gaussianimage evaluate ./photos --backend metal \
  --checkpoint runs/rs-quantized --checkpoint-name gaussian_model.best.pth.tar -o runs/rs-eval
```

## 移植与验证

- C++ 和 Metal 共享投影、分块、球谐、光栅化及其反向计算源码。Metal 执行原生计算内核，PyTorch 的模型参数、优化器、量化和交点排序仍在 CPU 上。当前 Metal 每次调用同步交换缓冲区。
- 保留上游公式、阈值和分支，包括 RGB 求和光栅器每个 tile 只处理首批 256 个交点，以及原有的反向传播系数。GPU 梯度并行累加、设备数学函数和同深度交点排序可能造成浮点差异。
- Python 中可通过 `with use_backend("metal"):` 选择后端，函数从 `gsplat.backend` 导入。原生算子接收 CPU 张量、使用 float32 数据，并按 16×16 分块。
- 本项目在 Apple Silicon 上验证。运行 `python -m unittest discover -s tests` 检查 C++ 路径，或运行 `GI_TEST_METAL=1 python -m unittest discover -s tests` 对照同一输入在 CPU 和 Metal 上的渲染与梯度。

上游版本为 [GaussianImage `d53393b`](https://github.com/Xinjie-Q/GaussianImage/tree/d53393bee7c9fbb24e3510614e3ff2c85b8fbbc1) 和其子模块 [gsplat `bcca3ec`](https://github.com/XingtongGe/gsplat/tree/bcca3ecae966a052e3bf8dd1ff9910cf7b8f851d)。保留 [GaussianImage 的 MIT 许可](LICENSE)、[gsplat 的 Apache-2.0 许可](gsplat/LICENSE) 和 [GLM 许可](gsplat/native/glm-LICENSE)。

引用请使用原论文 [GaussianImage: 1000 FPS Image Representation and Compression by 2D Gaussian Splatting](https://arxiv.org/abs/2403.08551)。
