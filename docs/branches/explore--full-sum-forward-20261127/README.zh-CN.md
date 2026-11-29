# explore/full-sum-forward-20261127

[English](README.md) | [简体中文](README.zh-CN.md)

文档日期：2026-11-29。记录的源码提交：`754696287f29c21655889b718d90cb0a94203689`。

## 设计思路

保留主线清理前的完整求和与前向探索集成快照，包括最终有界 32 位推理列表。用于研究不同贡献规则、几何工作量与 GPU 路径，非当前主线。

这些源码以历史快照保留。完整求和模式与主线首 256 截断有贡献成员差异，不只是浮点次序变化。单项 raster 预设是否开启 gpu_all 以 flags 的 1024 位为准；前向探索的默认 raster balanced 开启完整求和。旧报告中的 balanced 名称不等于当前主线 balanced。

## 实测结果

最终冻结权重对照，仅 div-c 的 >65535 点且 ≤8192 tile 工作集适合新增有界列表；24MP 保留通用 GPU 路径。训练与反向未因最后这项前向优化改动。

| Case | baseline ms | 集成 ms | 速度比 | 最大像素差 |
| --- | --- | --- | --- | --- |
| kodak-c | 0.4651 | 0.4645 | 1.0011× | 1.19e-07 |
| kodak-r | 0.4599 | 0.4562 | 1.0081× | 1.19e-07 |
| div-c | 0.8218 | 0.7328 | 1.1215× | 1.19e-07 |
| div-r | 0.6569 | 0.6536 | 1.0051× | 1.19e-07 |
| large-c | 4.4577 | 4.6122 | 0.9665× | 5.96e-08 |
| large-r | 6.7442 | 6.6000 | 1.0218× | 2.38e-07 |
| dense-r | 6.5493 | 6.8185 | 0.9605× | 5.36e-07 |


仅推理列表阶段的比较，不是完整求和与主线 first-256 的质量/速度对照；在密集构造下两者存在实质图像差异。

## 安装与使用

在独立目录检出此分支后使用 Python 3.11、C++17 和 macOS Metal。首次调用构建本分支原生库，建议独立虚拟环境与构建缓存。以下 train 使用本分支预设；不会代表原始 screen 的全部数值选项。

```sh
xcode-select --install  # macOS: install Command Line Tools if needed
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```sh
export GSPLAT_BUILD_DIR="$PWD/.gsplat-build/branch-docs"
python -m gaussianimage train photo.png --backend metal --points 30000 \
  --iterations 1000 -o runs/branch-demo
python -m gaussianimage evaluate photo.png --backend metal \
  --checkpoint runs/branch-demo/gaussian_model.pth.tar --benchmark 100 -o runs/branch-eval
```

## 复现原实验

```sh
.venv/bin/python benchmarks/forward_search.py --modes baseline balanced --output runs/branch-recheck
```

24MP 检查使用作者自行拍摄且未公开的私人照片，仅验证大图支持；照片及重建不随仓库发布，这部分不能按公开数据集逐图复现。历史脚本包含本地 Kodak/DIV2K/私人 24MP 输入路径；前向实验还需要历史 checkpoint，详见脚本 CASES。数据集与 runs/ 未随分支提交，未准备时命令不能完整运行。复测要求匹配源码和原生库，不保证历史快照通过后来版本的测试。

## 证据与限制

数值摘录与来源路径见 [results.json](results.json)。本文仅整理既有记录，没有重新训练或宣称跨硬件等价；同步完整前向、GPU 批次和训练循环边界分别解释，RSS 与 Metal 量不可相加。
