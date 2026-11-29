# explore/forward-wide-batch32

[English](README.md) | [简体中文](README.zh-CN.md)

文档日期：2026-11-29。记录的源码提交：`e856a2279849ec3499941d98b44b2deb07de0a3d`。

## 设计思路

组合宽 32 位 ID 固定列表与 32 Gaussian 分批暂存，检验扩展工作集的代价。

分支预设覆盖：`{"forward": 8912896}`. 切换后 balanced 即选择该候选；用环境变量 `GSPLAT_METAL_FORWARD=baseline` 关闭本分支前向候选；此历史 CLI 没有 `--metal-forward` 参数。光栅预设另由 `--metal-raster` 控制。

这些源码以历史快照保留。完整求和模式与主线首 256 截断有贡献成员差异，不只是浮点次序变化。单项 raster 预设是否开启 gpu_all 以 flags 的 1024 位为准；前向探索的默认 raster balanced 开启完整求和。旧报告中的 balanced 名称不等于当前主线 balanced。

## 实测结果

Apple M4，冻结权重与 baseline 交错测量；完整同步前向包含投影、分桶、光栅和 CPU 输出。速度比 >1 表示更快，GPU 批次与完整前向分开。以下是该原型 screen 数据，不是最终集成方案或 50K 全集结果。

| Case | 完整前向速度比 | GPU 速度比 | 最大像素差 | ΔPSNR dB |
| --- | --- | --- | --- | --- |
| kodak-c | 1.0488× | 1.0373× | 1.19e-07 | -2.51e-10 |
| kodak-r | 1.1718× | 0.9924× | 1.19e-07 | +4.91e-09 |
| div-c | 1.0643× | 1.1898× | 1.19e-07 | +1.6e-10 |
| div-r | 0.9662× | 1.0003× | 1.79e-07 | -1.13e-08 |
| large-c | 1.0774× | 1.0519× | 5.96e-08 | -2.01e-12 |
| large-r | 0.9580× | 0.8926× | 2.38e-07 | +4.25e-10 |
| dense-r | 1.0405× | 1.0735× | 5.36e-07 | +1.2e-10 |


结论：该具体原型未成为主线默认。宽列表的最终 8 MiB 有界版本仅曾纳入完整求和集成分支；当前主线没有移植依赖完整求和的扩展。筛选中有局部收益也有退化，不能只引用最快单例。pair/pixel 还存在 alpha 阈值计算次序引起的舍入差。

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
.venv/bin/python benchmarks/forward_search.py --modes baseline wide,batch32 --output runs/branch-recheck
```

24MP 检查使用作者自行拍摄且未公开的私人照片，仅验证大图支持；照片及重建不随仓库发布，这部分不能按公开数据集逐图复现。历史脚本包含本地 Kodak/DIV2K/私人 24MP 输入路径；前向实验还需要历史 checkpoint，详见脚本 CASES。数据集与 runs/ 未随分支提交，未准备时命令不能完整运行。复测要求匹配源码和原生库，不保证历史快照通过后来版本的测试。

## 证据与限制

数值摘录与来源路径见 [results.json](results.json)。本文仅整理既有记录，没有重新训练或宣称跨硬件等价；同步完整前向、GPU 批次和训练循环边界分别解释，RSS 与 Metal 量不可相加。
