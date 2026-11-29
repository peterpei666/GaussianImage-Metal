# explore/raster-cutoff

[English](README.md) | [简体中文](README.zh-CN.md)

文档日期：2026-11-29。记录的源码提交：`58e48a03337a884585fa6ccf77ab78fc78a0e03e`。

## 设计思路

提高剔除强度以跳过较弱贡献，评估速度与画质的取舍。

分支预设覆盖：`{"raster": 16384}`. 切换后 balanced 即选择该候选；用环境变量 `GSPLAT_METAL_RASTER=legacy` 关闭本分支光栅候选；此历史 CLI 没有 `--metal-raster` 参数。

这些源码以历史快照保留。完整求和模式与主线首 256 截断有贡献成员差异，不只是浮点次序变化。单项 raster 预设是否开启 gpu_all 以 flags 的 1024 位为准；前向探索的默认 raster balanced 开启完整求和。旧报告中的 balanced 名称不等于当前主线 balanced。

## 实测结果

Apple M4；普通图 1,000 步，密集图 200 步；每行实际步数单列。fast 数学、unordered、training fast exp，非论文精确默认。以下保留绝对值，不把不同实验批次拼接成配对因果加速。

| Case | 步数 | 训练 ms/步 | 完整前向 ms | PSNR dB | MS-SSIM |
| --- | --- | --- | --- | --- | --- |
| kodak-c | 1000 | 0.6687 | 0.4389 | 28.71657 | 0.9776494 |
| kodak-r | 1000 | 0.6117 | 0.4502 | 29.51148 | 0.9822638 |
| div-c | 1000 | 1.5190 | 0.7993 | 31.01130 | 0.9800937 |
| div-r | 1000 | 1.1448 | 0.6026 | 28.26796 | 0.9203294 |
| dense-r | 200 | 70.6806 | 5.7189 | 33.31085 | 0.9405310 |


报告内相对同批 legacy 的四个普通场景：训练速度比 0.978–1.118×; ΔPSNR -0.10202…+0.04105 dB. 历史决定：reject: modest gain does not justify dense MS-SSIM loss; prototype archive only

密集图的独立 cutoff 对照 MS-SSIM 下降约 0.00579，因此拒绝默认采用。

历史 adopt/reject 只描述该批探索。主线后来重新约束为 first-256 并完成 50K 对照，不能把历史采用结论直接套用于当前分支版本。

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
.venv/bin/python benchmarks/raster_search.py --variants base cutoff --iterations 1000 --output runs/branch-recheck
```

24MP 检查使用作者自行拍摄且未公开的私人照片，仅验证大图支持；照片及重建不随仓库发布，这部分不能按公开数据集逐图复现。历史脚本包含本地 Kodak/DIV2K/私人 24MP 输入路径；前向实验还需要历史 checkpoint，详见脚本 CASES。数据集与 runs/ 未随分支提交，未准备时命令不能完整运行。复测要求匹配源码和原生库，不保证历史快照通过后来版本的测试。

## 证据与限制

数值摘录与来源路径见 [results.json](results.json)。本文仅整理既有记录，没有重新训练或宣称跨硬件等价；同步完整前向、GPU 批次和训练循环边界分别解释，RSS 与 Metal 量不可相加。
