# explore/raster-half-stage

[English](README.md) | [简体中文](README.zh-CN.md)

文档日期：2026-11-29。记录的源码提交：`09aa23ea817f577b886442281db90935607facdd`。

## 设计思路

用半精度局部暂存减少带宽和共享内存压力，主参数仍保留 FP32；不同于主线 BF16 梯度选项。

分支预设覆盖：`{"raster": 8192}`. 切换后 balanced 即选择该候选；用环境变量 `GSPLAT_METAL_RASTER=legacy` 关闭本分支光栅候选；此历史 CLI 没有 `--metal-raster` 参数。

这些源码以历史快照保留。完整求和模式与主线首 256 截断有贡献成员差异，不只是浮点次序变化。单项 raster 预设是否开启 gpu_all 以 flags 的 1024 位为准；前向探索的默认 raster balanced 开启完整求和。旧报告中的 balanced 名称不等于当前主线 balanced。

## 实测结果

Apple M4；普通图 1,000 步，密集图 200 步；每行实际步数单列。fast 数学、unordered、training fast exp，非论文精确默认。以下保留绝对值，不把不同实验批次拼接成配对因果加速。

| Case | 步数 | 训练 ms/步 | 完整前向 ms | PSNR dB | MS-SSIM |
| --- | --- | --- | --- | --- | --- |
| kodak-c | 1000 | 0.7187 | 0.4818 | 28.73703 | 0.9776905 |
| kodak-r | 1000 | 0.6899 | 0.5126 | 29.54180 | 0.9825339 |
| div-c | 1000 | 1.5967 | 0.8221 | 31.06287 | 0.9801962 |
| div-r | 1000 | 1.1718 | 0.6194 | 28.23057 | 0.9197538 |
| dense-r | 200 | 73.6434 | 7.1239 | 33.41597 | 0.9462903 |


报告内相对同批 legacy 的四个普通场景：训练速度比 0.955–1.041×; ΔPSNR -0.05046…+0.00366 dB. 历史决定：reject: no stable gain; worse quality; prototype archive only

半精度暂存没有稳定提速，普通图最差 PSNR 下降约 0.05046 dB；历史决定为拒绝。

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
.venv/bin/python benchmarks/raster_search.py --variants base half --iterations 1000 --output runs/branch-recheck
```

24MP 检查使用作者自行拍摄且未公开的私人照片，仅验证大图支持；照片及重建不随仓库发布，这部分不能按公开数据集逐图复现。历史脚本包含本地 Kodak/DIV2K/私人 24MP 输入路径；前向实验还需要历史 checkpoint，详见脚本 CASES。数据集与 runs/ 未随分支提交，未准备时命令不能完整运行。复测要求匹配源码和原生库，不保证历史快照通过后来版本的测试。

## 证据与限制

数值摘录与来源路径见 [results.json](results.json)。本文仅整理既有记录，没有重新训练或宣称跨硬件等价；同步完整前向、GPU 批次和训练循环边界分别解释，RSS 与 Metal 量不可相加。
