# explore/raster-gpu-all

[English](README.md) | [简体中文](README.zh-CN.md)

文档日期：2026-11-29。记录的源码提交：`d9165025b3526570675839f942d63ba276c87f8e`。

## 设计思路

取消 RGB sum 首 256 截断并在 GPU 累加所有交点，消除密集场景 CPU 兼容排序。

分支预设覆盖：`{"raster": 1024}`. 切换后 balanced 即选择该候选；用环境变量 `GSPLAT_METAL_RASTER=legacy` 关闭本分支光栅候选；此历史 CLI 没有 `--metal-raster` 参数。

这些源码以历史快照保留。完整求和模式与主线首 256 截断有贡献成员差异，不只是浮点次序变化。单项 raster 预设是否开启 gpu_all 以 flags 的 1024 位为准；前向探索的默认 raster balanced 开启完整求和。旧报告中的 balanced 名称不等于当前主线 balanced。

## 实测结果

Apple M4；普通图 1,000 步，密集图 200 步；每行实际步数单列。fast 数学、unordered、training fast exp，非论文精确默认。以下保留绝对值，不把不同实验批次拼接成配对因果加速。

| Case | 步数 | 训练 ms/步 | 完整前向 ms | PSNR dB | MS-SSIM |
| --- | --- | --- | --- | --- | --- |
| kodak-c | 1000 | 0.6751 | 0.4394 | 28.75032 | 0.9778010 |
| kodak-r | 1000 | 0.6209 | 0.4456 | 29.54847 | 0.9826172 |
| div-c | 1000 | 1.5506 | 0.8635 | 31.10505 | 0.9805200 |
| div-r | 1000 | 1.1676 | 0.5665 | 28.23294 | 0.9198163 |
| dense-r | 200 | 20.1211 | 6.8043 | 33.41810 | 0.9463468 |


报告内相对同批 legacy 的四个普通场景：训练速度比 0.959–1.108×; ΔPSNR -0.00827…+0.00603 dB. 历史决定：adopt: full GPU accumulation; explicit first-256 semantic change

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
.venv/bin/python benchmarks/raster_search.py --variants base gpu --iterations 1000 --output runs/branch-recheck
```

24MP 检查使用作者自行拍摄且未公开的私人照片，仅验证大图支持；照片及重建不随仓库发布，这部分不能按公开数据集逐图复现。历史脚本包含本地 Kodak/DIV2K/私人 24MP 输入路径；前向实验还需要历史 checkpoint，详见脚本 CASES。数据集与 runs/ 未随分支提交，未准备时命令不能完整运行。复测要求匹配源码和原生库，不保证历史快照通过后来版本的测试。

## 证据与限制

数值摘录与来源路径见 [results.json](results.json)。本文仅整理既有记录，没有重新训练或宣称跨硬件等价；同步完整前向、GPU 批次和训练循环边界分别解释，RSS 与 Metal 量不可相加。
