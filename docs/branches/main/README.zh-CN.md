# main

[English](README.md) | [简体中文](README.zh-CN.md)

文档日期：2026-11-29。记录的源码提交：`7c7a16dff875efce2f72c12cea4e7349a11bb194`。

## 设计思路

保留 upstream-first-256 语义，组合常驻 GPU L2/Adan、最多 16 步批提交、按 Gaussian 反向归约、算子融合、激活与缓冲区复用，以及保守椭圆界/16 lane/ballot 光栅优化。数值默认 precise/stable 训练与 fast/unordered 推理，速度优先选项单独评估。

## 结果与使用

15 配置 ×172 场景 ×50K 步全部完成；current 四组训练 41.48–83.42 秒/图，同步 1118.8–2027.7 FPS；fast-combined 四组训练快 8.8%–10.8%，但最差单图 PSNR −0.44719 dB。安装、完整命令、全部表格与计时边界见主线根目录 README。

## 证据与限制

数值摘录与来源路径见 [results.json](results.json)。本文仅整理既有记录，没有重新训练或宣称跨硬件等价；同步完整前向、GPU 批次和训练循环边界分别解释，RSS 与 Metal 量不可相加。
