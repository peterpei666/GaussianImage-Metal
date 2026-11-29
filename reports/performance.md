# CPU / Metal 移植基线（历史版本）

这是后续常驻训练、融合内核等优化之前的历史测量，不代表当前主线速度。完整旧分析与复跑脚本保存在 Git 提交 `0d7db5b`；主线最终测速入口为 [benchmarks/run.py](../benchmarks/run.py)。

Apple M4，10 核 GPU，16 GiB；环境记录见 [performance-environment.json](performance-environment.json)。Kodak kodim01 为 768×512，DIV2K X2 0801x2 为 1020×678，均为 30,000 Gaussian。CPU 与 Metal 配对使用相同初始权重 SHA-256，intra-op=2、interop=1。每场景独立进程，预热 5 次后普通计时 20 次；首次调用与分段 profiler 不进入下表中位数。CPU 自定义内核为当时的串行实现。

2D 使用 L2，3DGS 使用上游 L1+SSIM 和三阶球谐；不能把不同模型的时间差全归因于后端。训练为 ms/步、渲染为 ms/帧。完整记录见 [performance-summary.json](performance-summary.json)。不将本表与最终 50K 训练总时间直接相除。

| 场景 | median ms | p95 ms | 步/秒或 FPS | 采样峰值 RSS MiB |
|---|---|---|---|---|
| kodak-cholesky-initial-train-cpu | 227.042 | 232.566 | 4.40 | 339.1 |
| kodak-cholesky-initial-train-metal | 16.653 | 17.838 | 60.05 | 368.6 |
| kodak-cholesky-initial-render-cpu | 125.220 | 126.238 | 7.99 | 310.4 |
| kodak-cholesky-initial-render-metal | 5.883 | 6.458 | 169.98 | 332.1 |
| kodak-cholesky-trained1000-train-cpu | 259.048 | 264.423 | 3.86 | 341.9 |
| kodak-cholesky-trained1000-train-metal | 23.523 | 25.481 | 42.51 | 390.2 |
| kodak-cholesky-trained1000-render-cpu | 131.751 | 132.854 | 7.59 | 312.0 |
| kodak-cholesky-trained1000-render-metal | 7.936 | 8.540 | 126.01 | 334.9 |
| kodak-rs-initial-train-cpu | 203.470 | 205.063 | 4.91 | 339.4 |
| kodak-rs-initial-train-metal | 16.891 | 17.834 | 59.20 | 369.0 |
| kodak-rs-initial-render-cpu | 111.145 | 112.359 | 9.00 | 308.7 |
| kodak-rs-initial-render-metal | 5.977 | 6.559 | 167.31 | 331.5 |
| kodak-3dgs-initial-train-cpu | 430.834 | 440.531 | 2.32 | 608.2 |
| kodak-3dgs-initial-train-metal | 117.862 | 131.238 | 8.48 | 639.1 |
| kodak-3dgs-initial-render-cpu | 169.761 | 170.989 | 5.89 | 413.1 |
| kodak-3dgs-initial-render-metal | 11.683 | 13.084 | 85.59 | 437.4 |
| div2k-cholesky-initial-train-cpu | 212.389 | 218.999 | 4.71 | 370.9 |
| div2k-cholesky-initial-train-metal | 19.494 | 22.461 | 51.30 | 407.9 |
| div2k-cholesky-initial-render-cpu | 125.517 | 129.493 | 7.97 | 321.8 |
| div2k-cholesky-initial-render-metal | 9.030 | 9.977 | 110.74 | 349.3 |
| div2k-cholesky-trained1000-train-cpu | 289.712 | 296.153 | 3.45 | 368.6 |
| div2k-cholesky-trained1000-train-metal | 29.318 | 29.878 | 34.11 | 410.1 |
| div2k-cholesky-trained1000-render-cpu | 149.994 | 154.667 | 6.67 | 323.1 |
| div2k-cholesky-trained1000-render-metal | 8.481 | 9.038 | 117.91 | 352.4 |
| div2k-rs-initial-train-cpu | 189.408 | 193.986 | 5.28 | 365.0 |
| div2k-rs-initial-train-metal | 19.436 | 19.965 | 51.45 | 408.5 |
| div2k-rs-initial-render-cpu | 112.482 | 113.394 | 8.89 | 321.6 |
| div2k-rs-initial-render-metal | 7.455 | 9.568 | 134.14 | 349.7 |
| div2k-3dgs-initial-train-cpu | 657.800 | 676.938 | 1.52 | 729.8 |
| div2k-3dgs-initial-train-metal | 228.960 | 257.395 | 4.37 | 779.6 |
| div2k-3dgs-initial-render-cpu | 273.266 | 279.512 | 3.66 | 436.0 |
| div2k-3dgs-initial-render-metal | 13.739 | 15.249 | 72.78 | 460.2 |
