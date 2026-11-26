# Metal 深度性能测量数据

单位：ms；普通延迟与诊断计时分别列出。

| 场景 | 普通 median | p95 | p99 | GPU median | 三轮普通 median |
|---|---:|---:|---:|---:|---|
| div2k-cholesky-initial-forward | 1.0377 | 1.2622 | 1.3990 | 0.4723 | 1.0408, 1.0368, 1.0325 |
| div2k-cholesky-initial-prepared | 0.6680 | 0.8347 | 1.0350 | 0.3570 | 0.6709, 0.6623, 0.6681 |
| div2k-cholesky-initial-train | 1.7886 | 2.2570 | 2.4789 | 1.4569 | 1.7814, 1.8000, 1.7879 |
| div2k-cholesky-trained1000-forward | 1.1356 | 1.3764 | 1.6335 | 0.5684 | 1.1335, 1.1377, 1.1381 |
| div2k-cholesky-trained1000-prepared | 0.7520 | 0.8785 | 1.2421 | 0.4455 | 0.7573, 0.7492, 0.7423 |
| div2k-cholesky-trained1000-train | 2.0310 | 2.1183 | 2.1565 | 1.7055 | 2.0284, 2.0335, 2.0339 |
| div2k-rs-initial-forward | 0.9876 | 1.2227 | 1.4884 | 0.4219 | 0.9855, 0.9831, 0.9970 |
| div2k-rs-initial-prepared | 0.5211 | 0.9388 | 1.1717 | 0.3027 | 0.5197, 0.5148, 0.7052 |
| div2k-rs-initial-train | 1.6453 | 1.7239 | 1.9325 | 1.3191 | 1.6435, 1.6477, 1.6431 |
| kodak-cholesky-initial-forward | 1.4240 | 2.2066 | 2.3955 | 1.0719 | 0.8037, 1.4322, 1.4305 |
| kodak-cholesky-initial-prepared | 0.6573 | 0.6888 | 0.9240 | 0.3529 | 0.6659, 0.6498, 0.6665 |
| kodak-cholesky-initial-train | 1.6018 | 1.9871 | 2.2670 | 1.2753 | 1.6255, 1.5897, 1.5998 |
| kodak-cholesky-trained1000-forward | 0.9931 | 1.2522 | 1.9496 | 0.5115 | 0.9886, 0.9914, 0.9961 |
| kodak-cholesky-trained1000-prepared | 0.6738 | 0.8872 | 1.3602 | 0.4041 | 0.6627, 0.7141, 0.6717 |
| kodak-cholesky-trained1000-train | 1.7404 | 2.6691 | 3.0172 | 1.4127 | 1.7519, 1.7127, 1.7845 |
| kodak-rs-initial-forward | 0.8680 | 0.9077 | 0.9975 | 0.4009 | 0.8713, 0.8658, 0.8828 |
| kodak-rs-initial-prepared | 0.5426 | 0.7536 | 1.0148 | 0.3024 | 0.5373, 0.5397, 0.5442 |
| kodak-rs-initial-train | 1.4498 | 2.2255 | 2.5893 | 1.1348 | 1.4814, 1.4583, 1.4423 |

## 训练的单提交 GPU pass 计时

| 场景 | 阶段 | median | p95 |
|---|---|---:|---:|
| div2k-cholesky-initial-train | raster_backward_direct | 0.42746 | 0.52099 |
| div2k-cholesky-initial-train | raster_forward | 0.35612 | 0.36249 |
| div2k-cholesky-initial-train | mse_gradient | 0.27621 | 0.28317 |
| div2k-cholesky-initial-train | mse_reduce | 0.14796 | 0.17338 |
| div2k-cholesky-initial-train | adan_update | 0.07694 | 0.08198 |
| div2k-cholesky-initial-train | project_backward | 0.02021 | 0.02192 |
| div2k-cholesky-initial-train | parameter_transform | 0.01838 | 0.02517 |
| div2k-cholesky-initial-train | empty_image | 0.01654 | 0.04796 |
| div2k-cholesky-initial-train | bin2d_scatter | 0.01646 | 0.01946 |
| div2k-cholesky-initial-train | bin2d_prefix | 0.01429 | 0.01459 |
| div2k-cholesky-initial-train | parameter_pack | 0.01400 | 0.01492 |
| div2k-cholesky-initial-train | bin2d_count | 0.01288 | 0.01354 |
| div2k-cholesky-initial-train | parameter_backward | 0.01096 | 0.01192 |
| div2k-cholesky-initial-train | scan_offsets | 0.00996 | 0.01055 |
| div2k-cholesky-initial-train | bin2d_simd_sort | 0.00867 | 0.00934 |
| div2k-cholesky-initial-train | intersection_scan | 0.00500 | 0.00542 |
| div2k-cholesky-initial-train | project | 0.00492 | 0.00617 |
| div2k-cholesky-initial-train | scan_add | 0.00237 | 0.00275 |
| div2k-cholesky-trained1000-train | raster_backward_direct | 0.57744 | 0.85267 |
| div2k-cholesky-trained1000-train | raster_forward | 0.45156 | 0.53440 |
| div2k-cholesky-trained1000-train | mse_gradient | 0.27469 | 0.30426 |
| div2k-cholesky-trained1000-train | mse_reduce | 0.14821 | 0.18485 |
| div2k-cholesky-trained1000-train | adan_update | 0.07658 | 0.09448 |
| div2k-cholesky-trained1000-train | bin2d_scatter | 0.02033 | 0.02400 |
| div2k-cholesky-trained1000-train | project_backward | 0.01950 | 0.02447 |
| div2k-cholesky-trained1000-train | parameter_transform | 0.01883 | 0.02459 |
| div2k-cholesky-trained1000-train | empty_image | 0.01658 | 0.05993 |
| div2k-cholesky-trained1000-train | bin2d_count | 0.01488 | 0.01924 |
| div2k-cholesky-trained1000-train | bin2d_prefix | 0.01429 | 0.01692 |
| div2k-cholesky-trained1000-train | parameter_pack | 0.01388 | 0.01454 |
| div2k-cholesky-trained1000-train | bin2d_simd_sort | 0.01183 | 0.01345 |
| div2k-cholesky-trained1000-train | parameter_backward | 0.01063 | 0.01417 |
| div2k-cholesky-trained1000-train | scan_offsets | 0.00992 | 0.01431 |
| div2k-cholesky-trained1000-train | project | 0.00508 | 0.01196 |
| div2k-cholesky-trained1000-train | intersection_scan | 0.00500 | 0.00851 |
| div2k-cholesky-trained1000-train | scan_add | 0.00242 | 0.00547 |
| div2k-rs-initial-train | raster_backward_direct | 0.33773 | 0.40660 |
| div2k-rs-initial-train | raster_forward | 0.31444 | 0.33039 |
| div2k-rs-initial-train | mse_gradient | 0.27346 | 0.28593 |
| div2k-rs-initial-train | mse_reduce | 0.14804 | 0.17754 |
| div2k-rs-initial-train | adan_update | 0.07331 | 0.08475 |
| div2k-rs-initial-train | project_backward | 0.01983 | 0.02133 |
| div2k-rs-initial-train | parameter_transform | 0.01742 | 0.02709 |
| div2k-rs-initial-train | empty_image | 0.01652 | 0.05326 |
| div2k-rs-initial-train | bin2d_scatter | 0.01567 | 0.01884 |
| div2k-rs-initial-train | parameter_backward | 0.01475 | 0.01908 |
| div2k-rs-initial-train | bin2d_prefix | 0.01429 | 0.01639 |
| div2k-rs-initial-train | parameter_pack | 0.01404 | 0.01467 |
| div2k-rs-initial-train | bin2d_count | 0.01258 | 0.01842 |
| div2k-rs-initial-train | scan_offsets | 0.00979 | 0.01259 |
| div2k-rs-initial-train | bin2d_simd_sort | 0.00842 | 0.00966 |
| div2k-rs-initial-train | project | 0.00600 | 0.01231 |
| div2k-rs-initial-train | intersection_scan | 0.00538 | 0.00827 |
| div2k-rs-initial-train | scan_add | 0.00237 | 0.00470 |
| kodak-cholesky-initial-train | raster_backward_direct | 0.42071 | 0.46829 |
| kodak-cholesky-initial-train | raster_forward | 0.35113 | 0.35634 |
| kodak-cholesky-initial-train | mse_gradient | 0.16525 | 0.18040 |
| kodak-cholesky-initial-train | adan_update | 0.09131 | 0.09934 |
| kodak-cholesky-initial-train | mse_reduce | 0.08681 | 0.08854 |
| kodak-cholesky-initial-train | project_backward | 0.02083 | 0.02213 |
| kodak-cholesky-initial-train | parameter_transform | 0.01983 | 0.02294 |
| kodak-cholesky-initial-train | bin2d_scatter | 0.01627 | 0.01921 |
| kodak-cholesky-initial-train | parameter_pack | 0.01496 | 0.01546 |
| kodak-cholesky-initial-train | bin2d_count | 0.01294 | 0.01342 |
| kodak-cholesky-initial-train | parameter_backward | 0.01125 | 0.01180 |
| kodak-cholesky-initial-train | empty_image | 0.01025 | 0.01097 |
| kodak-cholesky-initial-train | bin2d_simd_sort | 0.01013 | 0.01075 |
| kodak-cholesky-initial-train | scan_offsets | 0.01004 | 0.01046 |
| kodak-cholesky-initial-train | bin2d_prefix | 0.00863 | 0.00875 |
| kodak-cholesky-initial-train | intersection_scan | 0.00533 | 0.00567 |
| kodak-cholesky-initial-train | project | 0.00492 | 0.00542 |
| kodak-cholesky-initial-train | scan_add | 0.00237 | 0.00254 |
| kodak-cholesky-trained1000-train | raster_backward_direct | 0.49117 | 0.78871 |
| kodak-cholesky-trained1000-train | raster_forward | 0.40950 | 0.45450 |
| kodak-cholesky-trained1000-train | mse_gradient | 0.16546 | 0.19118 |
| kodak-cholesky-trained1000-train | adan_update | 0.09083 | 0.11198 |
| kodak-cholesky-trained1000-train | mse_reduce | 0.08642 | 0.10813 |
| kodak-cholesky-trained1000-train | project_backward | 0.02092 | 0.02643 |
| kodak-cholesky-trained1000-train | parameter_transform | 0.02010 | 0.02620 |
| kodak-cholesky-trained1000-train | bin2d_scatter | 0.01842 | 0.02496 |
| kodak-cholesky-trained1000-train | parameter_pack | 0.01438 | 0.01513 |
| kodak-cholesky-trained1000-train | bin2d_count | 0.01400 | 0.01946 |
| kodak-cholesky-trained1000-train | bin2d_simd_sort | 0.01156 | 0.01404 |
| kodak-cholesky-trained1000-train | parameter_backward | 0.01100 | 0.01642 |
| kodak-cholesky-trained1000-train | empty_image | 0.01025 | 0.04521 |
| kodak-cholesky-trained1000-train | scan_offsets | 0.00996 | 0.01511 |
| kodak-cholesky-trained1000-train | bin2d_prefix | 0.00863 | 0.01163 |
| kodak-cholesky-trained1000-train | intersection_scan | 0.00529 | 0.00996 |
| kodak-cholesky-trained1000-train | project | 0.00492 | 0.01870 |
| kodak-cholesky-trained1000-train | scan_add | 0.00242 | 0.00867 |
| kodak-rs-initial-train | raster_backward_direct | 0.32675 | 0.50118 |
| kodak-rs-initial-train | raster_forward | 0.30598 | 0.32139 |
| kodak-rs-initial-train | mse_gradient | 0.16558 | 0.17342 |
| kodak-rs-initial-train | adan_update | 0.08879 | 0.09476 |
| kodak-rs-initial-train | mse_reduce | 0.08692 | 0.10563 |
| kodak-rs-initial-train | project_backward | 0.01998 | 0.02509 |
| kodak-rs-initial-train | parameter_transform | 0.01867 | 0.02592 |
| kodak-rs-initial-train | bin2d_scatter | 0.01842 | 0.02147 |
| kodak-rs-initial-train | parameter_backward | 0.01798 | 0.02018 |
| kodak-rs-initial-train | parameter_pack | 0.01413 | 0.01492 |
| kodak-rs-initial-train | bin2d_count | 0.01246 | 0.01929 |
| kodak-rs-initial-train | empty_image | 0.01029 | 0.03577 |
| kodak-rs-initial-train | bin2d_simd_sort | 0.00996 | 0.01240 |
| kodak-rs-initial-train | scan_offsets | 0.00975 | 0.01484 |
| kodak-rs-initial-train | bin2d_prefix | 0.00863 | 0.01146 |
| kodak-rs-initial-train | project | 0.00596 | 0.01367 |
| kodak-rs-initial-train | intersection_scan | 0.00517 | 0.00989 |
| kodak-rs-initial-train | scan_add | 0.00237 | 0.00839 |
