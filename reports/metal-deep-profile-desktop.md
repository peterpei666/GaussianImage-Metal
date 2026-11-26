# Metal 深度性能测量数据

单位：ms；普通延迟与诊断计时分别列出。

| 场景 | 普通 median | p95 | p99 | GPU median | 三轮普通 median |
|---|---:|---:|---:|---:|---|
| div2k-cholesky-initial-forward | 1.5912 | 6.0518 | 7.4332 | 0.5194 | 2.4033, 1.4886, 1.2872 |
| div2k-cholesky-initial-prepared | 0.6137 | 5.2087 | 6.1104 | 0.3533 | 0.6398, 0.5935, 0.6490 |
| div2k-cholesky-initial-train | 3.6192 | 7.4613 | 8.1398 | 1.8435 | 3.5037, 3.6528, 3.6192 |
| div2k-cholesky-trained1000-forward | 1.5710 | 6.0958 | 7.4324 | 0.6147 | 1.5058, 1.6086, 1.5549 |
| div2k-cholesky-trained1000-prepared | 0.7788 | 5.3526 | 6.5110 | 0.4442 | 0.7693, 0.8606, 0.7146 |
| div2k-cholesky-trained1000-train | 4.5122 | 8.7935 | 10.5010 | 2.6607 | 5.8745, 4.0884, 4.1432 |
| div2k-rs-initial-forward | 0.9701 | 5.8633 | 6.7922 | 0.4168 | 1.1428, 0.9725, 0.9253 |
| div2k-rs-initial-prepared | 0.5875 | 5.1849 | 6.6075 | 0.3067 | 0.5295, 0.6379, 0.5563 |
| div2k-rs-initial-train | 3.5847 | 7.1755 | 8.1987 | 1.7409 | 3.3361, 2.7189, 4.1522 |
| kodak-cholesky-initial-forward | 1.2214 | 5.6569 | 6.9561 | 0.4590 | 1.1774, 1.3334, 1.1562 |
| kodak-cholesky-initial-prepared | 0.6523 | 5.2626 | 6.1993 | 0.3505 | 0.6998, 0.5898, 0.6522 |
| kodak-cholesky-initial-train | 3.6221 | 7.6025 | 8.3766 | 1.7127 | 4.7545, 3.3288, 3.0180 |
| kodak-cholesky-trained1000-forward | 1.5654 | 6.0397 | 7.0064 | 0.5639 | 2.2458, 1.1261, 2.0085 |
| kodak-cholesky-trained1000-prepared | 0.7621 | 5.4341 | 6.8457 | 0.4081 | 0.6448, 0.9649, 0.7621 |
| kodak-cholesky-trained1000-train | 3.7518 | 7.5996 | 8.7064 | 1.9767 | 3.4590, 4.5777, 3.6554 |
| kodak-rs-initial-forward | 1.1227 | 5.9059 | 6.9808 | 0.4116 | 1.3985, 1.0159, 1.1000 |
| kodak-rs-initial-prepared | 0.5459 | 5.1217 | 5.4154 | 0.3004 | 0.5367, 0.5363, 0.5845 |
| kodak-rs-initial-train | 3.5283 | 7.9100 | 9.5123 | 1.6232 | 5.0261, 2.6891, 2.4260 |

## 训练的单提交 GPU pass 计时

| 场景 | 阶段 | median | p95 |
|---|---|---:|---:|
| div2k-cholesky-initial-train | raster_backward_direct | 0.46663 | 2.09938 |
| div2k-cholesky-initial-train | raster_forward | 0.35665 | 0.69396 |
| div2k-cholesky-initial-train | mse_gradient | 0.29031 | 0.92597 |
| div2k-cholesky-initial-train | mse_reduce | 0.15031 | 0.27371 |
| div2k-cholesky-initial-train | adan_update | 0.08390 | 0.60706 |
| div2k-cholesky-initial-train | parameter_transform | 0.02710 | 0.79253 |
| div2k-cholesky-initial-train | project_backward | 0.02071 | 0.04763 |
| div2k-cholesky-initial-train | empty_image | 0.01683 | 0.64660 |
| div2k-cholesky-initial-train | bin2d_scatter | 0.01608 | 0.05931 |
| div2k-cholesky-initial-train | bin2d_prefix | 0.01429 | 0.03346 |
| div2k-cholesky-initial-train | parameter_pack | 0.01383 | 0.02256 |
| div2k-cholesky-initial-train | bin2d_count | 0.01263 | 0.05459 |
| div2k-cholesky-initial-train | parameter_backward | 0.01046 | 0.02268 |
| div2k-cholesky-initial-train | project | 0.01004 | 0.03791 |
| div2k-cholesky-initial-train | scan_offsets | 0.00979 | 0.03194 |
| div2k-cholesky-initial-train | bin2d_simd_sort | 0.00867 | 0.07504 |
| div2k-cholesky-initial-train | intersection_scan | 0.00508 | 0.01414 |
| div2k-cholesky-initial-train | scan_add | 0.00237 | 0.01654 |
| div2k-cholesky-trained1000-train | raster_backward_direct | 0.60852 | 2.30500 |
| div2k-cholesky-trained1000-train | raster_forward | 0.45927 | 0.89555 |
| div2k-cholesky-trained1000-train | mse_gradient | 0.29454 | 1.23511 |
| div2k-cholesky-trained1000-train | mse_reduce | 0.15013 | 0.32123 |
| div2k-cholesky-trained1000-train | adan_update | 0.08229 | 0.46718 |
| div2k-cholesky-trained1000-train | parameter_transform | 0.02677 | 0.71519 |
| div2k-cholesky-trained1000-train | project_backward | 0.02046 | 0.06262 |
| div2k-cholesky-trained1000-train | bin2d_scatter | 0.02025 | 0.05418 |
| div2k-cholesky-trained1000-train | empty_image | 0.01804 | 0.35210 |
| div2k-cholesky-trained1000-train | bin2d_count | 0.01467 | 0.03401 |
| div2k-cholesky-trained1000-train | bin2d_prefix | 0.01429 | 0.02897 |
| div2k-cholesky-trained1000-train | parameter_pack | 0.01373 | 0.02405 |
| div2k-cholesky-trained1000-train | bin2d_simd_sort | 0.01171 | 0.07538 |
| div2k-cholesky-trained1000-train | parameter_backward | 0.01058 | 0.02517 |
| div2k-cholesky-trained1000-train | project | 0.01027 | 0.09536 |
| div2k-cholesky-trained1000-train | scan_offsets | 0.00983 | 0.02413 |
| div2k-cholesky-trained1000-train | intersection_scan | 0.00508 | 0.04017 |
| div2k-cholesky-trained1000-train | scan_add | 0.00242 | 0.04406 |
| div2k-rs-initial-train | raster_backward_direct | 0.36844 | 1.21916 |
| div2k-rs-initial-train | raster_forward | 0.31465 | 0.39648 |
| div2k-rs-initial-train | mse_gradient | 0.28513 | 0.76644 |
| div2k-rs-initial-train | mse_reduce | 0.15340 | 0.29074 |
| div2k-rs-initial-train | adan_update | 0.08221 | 0.37752 |
| div2k-rs-initial-train | parameter_transform | 0.02448 | 0.69582 |
| div2k-rs-initial-train | project_backward | 0.02075 | 0.05063 |
| div2k-rs-initial-train | empty_image | 0.01700 | 0.23197 |
| div2k-rs-initial-train | bin2d_scatter | 0.01523 | 0.02910 |
| div2k-rs-initial-train | parameter_backward | 0.01483 | 0.03914 |
| div2k-rs-initial-train | bin2d_prefix | 0.01429 | 0.02858 |
| div2k-rs-initial-train | parameter_pack | 0.01388 | 0.01672 |
| div2k-rs-initial-train | bin2d_count | 0.01229 | 0.02819 |
| div2k-rs-initial-train | project | 0.01056 | 0.01942 |
| div2k-rs-initial-train | scan_offsets | 0.00971 | 0.02380 |
| div2k-rs-initial-train | bin2d_simd_sort | 0.00842 | 0.01434 |
| div2k-rs-initial-train | intersection_scan | 0.00542 | 0.01129 |
| div2k-rs-initial-train | scan_add | 0.00237 | 0.01502 |
| kodak-cholesky-initial-train | raster_backward_direct | 0.44944 | 2.10794 |
| kodak-cholesky-initial-train | raster_forward | 0.35125 | 0.60076 |
| kodak-cholesky-initial-train | mse_gradient | 0.16510 | 0.35037 |
| kodak-cholesky-initial-train | adan_update | 0.09540 | 0.39369 |
| kodak-cholesky-initial-train | mse_reduce | 0.08696 | 0.20479 |
| kodak-cholesky-initial-train | parameter_transform | 0.02646 | 0.72770 |
| kodak-cholesky-initial-train | project_backward | 0.02121 | 0.05354 |
| kodak-cholesky-initial-train | bin2d_scatter | 0.01558 | 0.06016 |
| kodak-cholesky-initial-train | parameter_pack | 0.01400 | 0.01818 |
| kodak-cholesky-initial-train | bin2d_count | 0.01250 | 0.02622 |
| kodak-cholesky-initial-train | parameter_backward | 0.01079 | 0.02848 |
| kodak-cholesky-initial-train | empty_image | 0.01021 | 0.21853 |
| kodak-cholesky-initial-train | scan_offsets | 0.00979 | 0.01732 |
| kodak-cholesky-initial-train | project | 0.00954 | 0.01712 |
| kodak-cholesky-initial-train | bin2d_simd_sort | 0.00946 | 0.04939 |
| kodak-cholesky-initial-train | bin2d_prefix | 0.00858 | 0.02239 |
| kodak-cholesky-initial-train | intersection_scan | 0.00525 | 0.01157 |
| kodak-cholesky-initial-train | scan_add | 0.00237 | 0.01605 |
| kodak-cholesky-trained1000-train | raster_backward_direct | 0.52687 | 2.16960 |
| kodak-cholesky-trained1000-train | raster_forward | 0.40817 | 0.86519 |
| kodak-cholesky-trained1000-train | mse_gradient | 0.16540 | 0.36471 |
| kodak-cholesky-trained1000-train | adan_update | 0.09660 | 0.42753 |
| kodak-cholesky-trained1000-train | mse_reduce | 0.08706 | 0.18725 |
| kodak-cholesky-trained1000-train | parameter_transform | 0.02554 | 0.72333 |
| kodak-cholesky-trained1000-train | project_backward | 0.02146 | 0.06458 |
| kodak-cholesky-trained1000-train | bin2d_scatter | 0.01796 | 0.03268 |
| kodak-cholesky-trained1000-train | parameter_pack | 0.01421 | 0.02199 |
| kodak-cholesky-trained1000-train | bin2d_count | 0.01396 | 0.02975 |
| kodak-cholesky-trained1000-train | bin2d_simd_sort | 0.01090 | 0.01732 |
| kodak-cholesky-trained1000-train | parameter_backward | 0.01075 | 0.04118 |
| kodak-cholesky-trained1000-train | empty_image | 0.01033 | 0.31701 |
| kodak-cholesky-trained1000-train | scan_offsets | 0.00981 | 0.02249 |
| kodak-cholesky-trained1000-train | project | 0.00975 | 0.02088 |
| kodak-cholesky-trained1000-train | bin2d_prefix | 0.00863 | 0.01547 |
| kodak-cholesky-trained1000-train | intersection_scan | 0.00525 | 0.01198 |
| kodak-cholesky-trained1000-train | scan_add | 0.00242 | 0.01459 |
| kodak-rs-initial-train | raster_backward_direct | 0.35223 | 1.59616 |
| kodak-rs-initial-train | raster_forward | 0.30740 | 0.39307 |
| kodak-rs-initial-train | mse_gradient | 0.16523 | 0.39831 |
| kodak-rs-initial-train | adan_update | 0.09254 | 0.59841 |
| kodak-rs-initial-train | mse_reduce | 0.08744 | 0.21455 |
| kodak-rs-initial-train | parameter_transform | 0.02544 | 0.80186 |
| kodak-rs-initial-train | project_backward | 0.02106 | 0.07411 |
| kodak-rs-initial-train | parameter_backward | 0.01542 | 0.05790 |
| kodak-rs-initial-train | bin2d_scatter | 0.01492 | 0.05745 |
| kodak-rs-initial-train | parameter_pack | 0.01379 | 0.03527 |
| kodak-rs-initial-train | bin2d_count | 0.01213 | 0.03463 |
| kodak-rs-initial-train | project | 0.01038 | 0.03639 |
| kodak-rs-initial-train | empty_image | 0.01035 | 0.23238 |
| kodak-rs-initial-train | scan_offsets | 0.00962 | 0.02271 |
| kodak-rs-initial-train | bin2d_simd_sort | 0.00950 | 0.04824 |
| kodak-rs-initial-train | bin2d_prefix | 0.00867 | 0.02478 |
| kodak-rs-initial-train | intersection_scan | 0.00529 | 0.01393 |
| kodak-rs-initial-train | scan_add | 0.00242 | 0.05457 |
