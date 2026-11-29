# 分支设计与结果索引

[English](README.md) | [简体中文](README.zh-CN.md)

截至 2026-11-29，共 26 个本地分支：main、24 个探索、1 个集中证据归档。下表提交为文档整理前的源码快照；后续文档提交不改变实现。主线同时保存每个分支文档镜像，各历史分支根目录提供其自身的两种语言 README。

| 分支 | 类型 | 源码提交 |
| --- | --- | --- |
| [`archive/evidence`](archive--evidence/README.zh-CN.md) | 证据归档 / evidence only | `d3e6b22b3117` |
| [`explore/forward-batch32`](explore--forward-batch32/README.zh-CN.md) | 历史完整源码 / historical full source | `5142f3d8927e` |
| [`explore/forward-exp2`](explore--forward-exp2/README.zh-CN.md) | 历史完整源码 / historical full source | `11465414bf11` |
| [`explore/forward-pair`](explore--forward-pair/README.zh-CN.md) | 历史完整源码 / historical full source | `2b26f6292202` |
| [`explore/forward-pixel`](explore--forward-pixel/README.zh-CN.md) | 历史完整源码 / historical full source | `41eb29e29130` |
| [`explore/forward-quad`](explore--forward-quad/README.zh-CN.md) | 历史完整源码 / historical full source | `185fcc4ca876` |
| [`explore/forward-small`](explore--forward-small/README.zh-CN.md) | 历史完整源码 / historical full source | `800ce3fe0e4a` |
| [`explore/forward-tight`](explore--forward-tight/README.zh-CN.md) | 历史完整源码 / historical full source | `dc9b4aa627ee` |
| [`explore/forward-tight-batch32`](explore--forward-tight-batch32/README.zh-CN.md) | 历史完整源码 / historical full source | `656c48e0413e` |
| [`explore/forward-wide`](explore--forward-wide/README.zh-CN.md) | 历史完整源码 / historical full source | `e6802f130b79` |
| [`explore/forward-wide-batch32`](explore--forward-wide-batch32/README.zh-CN.md) | 历史完整源码 / historical full source | `e856a2279849` |
| [`explore/full-sum-forward-20261127`](explore--full-sum-forward-20261127/README.zh-CN.md) | 历史完整源码 / historical full source | `754696287f29` |
| [`explore/raster-ballot`](explore--raster-ballot/README.zh-CN.md) | 历史完整源码 / historical full source | `bd25ade8199a` |
| [`explore/raster-combo-all`](explore--raster-combo-all/README.zh-CN.md) | 历史完整源码 / historical full source | `7176fa988bab` |
| [`explore/raster-combo-cutoff`](explore--raster-combo-cutoff/README.zh-CN.md) | 历史完整源码 / historical full source | `510d5a8e380e` |
| [`explore/raster-combo-half`](explore--raster-combo-half/README.zh-CN.md) | 历史完整源码 / historical full source | `397269cf55cc` |
| [`explore/raster-combo3`](explore--raster-combo3/README.zh-CN.md) | 历史完整源码 / historical full source | `445baeb014e9` |
| [`explore/raster-combo4`](explore--raster-combo4/README.zh-CN.md) | 历史完整源码 / historical full source | `9ec494163020` |
| [`explore/raster-cutoff`](explore--raster-cutoff/README.zh-CN.md) | 历史完整源码 / historical full source | `58e48a03337a` |
| [`explore/raster-ellipse`](explore--raster-ellipse/README.zh-CN.md) | 历史完整源码 / historical full source | `cd53288b4c36` |
| [`explore/raster-gpu-all`](explore--raster-gpu-all/README.zh-CN.md) | 历史完整源码 / historical full source | `d9165025b352` |
| [`explore/raster-gpu-ellipse`](explore--raster-gpu-ellipse/README.zh-CN.md) | 历史完整源码 / historical full source | `48aa5d053071` |
| [`explore/raster-gpu-subgroup`](explore--raster-gpu-subgroup/README.zh-CN.md) | 历史完整源码 / historical full source | `0c0c6645890b` |
| [`explore/raster-half-stage`](explore--raster-half-stage/README.zh-CN.md) | 历史完整源码 / historical full source | `09aa23ea817f` |
| [`explore/raster-subgroup16`](explore--raster-subgroup16/README.zh-CN.md) | 历史完整源码 / historical full source | `1b6e194412f0` |
| [`main`](main/README.zh-CN.md) | 主线 / main | `7c7a16dff875` |


历史 full-sum 不等于主线 first-256。分支名只表示方案，不意味着性能更好；组合缺少独立测量时明确标记。完整来源目录见 [历史分支清单](../../reports/exploration-branches-20261127.json)，原始结果大多在 Git 忽略的 runs/ 下，关键数值摘录在各 results.json 中。

各历史分支本次新增的文档提交与原源码提交对照见 [提交清单](documentation-commits.json)。主线 README、分支文档镜像与该清单一并纳入主线提交。

主线测速已收敛为 [一个完整脚本](../../benchmarks/README.md)。历史分支文档中的实验入口属于各自分支快照；主线的过程脚本与中间报告可从 Git 提交 `0d7db5b` 读取。
