# Branch design and results

[English](README.md) | [简体中文](README.zh-CN.md)

As of 2026-11-29: 26 local branches, comprising main, 24 explorations and one consolidated evidence archive. Commits below identify source snapshots before documentation updates; subsequent documentation commits leave implementation unchanged. Mainline retains mirrored branch documents; each historical branch has its own bilingual root README.

| Branch | Type | Source commit |
| --- | --- | --- |
| [`archive/evidence`](archive--evidence/README.md) | 证据归档 / evidence only | `d3e6b22b3117` |
| [`explore/forward-batch32`](explore--forward-batch32/README.md) | 历史完整源码 / historical full source | `5142f3d8927e` |
| [`explore/forward-exp2`](explore--forward-exp2/README.md) | 历史完整源码 / historical full source | `11465414bf11` |
| [`explore/forward-pair`](explore--forward-pair/README.md) | 历史完整源码 / historical full source | `2b26f6292202` |
| [`explore/forward-pixel`](explore--forward-pixel/README.md) | 历史完整源码 / historical full source | `41eb29e29130` |
| [`explore/forward-quad`](explore--forward-quad/README.md) | 历史完整源码 / historical full source | `185fcc4ca876` |
| [`explore/forward-small`](explore--forward-small/README.md) | 历史完整源码 / historical full source | `800ce3fe0e4a` |
| [`explore/forward-tight`](explore--forward-tight/README.md) | 历史完整源码 / historical full source | `dc9b4aa627ee` |
| [`explore/forward-tight-batch32`](explore--forward-tight-batch32/README.md) | 历史完整源码 / historical full source | `656c48e0413e` |
| [`explore/forward-wide`](explore--forward-wide/README.md) | 历史完整源码 / historical full source | `e6802f130b79` |
| [`explore/forward-wide-batch32`](explore--forward-wide-batch32/README.md) | 历史完整源码 / historical full source | `e856a2279849` |
| [`explore/full-sum-forward-20261127`](explore--full-sum-forward-20261127/README.md) | 历史完整源码 / historical full source | `754696287f29` |
| [`explore/raster-ballot`](explore--raster-ballot/README.md) | 历史完整源码 / historical full source | `bd25ade8199a` |
| [`explore/raster-combo-all`](explore--raster-combo-all/README.md) | 历史完整源码 / historical full source | `7176fa988bab` |
| [`explore/raster-combo-cutoff`](explore--raster-combo-cutoff/README.md) | 历史完整源码 / historical full source | `510d5a8e380e` |
| [`explore/raster-combo-half`](explore--raster-combo-half/README.md) | 历史完整源码 / historical full source | `397269cf55cc` |
| [`explore/raster-combo3`](explore--raster-combo3/README.md) | 历史完整源码 / historical full source | `445baeb014e9` |
| [`explore/raster-combo4`](explore--raster-combo4/README.md) | 历史完整源码 / historical full source | `9ec494163020` |
| [`explore/raster-cutoff`](explore--raster-cutoff/README.md) | 历史完整源码 / historical full source | `58e48a03337a` |
| [`explore/raster-ellipse`](explore--raster-ellipse/README.md) | 历史完整源码 / historical full source | `cd53288b4c36` |
| [`explore/raster-gpu-all`](explore--raster-gpu-all/README.md) | 历史完整源码 / historical full source | `d9165025b352` |
| [`explore/raster-gpu-ellipse`](explore--raster-gpu-ellipse/README.md) | 历史完整源码 / historical full source | `48aa5d053071` |
| [`explore/raster-gpu-subgroup`](explore--raster-gpu-subgroup/README.md) | 历史完整源码 / historical full source | `0c0c6645890b` |
| [`explore/raster-half-stage`](explore--raster-half-stage/README.md) | 历史完整源码 / historical full source | `09aa23ea817f` |
| [`explore/raster-subgroup16`](explore--raster-subgroup16/README.md) | 历史完整源码 / historical full source | `1b6e194412f0` |
| [`main`](main/README.md) | 主线 / main | `7c7a16dff875` |


Historical full-sum differs from mainline first-256. Branch names identify ideas rather than performance rankings; combinations without independent measurements are marked explicitly. See the [historical inventory](../../reports/exploration-branches-20261127.json). Most raw artifacts are under Git-ignored runs/; key numeric excerpts are retained in each results.json.

See the [documentation commit manifest](documentation-commits.json) for historical source-to-documentation commit mappings. Mainline commits include the root README, branch documentation mirrors and this manifest.

Mainline benchmarking is consolidated into [one complete script](../../benchmarks/README.md). Experiment commands in branch documents belong to those historical snapshots. Retired mainline scripts and intermediate reports remain in Git commit `0d7db5b`.
