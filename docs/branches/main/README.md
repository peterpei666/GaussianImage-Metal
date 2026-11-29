# main

[English](README.md) | [简体中文](README.zh-CN.md)

Documentation date: 2026-11-29. Documented source commit: `7c7a16dff875efce2f72c12cea4e7349a11bb194`.

## Design

Preserve upstream-first-256 semantics while combining resident GPU L2/Adan, batches of up to 16 steps, per-Gaussian backward reduction, fused passes, activation/buffer reuse and conservative ellipse/16-lane/ballot raster optimizations. Defaults use precise/stable training and fast/unordered inference, with speed-oriented options evaluated separately.

## Results and usage

All 15 profiles ×172 scenes ×50K steps completed. Current training takes 41.48–83.42 s/image across four groups, with 1118.8–2027.7 synchronous FPS. Fast-combined trains 8.8%–10.8% faster, with worst-image PSNR −0.44719 dB. See the mainline root README for installation, complete commands, tables and timing boundaries.

## Evidence and limitations

See [results.json](results.json) for numeric excerpts and source paths. This documents existing records without rerunning training or claiming hardware equivalence. Full synchronous forward, GPU batches and training loops have distinct boundaries; RSS and Metal allocation figures must not be added.
