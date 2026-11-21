"""Compare the tagged Metal baseline with the optimized profiling matrix."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


MIB = 2 ** 20


def table(headers, rows):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
        *("| " + " | ".join(str(value) for value in row) + " |" for row in rows),
    ])


def read_cases(folder):
    return {
        case["name"]: json.loads(Path(case["result"]).read_text())
        for case in json.loads((folder / "manifest.json").read_text())
        if case["returncode"] == 0
    }


def kernel_ms(record, kernel, field="native_seconds"):
    return record["kernels"].get(kernel, {}).get(field, {}).get("mean", 0) * 1000


def compact(record):
    return {key: record[key] for key in (
        "initial_state_sha256", "baseline_ms", "memory", "spans", "kernels",
    )}


def main(args):
    before = read_cases(args.baseline)
    after = read_cases(args.optimized)
    assert len(after) == 16
    for name in after:
        assert before[name]["initial_state_sha256"] == after[name]["initial_state_sha256"]
    args.output.mkdir(parents=True, exist_ok=True)
    validation = json.loads(args.validation.read_text())
    comparison = {
        "baseline_commit": "59342d5", "baseline_tag": "metal-performance-baseline",
        "cases": {name: {"before": compact(before[name]), "after": compact(record)}
                  for name, record in after.items()},
        "validation": validation,
        "optimized_source_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path("gsplat/backend.py"), Path("gsplat/utils.py"),
                Path("gsplat/native/metal.mm"), Path("gsplat/native/metal_raster.inc"),
                Path("gsplat/native/metal_sort.inc"),
            )
        },
    }
    quality = []
    for dataset, stem in (("kodak", "kodim01"), ("div2k", "0801x2")):
        old_path = Path("runs/reproduction") / f"metal-precise-{stem}" / "metrics.json"
        new_path = Path("runs/performance/optimized-quality") / stem / "metrics.json"
        if old_path.exists() and new_path.exists():
            old = next(row for row in json.loads(old_path.read_text()) if row["step"] == 1000)
            new = json.loads(new_path.read_text())
            quality.append({"dataset": dataset, "baseline": old, "optimized": new,
                            "psnr_gap_db": new["psnr"] - old["psnr"]})
    comparison["quality_1000_steps"] = quality
    # Contemporary reruns of the archived baseline are optional.
    recheck = {}
    for path in sorted(Path("runs/performance/baseline-recheck").glob("*.json")):
        if path.name.endswith(".trace.json"):
            continue
        recheck[path.stem] = json.loads(path.read_text())
    comparison["baseline_recheck"] = {name: compact(data) for name, data in recheck.items()}
    (args.output / "metal-optimization.json").write_text(json.dumps(comparison, indent=2) + "\n")

    with (args.output / "metal-optimization.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["case", "baseline_median_ms", "optimized_median_ms", "speedup",
                         "baseline_p95_ms", "optimized_p95_ms",
                         "baseline_rss_peak_bytes", "optimized_rss_peak_bytes"])
        for name, record in after.items():
            old = before[name]
            writer.writerow([name, old["baseline_ms"]["median"], record["baseline_ms"]["median"],
                             old["baseline_ms"]["median"] / record["baseline_ms"]["median"],
                             old["baseline_ms"]["p95"], record["baseline_ms"]["p95"],
                             old["memory"]["rss_sampled_peak_bytes"],
                             record["memory"]["rss_sampled_peak_bytes"]])

    lines = [
        "# Metal 优化对照",
        "",
        "优化前代码和完整测速报告已保存于 Git 提交 59342d5，标签为 metal-performance-baseline。"
        "本轮使用相同的两张真实图、30,000 点、模型初始权重、2 个 PyTorch 线程、5 次预热和 "
        "20 次测量。16 个 Metal 场景逐个运行，每场景使用独立进程。基线来自已保存的完整测速矩阵。",
        "",
        "## 实现",
        "",
        "- 2D RGB 求和反向采用每个 SIMD group 处理一个 tile/Gaussian 对的方式，"
        "相邻 lane 读取连续像素梯度，SIMD 归约后写出一个局部结果。"
        "第二次 dispatch 按 Gaussian 合并各 tile 结果。浮点全局原子累加已消除，"
        "每个交点保留一次整型原子交换，用于登记局部结果的位置。",
        "- RGB 前向将 tile 内高斯参数加载到 threadgroup 内存，像素颜色保存在寄存器中，"
        "最后统一写回。3DGS 反向同样复用 tile 数据，并在 SIMD group 内归约，"
        "把有贡献的像素组的全局原子写入最多减少 32 倍。",
        "- 排序采用 GPU 直方图、前缀和、scatter 与 tile 内 bitonic sort，"
        "在同一 command buffer 中完成。tile bin 表按真实 tile 数分配。",
        "- 共享缓冲区按调用线程复用，减少反复分配。前向完整覆盖的输出和求和反向完整写回的梯度，"
        "省去原有零初始化 CPU 输出缓冲区的上传。",
        "",
        "## 端到端测速",
        "",
    ]
    rows = []
    for name, record in after.items():
        old = before[name]["baseline_ms"]
        new = record["baseline_ms"]
        rows.append([name, f"{old['median']:.3f}", f"{new['median']:.3f}",
                     f"{old['median'] / new['median']:.2f}×",
                     f"{old['p95']:.3f}", f"{new['p95']:.3f}"])
    lines += [table(["场景", "原 median ms", "优化 median ms", "加速", "原 p95 ms", "优化 p95 ms"], rows), ""]

    lines += ["## 已训练 Cholesky 的算子耗时", "",
              "native 时间包含 CPU 侧缓冲区操作、提交、同步和 GPU 执行。GPU 时间为 command buffer 的设备时间戳区间。"
              "排序的新时间包含交点生成、分桶和 tile 内排序，旧时间包含交点生成、CPU sort/gather 与 tile 边界生成。",
              ""]
    rows = []
    for dataset in ("kodak", "div2k"):
        name = f"{dataset}-cholesky-trained1000-train-metal"
        old, new = before[name], after[name]
        old_sort = sum(kernel_ms(old, kernel) for kernel in (
            "map_gaussian_to_intersects", "get_tile_bin_edges"
        )) + sum(old["spans"][label]["per_iteration_ms"]["mean"] for label in ("torch.sort", "torch.gather"))
        rows.append([dataset, "交点与排序", f"{old_sort:.3f}",
                     f"{kernel_ms(new, 'bin_and_sort'):.3f}", "—",
                     f"{kernel_ms(new, 'bin_and_sort', 'gpu_seconds'):.3f}"])
        for kernel in ("raster_forward", "raster_backward"):
            rows.append([
                dataset, kernel, f"{kernel_ms(old, kernel):.3f}", f"{kernel_ms(new, kernel):.3f}",
                f"{kernel_ms(old, kernel, 'gpu_seconds'):.3f}",
                f"{kernel_ms(new, kernel, 'gpu_seconds'):.3f}",
            ])
    lines += [table(["数据", "算子", "原 native ms", "优化 native ms", "原 GPU ms", "优化 GPU ms"], rows), ""]

    lines += ["## 内存与复制", "",
              "RSS 是 2 ms 间隔的进程采样峰值，包含 Python、PyTorch、模型和测试快照。"
              "Metal 资源为 currentAllocatedSize 的采样最大值，包含缓存的复用缓冲区。"
              "两项在统一内存架构上有重叠。复制量统计的是 memcpy 的逻辑字节数。",
              ""]
    rows = []
    for dataset in ("kodak", "div2k"):
        for phase in ("train", "render"):
            name = f"{dataset}-cholesky-trained1000-{phase}-metal"
            old, new = before[name], after[name]
            transfers = []
            gpu_resources = []
            for record in (old, new):
                transfers.append(sum((values["copy_in_bytes"]["mean"] + values["copy_out_bytes"]["mean"]) *
                                     values["calls"] / record["repeats"]
                                     for values in record["kernels"].values()) / MIB)
                gpu_resources.append(max(values["device_allocated_bytes"]["max"]
                                         for values in record["kernels"].values()) / MIB)
            rows.append([dataset, phase,
                         f"{old['memory']['rss_sampled_peak_bytes'] / MIB:.1f}",
                         f"{new['memory']['rss_sampled_peak_bytes'] / MIB:.1f}",
                         *(f"{value:.2f}" for value in gpu_resources),
                         *(f"{value:.2f}" for value in transfers)])
    lines += [table(["数据", "模式", "原 RSS MiB", "优化 RSS MiB", "原 Metal MiB", "优化 Metal MiB",
                     "原复制 MiB/次", "优化复制 MiB/次"], rows), ""]

    lines += ["## 正确性与兼容行为", "",
              "- 六组模型初始化与两组已有训练权重，共八组真实图像验证，比较渲染、PSNR/MS-SSIM 和全部参数梯度。"
              "结果见 metal-optimization.json 的 validation。",
              "- 覆盖 1 / 31 / 32 / 33 / 256 / 257 / 1024 / 1025 个交点、稀疏 tile、零深度、"
              "相同非零深度、多批次 alpha 合成、非 16 倍数图像及跨线程缓冲区使用。",
              "- 保留上游 RGB 求和路径每个 tile 首批 256 个交点的行为。"
              "全零深度且单 tile 超过 256 个交点时，使用原有 torch.sort 选择。"
              "一般深度单 tile 超过 1024 个交点或出现相同深度时也回退到原排序，保留 alpha 混合顺序。",
              "- 本次 3DGS 场景仍触发了兼容排序回退，CPU sort 约为 2.5–2.8 ms/步。"
              "本次两种 2D 模型的常规测试路径已消除 CPU sort。",
              "- 常规全零深度排序按 Gaussian ID 打破平局，归约顺序也随并行实现变化，"
              "因此浮点结果使用误差容限验证。3DGS 初始化的尺度各向同性，旋转梯度接近零，"
              "相对误差应结合其约 1e-12 的绝对误差阅读。",
              ""]
    if quality:
        rows = [[entry["dataset"], f"{entry['baseline']['psnr']:.6f}",
                 f"{entry['optimized']['psnr']:.6f}", f"{entry['psnr_gap_db']:+.6f}",
                 f"{entry['baseline']['ms_ssim']:.6f}", f"{entry['optimized']['ms_ssim']:.6f}"]
                for entry in quality]
        lines += ["从相同随机种子独立训练 1,000 步的画质对照如下。", "",
                  table(["数据", "原 PSNR", "优化 PSNR", "差值 dB", "原 MS-SSIM", "优化 MS-SSIM"], rows), ""]
    if recheck:
        lines += ["## 归档基线复测", "",
                  "从基线标签导出独立源码，并在优化后重新执行同样的已训练 Cholesky 场景。"
                  "用于观察不同时段的运行波动。",
                  "",
                  table(["场景", "原记录 median ms", "归档复测 median ms", "优化 median ms"],
                        [[name, f"{before[name]['baseline_ms']['median']:.3f}",
                          f"{record['baseline_ms']['median']:.3f}",
                          f"{after[name]['baseline_ms']['median']:.3f}"]
                         for name, record in recheck.items()]), ""]
    lines += [
        "## 复跑",
        "",
        "```sh",
        "GI_TEST_METAL=1 .venv/bin/python -m unittest discover -s tests",
        ".venv/bin/python benchmarks/validate_metal.py",
        ".venv/bin/python benchmarks/suite.py --backends metal --output runs/performance/optimized",
        ".venv/bin/python benchmarks/compare_metal.py",
        "```",
        "",
        "新的完整算子记录和 trace 位于 runs/performance/optimized/。基线原始数据位于 runs/performance/full/。"
        "主要剩余开销包括 CPU 上的 PyTorch 损失与自动求导、共享缓冲区复制和逐算子同步，"
        "3DGS 的 SSIM 卷积仍占较高比例。",
        "",
    ]
    (args.output / "metal-optimization.md").write_text("\n".join(lines))
    print(args.output / "metal-optimization.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("runs/performance/full"))
    parser.add_argument("--optimized", type=Path, default=Path("runs/performance/optimized"))
    parser.add_argument("--validation", type=Path, default=Path("runs/performance/optimized-validation.json"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    main(parser.parse_args())
