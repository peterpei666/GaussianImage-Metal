"""Aggregate benchmark measurements into a readable report and CSV tables."""

import argparse
import csv
import json
from pathlib import Path


MIB = 2 ** 20
STAGES = {
    "forward.model": "前向总计",
    "loss.total": "损失函数",
    "backward.autograd": "反向总计",
    "optimizer.step": "Adan 更新",
    "optimizer.zero_grad": "梯度清零",
    "scheduler.step": "学习率调度",
}
PHASES = {
    "pipeline_seconds": "pipeline 查找",
    "allocation_seconds": "分配缓冲区",
    "copy_in_seconds": "CPU → shared buffer 复制",
    "encoding_seconds": "创建及编码命令",
    "submit_wait_seconds": "提交和同步等待（含 GPU 执行）",
    "copy_out_seconds": "shared buffer → CPU 复制",
    "gpu_seconds": "GPU 时间戳执行区间",
}


def table(headers, rows):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
        *("| " + " | ".join(str(value) for value in row) + " |" for row in rows),
    ])


def average_ms(record, name):
    return record["spans"].get(name, {}).get("per_iteration_ms", {}).get("mean", 0)


def write_report(source, destination):
    manifest = json.loads((source / "manifest.json").read_text())
    records = {}
    for case in manifest:
        if case["returncode"] != 0:
            raise ValueError(f"Incomplete benchmark {case['name']}")
        data = json.loads(Path(case["result"]).read_text())
        records[case["name"]] = data
    if len(records) != 32:
        raise ValueError(f"Expected 32 cases, received {len(records)}")
    for name, record in records.items():
        if name.endswith("-cpu"):
            assert record["initial_state_sha256"] == records[name[:-3] + "metal"]["initial_state_sha256"]

    destination.mkdir(parents=True, exist_ok=True)
    summary = {
        name: {key: value for key, value in record.items() if key not in (
            "raw_spans", "raw_kernels", "operators", "baseline_raw_ms",
        )}
        for name, record in records.items()
    }
    (destination / "performance-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (destination / "performance-operators.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "operator", "calls", "inclusive_mean_ms_per_iteration",
                         "self_mean_ms_per_iteration", "inclusive_median_ms", "inclusive_p95_ms"])
        for name, record in records.items():
            for operator, values in record["spans"].items():
                total = values["per_iteration_ms"]
                writer.writerow([name, operator, values["calls"], total["mean"],
                                 values["self_per_iteration_ms"]["mean"], total["median"], total["p95"]])
    with (destination / "performance-metal.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        fields = [*PHASES, "native_seconds", "prepare_seconds", "argument_bytes", "output_bytes",
                  "buffer_bytes", "device_allocated_bytes", "copy_in_bytes", "copy_out_bytes"]
        writer.writerow(["case", "kernel", "calls", *fields])
        for name, record in records.items():
            if record["backend"] != "metal":
                continue
            for kernel, values in record["kernels"].items():
                writer.writerow([name, kernel, values["calls"], *(values[field]["mean"] for field in fields)])
    with (destination / "performance-pytorch.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        fields = ["name", "input_shapes", "calls", "self_cpu_ms_per_iteration",
                  "inclusive_cpu_ms_per_iteration", "self_cpu_memory_bytes", "inclusive_cpu_memory_bytes"]
        writer.writerow(["case", *fields])
        for name, record in records.items():
            for values in record["operators"]:
                writer.writerow([name, *(values[field] for field in fields)])

    environment_file = source / "environment.json"
    if environment_file.exists():
        (destination / "performance-environment.json").write_text(environment_file.read_text())
    lines = [
        "# GaussianImage 算子级性能与内存报告",
        "",
        "## 测量设置",
        "",
        "- macOS " + next(iter(records.values()))["environment"]["macos"] +
        "，PyTorch " + next(iter(records.values()))["environment"]["torch"] + "，float32。设备、GPU 核数、物理内存及编译器信息见 performance-environment.json。",
        "- 输入为 Kodak kodim01（768×512）与官方 DIV2K bicubic ×2 的 0801x2（1020×678）。"
        "每个模型使用 30,000 个高斯，随机种子为 1。",
        "- 测试 Cholesky、Scale-Rotation、3DGS 的初始化分布，并加入已有 1,000 步 Cholesky 权重。"
        "3DGS 使用 3 阶球谐及上游的 L1+SSIM 损失，两种 2D 模型使用 L2 损失。",
        "- 32 个场景顺序运行，每个场景使用独立 Python 进程。PyTorch intra-op 为 2 线程，interop 为 1 线程，"
        "C++ 自定义内核采用现有串行实现。CPU 与 Metal 的每对场景验证了相同的初始权重 SHA-256。",
        "- 每个场景先执行首次调用，再恢复初始参数并预热 5 次，随后分别运行 20 次普通计时和 20 次分段计时。"
        "训练计时包含正常参数更新，各计时轮次从同一预热后状态开始，轮内连续执行 20 个训练步骤。"
        "渲染使用 eval 与 no_grad。",
        "- 整体延迟取普通计时的 median / p95。细分耗时取分段计时的每步均值，嵌套作用域用 self 耗时避免重复归因。"
        "另开 3 步 torch.profiler 采集 ATen 算子和内存事件，结果在独立 CSV 与 trace 中。",
        "",
        "普通计时和分段计时分别执行，二者的均值比在本次矩阵中为 " +
        f"{min(record['profiling_overhead_ratio'] for record in records.values()):.3f}–" +
        f"{max(record['profiling_overhead_ratio'] for record in records.values()):.3f}。"
        "该比例包含测量工具开销、运行波动及连续训练步骤的差异。"
        "主延迟表使用普通计时，细分表使用分段计时。",
        "",
        "## 端到端延迟",
        "",
    ]
    rows = []
    for name, record in records.items():
        median = record["baseline_ms"]["median"]
        rows.append([
            name, f"{median:.3f}", f"{record['baseline_ms']['p95']:.3f}",
            f"{1000 / median:.2f}",
            f"{record['memory']['rss_sampled_peak_bytes'] / MIB:.1f}",
        ])
    lines += [table(["场景", "median ms", "p95 ms", "步/秒或 FPS", "采样峰值 RSS MiB"], rows), ""]

    lines += ["## 已训练 Cholesky 的训练分段", ""]
    rows = []
    for dataset in ("kodak", "div2k"):
        for device in ("cpu", "metal"):
            record = records[f"{dataset}-cholesky-trained1000-train-{device}"]
            rows.append([dataset, device, *(
                f"{average_ms(record, stage):.3f}" for stage in STAGES
            ), f"{record['profiling_overhead_ratio']:.3f}×"])
    lines += [table(["数据", "后端", *(label + " ms" for label in STAGES.values()), "分段/普通均值"], rows), ""]

    lines += ["## 已训练 Cholesky 的原生算子", "",
              "API 总耗时包含 Python 参数处理、输出张量分配和原生调用。native 是 ctypes 调用区间，"
              "C++ 内核在这个区间内执行。GPU 是每个 Metal command buffer 的设备时间戳区间。",
              ""]
    for dataset in ("kodak", "div2k"):
        cpu = records[f"{dataset}-cholesky-trained1000-train-cpu"]
        metal = records[f"{dataset}-cholesky-trained1000-train-metal"]
        rows = []
        for kernel, values in metal["kernels"].items():
            api = kernel
            if kernel in ("raster_forward", "raster_backward"):
                api = "_" + kernel
            native_api = "native_api." + api
            rows.append([
                kernel,
                f"{average_ms(cpu, native_api):.3f}" if kernel in cpu["kernels"] else "—",
                f"{cpu['kernels'][kernel]['native_seconds']['mean'] * 1000:.3f}" if kernel in cpu["kernels"] else "—",
                f"{average_ms(metal, native_api):.3f}",
                f"{values['native_seconds']['mean'] * 1000:.3f}",
                f"{values['gpu_seconds']['mean'] * 1000:.3f}",
                f"{values['invocations']['median']:.0f}",
            ])
        lines += [f"### {dataset}", "",
                  table(["算子", "C++ API ms", "C++ native ms", "Metal API ms",
                         "Metal native ms", "GPU ms", "调用网格大小"], rows), ""]

    lines += ["## 已训练 Cholesky 的渲染分段", ""]
    rows = []
    for dataset in ("kodak", "div2k"):
        for device in ("cpu", "metal"):
            record = records[f"{dataset}-cholesky-trained1000-render-{device}"]
            for name, values in sorted(record["spans"].items(),
                                       key=lambda item: item[1]["self_per_iteration_ms"]["mean"],
                                       reverse=True)[:6]:
                own = values["self_per_iteration_ms"]["mean"]
                total = average_ms(record, "iteration")
                rows.append([dataset, device, name, f"{own:.3f}", f"{own / total * 100:.1f}%"])
    lines += [table(["数据", "后端", "互斥归因", "self ms", "占分段总耗时"], rows), ""]

    lines += ["## Metal 主机端细分", "",
              "下表将已训练 Cholesky 每训练步内的原生调用相加。GPU 区间位于提交和同步等待区间内，"
              "两列存在包含关系。统一内存上的两个复制阶段执行的是 memcpy。",
              ""]
    rows = []
    for dataset in ("kodak", "div2k"):
        record = records[f"{dataset}-cholesky-trained1000-train-metal"]
        kernels = record["kernels"].values()
        totals = {field: sum(values[field]["mean"] * values["calls"] / record["repeats"] for values in kernels)
                  for field in PHASES}
        rows.append([dataset, *(f"{totals[field] * 1000:.3f}" for field in PHASES)])
    lines += [table(["数据", *(value + " ms" for value in PHASES.values())], rows), ""]

    lines += ["## 内存占用", "",
              "RSS 通过 macOS proc_pidinfo 的 resident_size 每 2 ms 采样，采样峰值覆盖普通计时和分段计时。"
              "OS 高水位 ru_maxrss 覆盖该进程启动至分段计时结束，可能包含编译及预热。"
              "torch.profiler 在内存测量结束后运行，它自身引入的内存另记于 JSON。",
              "",
              "Metal currentAllocatedSize 为各次命令编码完成前采集的设备资源占用，表中取最大值。"
              "单调用 buffer_bytes 是该次调用分配的共享缓冲区逻辑长度总和。Apple Silicon 使用统一内存，"
              "RSS 与 Metal 资源占用应分别阅读。进程 RSS 还包括 Python、PyTorch、动态库、缓存及基准保存的状态快照。",
              ""]
    rows = []
    for dataset in ("kodak", "div2k"):
        for phase in ("train", "render"):
            for device in ("cpu", "metal"):
                record = records[f"{dataset}-cholesky-trained1000-{phase}-{device}"]
                memory = record["memory"]
                gpu = max((values.get("device_allocated_bytes", {}).get("max", 0)
                           for values in record["kernels"].values()), default=0)
                buffers = max((values.get("buffer_bytes", {}).get("max", 0)
                               for values in record["kernels"].values()), default=0)
                rows.append([
                    dataset, phase, device,
                    f"{memory['rss_before_bytes'] / MIB:.1f}",
                    f"{memory['rss_sampled_peak_bytes'] / MIB:.1f}",
                    f"{memory['unprofiled_and_instrumented_lifetime_peak_rss_bytes'] / MIB:.1f}",
                    f"{gpu / MIB:.2f}", f"{buffers / MIB:.2f}",
                    f"{memory['parameters_bytes'] / MIB:.2f}",
                    f"{memory['optimizer_state_bytes'] / MIB:.2f}",
                    f"{memory['benchmark_state_snapshot_bytes'] / MIB:.2f}",
                ])
    lines += [table(["数据", "模式", "后端", "计时前 RSS", "采样峰值 RSS", "OS 峰值 RSS",
                     "Metal 资源峰值", "单次缓冲区峰值", "参数", "优化器状态", "基准快照"], rows),
              "", "以上内存单位均为 MiB。copy_in_bytes 包括每次调用对零初始化输出缓冲区的复制。", ""]

    lines += ["## ATen 与其他 PyTorch 算子", "",
              "以下取已训练 Cholesky 每个场景中 self CPU 耗时最高的 8 个 ATen 算子。"
              "原生自定义函数还会显示在 autograd Function 的 self CPU 区间，完整记录在 CSV。"
              "内存列是 3 次采集的净分配变化，负数表示释放。预热阶段已分配的张量，其释放事件可能缺少分配大小。此列应结合 RSS 和 trace 阅读。",
              ""]
    for dataset in ("kodak", "div2k"):
        for device in ("cpu", "metal"):
            record = records[f"{dataset}-cholesky-trained1000-train-{device}"]
            grouped = {}
            for row in record["operators"]:
                if not row["name"].startswith("aten::"):
                    continue
                values = grouped.setdefault(row["name"], {
                    "self_cpu_ms_per_iteration": 0, "calls": 0, "self_cpu_memory_bytes": 0,
                })
                for key in values:
                    values[key] += row[key]
            ordered = sorted(grouped.items(), key=lambda item: item[1]["self_cpu_ms_per_iteration"], reverse=True)
            rows = [
                [name, f"{row['self_cpu_ms_per_iteration']:.3f}", row["calls"],
                 f"{row['self_cpu_memory_bytes'] / MIB:.3f}"]
                for name, row in ordered[:8]
            ]
            lines += [f"### {dataset} / {device}", "",
                      table(["算子", "self CPU ms/步", "3 步调用数", "净分配 MiB"], rows), ""]

    lines += ["## 瓶颈依据", ""]
    for dataset in ("kodak", "div2k"):
        for device in ("cpu", "metal"):
            record = records[f"{dataset}-cholesky-trained1000-train-{device}"]
            total = average_ms(record, "iteration")
            ordered = sorted(
                ((key, value["self_per_iteration_ms"]["mean"]) for key, value in record["spans"].items()),
                key=lambda item: item[1], reverse=True,
            )[:3]
            detail = "，".join(f"{name} {value:.2f} ms（{value / total * 100:.1f}%）" for name, value in ordered)
            lines.append(f"- {dataset} / {device} 最大的互斥耗时项为 {detail}。")
    lines += ["",
              "## 3DGS 的损失与反向开销",
              "",
              table(
                  ["数据", "后端", "损失函数 ms", "反向总计 ms", "反向中 PyTorch / autograd self ms", "光栅反向 native ms"],
                  [
                      [dataset, device,
                       f"{average_ms(records[f'{dataset}-3dgs-initial-train-{device}'], 'loss.total'):.3f}",
                       f"{average_ms(records[f'{dataset}-3dgs-initial-train-{device}'], 'backward.autograd'):.3f}",
                       f"{records[f'{dataset}-3dgs-initial-train-{device}']['spans']['backward.autograd']['self_per_iteration_ms']['mean']:.3f}",
                       f"{records[f'{dataset}-3dgs-initial-train-{device}']['kernels']['raster_backward']['native_seconds']['mean'] * 1000:.3f}"]
                      for dataset in ("kodak", "div2k") for device in ("cpu", "metal")
                  ],
              ),
              "",
              "## 优化优先级",
              "",
              "1. C++ 优先处理 raster_forward / raster_backward。两者当前按像素串行扫描 tile 中的高斯，"
              "内层重复计算 Gaussian 指数及梯度。可从像素并行和 tile 数据复用着手。",
              "2. Metal 2D 训练优先处理 raster_backward。当前每个像素对每个有效高斯执行多次全局梯度累加，"
              "实现使用 atomic_uint 的 CAS 循环。按 SIMD / threadgroup 归约减少原子操作是可验证的优化方向。"
              "本次测量确定了内核耗时占比，原子冲突比例仍需 GPU 硬件计数器进一步确认。",
              "3. Metal 渲染的 GPU 计算时间较短，缓冲区复制、同步与 CPU 排序已占据较大比例。"
              "持久化缓冲区、减少输出零缓冲区的主机复制、合并命令提交可以直接针对这些实测开销。",
              "4. 3DGS 需关注 CPU 端的 SSIM 卷积及其反向传播。改善自定义 Metal 内核只能降低它所占的部分耗时。",
              "5. get_tile_bin_edges 当前分配 max(交点数, tile 数)×2 的 int32 表，"
              "后续 raster 只按图像 tile ID 访问。交点数明显大于 tile 数时，缩减有效分配范围可减少常驻张量及每次上传的数据。",
              "",
              "## 数据与复跑",
              "",
              "- 全部场景、算子、CPU 内存事件分别保存在 performance-summary.json、performance-operators.csv、"
              "performance-metal.csv 和 performance-pytorch.csv。",
              "- 每次原始计时、每步分段和 Chrome trace 位于 runs/performance/full/。"
              "trace 可在 Perfetto 中载入，名称为 *.trace.json。",
              "- 本次使用训练 1,000 步后的两份现有权重做已训练场景。初始化状态的短测覆盖前 5 次预热后的连续 20 步。"
              "分布与图像内容会影响交点数量、排序及反向原子累加。",
              "- first_use_seconds 包含首次 native/shader 使用的开销。动态库磁盘缓存由各进程共享，"
              "运行顺序会影响首次编译是否命中缓存，因此该值单独保存在 JSON。",
              "",
              "```sh",
              ".venv/bin/python benchmarks/suite.py",
              ".venv/bin/python benchmarks/report.py",
              "```",
              "",
              "GPU 时间戳与资源计数的定义见 "
              "[Apple GPUStartTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime) 和 "
              "[currentAllocatedSize](https://developer.apple.com/documentation/metal/mtldevice/currentallocatedsize)。",
              ""]
    (destination / "performance.md").write_text("\n".join(lines))
    print(destination / "performance.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/performance/full"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    write_report(args.input, args.output)
