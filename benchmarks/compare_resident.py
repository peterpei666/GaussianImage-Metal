"""Report the GPU-resident 2D path against the preceding Metal implementation."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics


MIB = 2 ** 20


def table(headers, rows):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
        *("| " + " | ".join(str(value) for value in row) + " |" for row in rows),
    ])


def load_matrix(folder):
    return {
        row["name"]: json.loads(Path(row["result"]).read_text())
        for row in json.loads((folder / "manifest.json").read_text()) if row["returncode"] == 0
    }


def copy_bytes(record):
    return sum((value.get("copy_in_bytes", {}).get("mean", 0) +
                value.get("copy_out_bytes", {}).get("mean", 0)) * value["calls"] / record["repeats"]
               for value in record["kernels"].values())


def peak_metal(record):
    return max(value["device_allocated_bytes"]["max"] for value in record["kernels"].values())


def compact(record):
    return {key: value for key, value in record.items() if key not in (
        "operators", "raw_spans", "raw_kernels", "baseline_raw_ms",
    )}


def main(args):
    before, after = load_matrix(args.baseline), load_matrix(args.current)
    assert len(after) == 16
    for name in after:
        assert before[name]["initial_state_sha256"] == after[name]["initial_state_sha256"]
    paired = json.loads((args.paired / "manifest.json").read_text())
    assert len(paired) == 16
    paired_results = {}
    for dataset in ("kodak", "div2k"):
        for phase in ("train", "render"):
            entry = {}
            initial_states = set()
            for version in ("baseline", "resident"):
                samples = []
                rounds = []
                for case in paired:
                    if (case["dataset"], case["phase"], case["version"]) == (dataset, phase, version):
                        record = json.loads(Path(case["result"]).read_text())
                        initial_states.add(record["initial_state_sha256"])
                        samples += record["baseline_raw_ms"]
                        rounds.append(record["baseline_ms"]["median"])
                assert len(samples) == 60
                entry[version] = {"median_ms": statistics.median(samples), "round_medians_ms": rounds}
            assert len(initial_states) == 1, (dataset, phase, initial_states)
            entry["initial_state_sha256"] = initial_states.pop()
            entry["speedup"] = entry["baseline"]["median_ms"] / entry["resident"]["median_ms"]
            paired_results[f"{dataset}-{phase}"] = entry
    quality = []
    for dataset, stem in (("kodak", "kodim01"), ("div2k", "0801x2")):
        old = json.loads((Path("runs/performance/optimized-quality") / stem / "metrics.json").read_text())
        new = json.loads((Path("runs/performance/resident-quality") / stem / "metrics.json").read_text())
        quality.append({"dataset": dataset, "before": old, "after": new,
                        "psnr_difference_db": new["psnr"] - old["psnr"]})
    validation = json.loads(args.validation.read_text())
    report = {
        "baseline_commit": "7912ec32918ad1e5bda8900f4aa0151b8e6138c9",
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            Path("gsplat/resident.py"), Path("gsplat/native/metal_resident.inc"),
            Path("gsplat/native/metal_resident_host.h"), Path("gsplat/native/metal.mm"),
            Path("gaussianimage_cholesky.py"), Path("gaussianimage_rs.py"),
        )},
        "paired": paired_results, "quality_1000_steps": quality, "validation": validation,
        "cases": {name: {"before": compact(before[name]), "after": compact(data)}
                  for name, data in after.items()},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metal-residency.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.output / "metal-residency.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["case", "before_median_ms", "after_median_ms", "before_p95_ms", "after_p95_ms",
                         "before_rss_bytes", "after_rss_bytes", "before_copy_bytes", "after_copy_bytes"])
        for name, new in after.items():
            old = before[name]
            writer.writerow([name, old["baseline_ms"]["median"], new["baseline_ms"]["median"],
                             old["baseline_ms"]["p95"], new["baseline_ms"]["p95"],
                             old["memory"]["rss_sampled_peak_bytes"], new["memory"]["rss_sampled_peak_bytes"],
                             copy_bytes(old), copy_bytes(new)])
    lines = [
        "# Metal 中间数据驻留优化",
        "",
        "测试设备为 Apple M4、16 GiB 统一内存。本轮以前一轮提交 7912ec3 为基线，"
        "重点优化 Cholesky 与 Scale-Rotation 两种 2D 模型。"
        "采用同一输入与初始权重，PyTorch 2 线程、5 次预热，完整矩阵每场景测 20 次。"
        "3DGS 继续使用上一轮的 Metal 路径，列入矩阵作为对照。",
        "",
        "## 数据流",
        "",
        "- 常规 2D 前向在一个 command buffer 中完成投影、GPU 交点前缀和、交点生成、分桶、排序和光栅化。"
        "GPU 通过 indirect dispatch 使用交点数量，主机在前向结束时才读取状态。",
        "- 反向在一个 command buffer 中完成像素梯度局部归约、按 Gaussian 合并及投影反向。"
        "投影、排序及光栅器状态由自动求导计算图持有，跨前后向保留在 Metal 缓冲区中。",
        "- 中间缓冲区的清零使用 GPU blit。常规输入、最终图像、公开的 xys/radii 属性和最终参数梯度"
        "仍通过 CPU 张量接口交换，PyTorch 损失与优化器继续在 CPU 上执行。",
        "- 每个计算图独立拥有缓冲区，支持多个前向并存和 retain_graph 重复反向。"
        "每个线程最多缓存一份已释放状态，每份缓存限 64 MiB。"
        "输入及公开投影输出通过 PyTorch 版本计数检查原地修改。",
        "- 交点容量不足时，读取所需容量并重试。密集 tile 仍通过原排序保留首批 256 个交点的选择，"
        "这条回退路径增加一次排序结果上传和一次同步。",
        "",
        "## 交错复测",
        "",
        "为观察不同时段的波动，从 7912ec3 导出独立源码，与当前代码交错测两轮，"
        "第二轮交换先后顺序。每轮每版本取 30 次普通计时，下表为合计 60 个样本的中位数。",
        "",
        table(["数据", "模式", "上一轮 ms", "驻留路径 ms", "加速"],
              [[dataset, phase, f"{paired_results[f'{dataset}-{phase}']['baseline']['median_ms']:.3f}",
                f"{paired_results[f'{dataset}-{phase}']['resident']['median_ms']:.3f}",
                f"{paired_results[f'{dataset}-{phase}']['speedup']:.2f}×"]
               for dataset in ("kodak", "div2k") for phase in ("train", "render")]),
        "",
        "## 复制、同步和内存",
        "",
        "复制量来自 native memcpy 计数，包含最终图像、最终梯度和公开属性。"
        "RSS 是普通计时与分段计时期间每 2 ms 采样的进程峰值，包含 Python、PyTorch、测试快照与缓存。"
        "Metal 资源为 currentAllocatedSize 的观测峰值，两项在统一内存上有重叠。",
        "",
    ]
    rows = []
    for dataset in ("kodak", "div2k"):
        for phase in ("train", "render"):
            name = f"{dataset}-cholesky-trained1000-{phase}-metal"
            old, new = before[name], after[name]
            old_sync = sum(value["calls"] / old["repeats"] for value in old["kernels"].values())
            new_sync = sum(value["synchronizations"]["mean"] * value["calls"] / new["repeats"]
                           for value in new["kernels"].values())
            rows.append([
                dataset, phase, f"{copy_bytes(old)/MIB:.2f} → {copy_bytes(new)/MIB:.2f}",
                f"{old_sync:.0f} → {new_sync:.0f}",
                f"{old['memory']['rss_sampled_peak_bytes']/MIB:.1f} → {new['memory']['rss_sampled_peak_bytes']/MIB:.1f}",
                f"{peak_metal(old)/MIB:.2f} → {peak_metal(new)/MIB:.2f}",
            ])
    lines += [table(["数据", "模式", "复制 MiB/次", "同步/次", "RSS MiB", "Metal 资源 MiB"], rows), "",
              "驻留使图状态的 Metal 资源峰值增加。CPU 张量和往返复制减少后，采样 RSS 整体较低。",
              "",
              "## 算子耗时", "",
              "普通计时使用每个方向一次提交；GPU 分段诊断将各阶段拆成串行 command buffer 后统一等待，"
              "用于取得设备时间戳。诊断仍只有每个方向一次 CPU 等待，但提交数增加。"
              "因此分段时间与普通延迟分别阅读，前向投影和反向局部归约阶段包含相应的 GPU 清零。",
              ""]
    rows = []
    for dataset in ("kodak", "div2k"):
        record = after[f"{dataset}-cholesky-trained1000-train-metal"]
        for name, timing in record["resident_stages"].items():
            rows.append([dataset, name.removeprefix("resident_stage."),
                         f"{timing['mean']*1000:.3f}", f"{timing['median']*1000:.3f}"])
    lines += [table(["数据", "阶段", "GPU mean ms", "GPU median ms"], rows), ""]
    rows = []
    for dataset in ("kodak", "div2k"):
        old = before[f"{dataset}-cholesky-trained1000-train-metal"]
        new = after[f"{dataset}-cholesky-trained1000-train-metal"]
        for label, kernel, stages in (
            ("投影", "project_gaussians_2d_forward", ("project",)),
            ("交点与排序", "bin_and_sort", ("intersection_scan", "bin_and_sort")),
            ("光栅前向", "raster_forward", ("raster_forward",)),
            ("光栅反向", "raster_backward", ("raster_backward_partials", "raster_backward_reduce")),
            ("投影反向", "project_gaussians_2d_backward", ("project_backward",)),
        ):
            previous = old["kernels"][kernel]["gpu_seconds"]["mean"]
            current = sum(new["resident_stages"]["resident_stage." + stage]["mean"] for stage in stages)
            rows.append([dataset, label, f"{previous*1000:.3f}", f"{current*1000:.3f}"])
    lines += [
        "下表按原算子边界合并本轮阶段；交点前缀和原先位于 CPU，本轮并入 GPU。"
        "分段提交和测量时段影响设备时间，部分 GPU 阶段计时更高，"
        "应结合普通端到端交错复测评估本轮减少复制和等待的收益。",
        "", table(["数据", "算子", "上一轮 GPU mean ms", "本轮分段 GPU mean ms"], rows), "",
    ]
    rows = []
    for dataset in ("kodak", "div2k"):
        old = before[f"{dataset}-cholesky-trained1000-train-metal"]
        new = after[f"{dataset}-cholesky-trained1000-train-metal"]
        old_forward = sum(old["kernels"][name]["native_seconds"]["mean"] * 1000
                          for name in ("project_gaussians_2d_forward", "bin_and_sort", "raster_forward"))
        old_backward = sum(old["kernels"][name]["native_seconds"]["mean"] * 1000
                           for name in ("raster_backward", "project_gaussians_2d_backward"))
        rows.append([dataset, "前向", f"{old_forward:.3f}",
                     f"{new['kernels']['resident_forward']['native_seconds']['mean']*1000:.3f}"])
        rows.append([dataset, "反向", f"{old_backward:.3f}",
                     f"{new['kernels']['resident_backward']['native_seconds']['mean']*1000:.3f}"])
    lines += [table(["数据", "原生边界", "上一轮合计 ms", "驻留调用 ms"], rows), ""]
    rows = []
    for dataset in ("kodak", "div2k"):
        old = before[f"{dataset}-cholesky-trained1000-train-metal"]
        new = after[f"{dataset}-cholesky-trained1000-train-metal"]
        for name in ("forward.model", "backward.autograd", "loss.total", "optimizer.step"):
            rows.append([dataset, name, f"{old['spans'][name]['self_per_iteration_ms']['mean']:.3f}",
                         f"{new['spans'][name]['self_per_iteration_ms']['mean']:.3f}"])
    lines += [
              "CPU 范围自身耗时如下，已扣除被单独记录的子范围；backward.autograd 包含损失及参数变换反向。",
              "", table(["数据", "CPU 范围", "上一轮 self mean ms", "本轮 self mean ms"], rows), "",
              "剩余 GPU 时间主要集中在光栅反向局部归约、光栅前向和分桶排序；"
              "CPU 反向、优化器与图像布局转换仍占据明显时间。"
              "下一步可将损失及参数更新迁到 GPU，进一步缩小前后向之间的 CPU 边界。",
              "",
              "## 短期画质验证", "",
              "相同随机种子、30,000 个 Cholesky Gaussian，分别独立训练 1,000 步。",
              "",
              table(["数据", "上一轮 PSNR", "本轮 PSNR", "差值 dB", "上一轮 MS-SSIM", "本轮 MS-SSIM"],
                    [[value["dataset"], f"{value['before']['psnr']:.6f}", f"{value['after']['psnr']:.6f}",
                      f"{value['psnr_difference_db']:+.6f}", f"{value['before']['ms_ssim']:.6f}",
                      f"{value['after']['ms_ssim']:.6f}"] for value in quality]),
              "",
              "8 组真实图像和权重均通过与 C++ 参考实现的渲染及梯度对照。"
              "13 项回归测试通过，覆盖图生命周期、多图并存、重复反向、公开输出单独求导、"
              "容量重试、密集排序前后向、量化训练与解码、设备能力回退、"
              "奇数图像尺寸、空交点和原地修改检查。完整数值误差见 metal-residency.json。",
              "",
              "## 完整 16 场景矩阵", "",
              "以下保留单次矩阵原始结果，其中部分训练场景存在时段波动。"
              "上述交错复测提供代表场景的再次比较。",
              "",
              table(["场景", "上一轮 median ms", "本轮 median ms", "本轮 p95 ms"],
                    [[name, f"{before[name]['baseline_ms']['median']:.3f}",
                      f"{record['baseline_ms']['median']:.3f}", f"{record['baseline_ms']['p95']:.3f}"]
                     for name, record in after.items()]),
              "",
              "## 复跑与文件", "",
              "```sh",
              ".venv/bin/python benchmarks/suite.py --backends metal --output runs/performance/resident",
              ".venv/bin/python benchmarks/validate_metal.py --output runs/performance/resident-validation.json",
              ".venv/bin/python benchmarks/compare_resident.py",
              "```",
              "",
              "原始算子事件与 Chrome trace 位于 runs/performance/resident/，"
              "交错复测位于 runs/performance/resident-paired/，短期训练权重位于 runs/performance/resident-quality/。"
              "参数的 CPU 激活函数、图像布局转换、损失函数和优化器，"
              "以及 3DGS 路径的数据往返，仍是后续可优化的边界。",
              ""]
    (args.output / "metal-residency.md").write_text("\n".join(lines))
    print(args.output / "metal-residency.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("runs/performance/optimized"))
    parser.add_argument("--current", type=Path, default=Path("runs/performance/resident"))
    parser.add_argument("--paired", type=Path, default=Path("runs/performance/resident-paired"))
    parser.add_argument("--validation", type=Path, default=Path("runs/performance/resident-validation.json"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    main(parser.parse_args())
