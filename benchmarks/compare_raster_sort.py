"""Report the FP32-only Metal raster backward and sorting changes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

from compare_training import distribution, table


MIB = 2**20


def main(args):
    manifest = json.loads((args.runs/"manifest.json").read_text())
    assert len(manifest["benchmarks"]) == 24 and len(manifest["quality"]) == 16
    grouped = {}
    for case in manifest["benchmarks"]:
        record = json.loads(Path(case["result"]).read_text())
        key = f"{case['dataset']}-{case['model']}-{case['state']}"
        grouped.setdefault(key, {}).setdefault(case["version"], []).append(record)
    cases = {}
    for key, versions in grouped.items():
        assert len({r['initial_state_sha256'] for rows in versions.values() for r in rows}) == 1
        cases[key] = {}
        for version, rows in versions.items():
            samples = [v for row in rows for v in row["baseline_raw_ms"]]
            assert len(samples) == 60
            stages = {}
            for row in rows:
                for event in row["raw_kernels"]:
                    if event.get("stage_only"):
                        stages.setdefault(event["name"].removeprefix("resident_stage."), []).append(event["gpu_seconds"]*1000)
            kernels = [r["kernels"]["training_step"] for r in rows]
            assert all(k["copy_in_bytes"]["max"] == 0 and k["copy_out_bytes"]["max"] == 52 for k in kernels)
            assert all(k["synchronizations"]["max"] == 1 and k["capacity_retries"]["max"] == 0 for k in kernels)
            cases[key][version] = dict(
                initial_state_sha256=rows[0]["initial_state_sha256"], latency_ms=distribution(samples),
                round_medians_ms=[r["baseline_ms"]["median"] for r in rows],
                rss_peak_bytes=max(r["memory"]["rss_sampled_peak_bytes"] for r in rows),
                metal_peak_bytes=max(k["device_allocated_bytes"]["max"] for k in kernels),
                copy_bytes_per_step=52, synchronizations_per_step=1,
                stages_gpu_ms={name: distribution(values) for name, values in stages.items()},
            )
    quality = {}
    for case in manifest["quality"]:
        key = f"{case['dataset']}-{case['model']}"
        quality.setdefault(key, {}).setdefault(case["version"], []).append(
            json.loads((Path(case["output"])/"metrics.json").read_text()))
    qstats = {key: {version: dict(psnr=distribution([r['psnr'] for r in rows]),
                                 ms_ssim=distribution([r['ms_ssim'] for r in rows]), runs=rows)
                    for version, rows in versions.items()} for key, versions in quality.items()}
    validation = json.loads(args.validation.read_text())
    direct = json.loads(args.direct.read_text())
    assert len(validation) == 12 and len(direct) == 6
    assert all(e['bitwise_equal'] for r in direct for k, e in r['errors'].items() if not k.startswith('snapshot.'))
    sources = [Path(p) for p in ("gsplat/backend.py", "gsplat/resident.py", "gsplat/native/metal_2d.inc",
                                "gsplat/native/metal_raster.inc", "gsplat/native/metal_resident_host.h")]
    result = dict(baseline_commit="60bf689", hardware="Apple M4, 16 GiB unified memory", precision="fp32",
                  cases=cases, quality_1000_steps=qstats, direct_gpu_validation=direct, cpu_validation=validation,
                  source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"metal-raster-sort.json").write_text(json.dumps(result, indent=2)+"\n")
    with (args.output/"metal-raster-sort.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["case", "version", "median_ms", "sort_gpu_mean_ms", "backward_partials_gpu_mean_ms",
                         "rss_peak_mib", "metal_peak_mib"])
        for key, versions in cases.items():
            for version, r in versions.items():
                writer.writerow([key, version, r['latency_ms']['median'], r['stages_gpu_ms']['bin_and_sort']['mean'],
                                 r['stages_gpu_ms']['raster_backward_partials']['mean'],
                                 r['rss_peak_bytes']/MIB, r['metal_peak_bytes']/MIB])
    rows = []
    for key, versions in cases.items():
        old, new = versions['baseline']['latency_ms']['median'], versions['optimized']['latency_ms']['median']
        rows.append([key, f"{old:.3f}", f"{new:.3f}", f"{old/new:.3f}×"])
    lines = [
        "# Metal FP32 光栅反向与排序优化", "",
        "基线为完整 GPU 训练提交 60bf689。本轮训练、测速和画质验证均使用 FP32，未改变公式、alpha 门槛、"
        "首批 256 交点规则和密集 tile 的兼容排序。测试设备 Apple M4、16 GiB 统一内存。", "",
        "## 实现", "",
        "1. 2D 投影深度恒为零，排序改为只处理 Gaussian ID。按 Gaussian 直接计数、SIMD 前缀和、直接 scatter，"
        "省去常规路径中 64 位深度键及未排序 ID 数组的写入/读取。密集 tile 才物化原始键与 ID，"
        "保留原 torch.sort 的输入顺序和首批交点选择。一般深度的 3DGS 排序路径未改动。",
        "2. 每个 SIMD group 排一个 tile，按交点数选用每 lane 1/2/4/8 个 ID 寄存器。"
        "组内用 simd_shuffle_xor，跨寄存器交换在本线程完成。四个 tile 共用 128 线程的 threadgroup，"
        "没有 tile 排序的 threadgroup 暂存和逐级 threadgroup barrier。",
        "3. GPU 将每个 Gaussian 的中心、conic、颜色及 opacity 打包到每个 48 字节、按 16 字节对齐的记录，"
        "由两次 float4 读取与一次 opacity 标量读取替代四条分散数组流，前向与反向共用。"
        "保留原 FP32 计算与累加顺序，不使用会重新结合运算的 dot 或 fast math。",
        "   2D 求和前向专用为原有的最多 256 交点单批次，去掉未使用的 alpha 混合控制流及该单批次末尾的多余同步。",
        "4. 反向保留 tile 级的图像梯度暂存及逐像素条件跳过，横坐标差和部分 conic 乘积提升到像素行循环外复用，"
        "固定八行循环展开。精确为零的 RGB 输入梯度折入 final-index 掩码，跳过后续无贡献算术。",
        "5. 在原 alpha 规则下，0≤opacity≤1 且 sigma>6 时有 opacity·exp(-sigma)<1/255，"
        "可以在 exp 前严格判定该像素不贡献。6 是保守界限，原 exp/alpha 判断仍处理边界区间，"
        "没有用新半径或近似函数替换原来的支持范围。opacity>1 等情况走原判断，测试覆盖到 1000。", "",
        "### Apple GPU 与统一内存的取舍", "",
        "常规训练仍为一条 command buffer、一次 CPU 等待、52 字节状态/损失回读。"
        "参数打包是 GPU 内部的顺序读写；它增加一份小缓冲区，以减少两个光栅阶段对多条离散数据流的重复访问。"
        "没有加入 CPU 排序或每阶段 CPU 同步。", "",
        "排序交点载荷的逻辑读写从约 68 字节/交点降到 12 字节/交点；该估算仅计键/ID 的生成、"
        "scatter 和排序读写，不含参数读取、原子计数和缓存行放大，不是物理 DRAM 带宽计数。", "",
        "曾试验将每 lane 的八个像素常驻寄存器并做 float4 像素计算，分别用每 tile 一个和四个 SIMD group。"
        "本机初测反向约 0.77–0.79 ms，原路径约 0.65 ms，未采用。该写法跨 Gaussian 保留约 40 个像素数据标量，"
        "且宽向量会对原本可被 alpha 条件跳过的像素执行更多 Jacobian 算术。最终保留有收益的参数向量读取与条件计算。", "",
        "[Apple 的 Metal 优化说明](https://developer.apple.com/videos/play/tech-talks/10580/)"
        "讨论了寄存器、threadgroup 内存与占用率之间的关系；"
        "[Apple MSL 规范](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)"
        "提供 SIMD shuffle 与前缀和语义。上述方案选择以本机实测为依据，没有把 CUDA 的暂存方式直接视为 Metal 的最优方案。", "",
        "## 端到端训练", "",
        "同一图像、模型权重与随机种子，每场景 30,000 点，PyTorch 2 线程，预热 5 次。"
        "两轮交换新旧版本先后顺序，每轮每版本测 30 次，表中为 60 个普通单 command buffer 样本的中位数。", "",
        table(["场景", "基线 ms/步", "本轮 ms/步", "加速"], rows), "",
        "## GPU 算子耗时", "",
        "下表是分段诊断的设备时间均值。普通路径整步一次提交；诊断按阶段拆分 command buffer 后统一等待，"
        "新排序还细分为四段。分段耗时用于定位，不能直接相加当作上表的普通训练延迟。", "",
    ]
    rows = []
    stage_order = ("parameter_transform", "project", "intersection_scan", "parameter_pack", "bin_and_sort",
                   "raster_forward", "mse_gradient", "mse_reduce", "raster_backward_partials",
                   "raster_backward_reduce", "project_backward", "parameter_backward", "adan_update")
    for dataset in ('kodak', 'div2k'):
        versions = cases[f'{dataset}-cholesky-trained1000']
        for name in stage_order:
            old = versions['baseline']['stages_gpu_ms'].get(name)
            new = versions['optimized']['stages_gpu_ms'][name]
            rows.append([dataset, name, f"{old['mean']:.4f}" if old else '—', f"{new['mean']:.4f}"])
    lines += [table(["数据", "阶段", "基线 GPU ms", "本轮 GPU ms"], rows), ""]
    rows = []
    for dataset in ('kodak', 'div2k'):
        stages = cases[f'{dataset}-cholesky-trained1000']['optimized']['stages_gpu_ms']
        for name in ('bin2d_count', 'bin2d_prefix', 'bin2d_scatter', 'bin2d_simd_sort'):
            rows.append([dataset, name, f"{stages[name]['mean']:.4f}", f"{stages[name]['median']:.4f}"])
    lines += ["排序细分如下；bin_and_sort 是这四段的合计，统计时不重复求和。", "",
              table(["数据", "排序阶段", "GPU mean ms", "GPU median ms"], rows), "",
              "## 内存与同步", "",
              "取两轮进程峰值的较大者。RSS 每 2 ms 采样，包含 Python、PyTorch、CPU 镜像与测试快照，"
              "排除后续 torch.profiler。Metal 资源是 currentAllocatedSize 的观测峰值；统一内存上的两项重叠，不能相加。", ""]
    rows = []
    for dataset in ('kodak', 'div2k'):
        versions = cases[f'{dataset}-cholesky-trained1000']
        for version in ('baseline', 'optimized'):
            r = versions[version]
            rows.append([dataset, version, f"{r['rss_peak_bytes']/MIB:.2f}", f"{r['metal_peak_bytes']/MIB:.2f}", '52 B', '1'])
    lines += [table(["数据", "版本", "RSS MiB", "Metal MiB", "复制/步", "等待/步"], rows), "",
              "删除 64 位 sorted-key 缓冲区，增加 48 字节/Gaussian 参数缓存，本次 30,000 点的 Metal 资源净增约 0.45 MiB。"
              "新缓存仅存放 FP32 原值，没有压缩或低精度量化。", "",
              "## 1,000 步画质", "",
              "每次从 seed=1 独立训练恰好 1,000 步；Cholesky 每版本三次，RS 每版本一次。"
              "最后统一用 FP32 渲染器计算指标。", ""]
    rows = []
    for key, versions in qstats.items():
        a, b = versions['baseline'], versions['optimized']
        rows.append([key, a['psnr']['count'], f"{a['psnr']['mean']:.6f}", f"{b['psnr']['mean']:.6f}",
                     f"{b['psnr']['mean']-a['psnr']['mean']:+.6f}", f"{a['ms_ssim']['mean']:.6f}", f"{b['ms_ssim']['mean']:.6f}"])
    lines += [table(["数据/模型", "次数", "基线平均 PSNR", "本轮平均 PSNR", "差值 dB", "基线 MS-SSIM", "本轮 MS-SSIM"], rows), "",
              "完整重复运行范围及指标见 JSON。末级 Gaussian 梯度按原有原子链表顺序相加，调度变化仍会产生微小舍入差异，"
              "训练轨迹未要求逐位相同。", "",
              "## 数值验证", "",
              "18 项回归测试通过，包括 1/2/31/32/33/63/64/65/127/128/129/255/256/257 个交点，"
              "稀疏 tile、密集回退、容量重试、奇数尺寸、clamp、零梯度及不同 opacity 的前后向。"
              "另完成 12 组 C++/PyTorch 分层对照（含原有 BF16 兼容性回归，性能与短训全部 FP32）。", "",
              "从 60bf689 直接捕获六组真实图像/权重的 GPU 状态，与本轮逐位比较。"
              "激活和投影、排序 ID/bins、前向像素、MSE 图像梯度、final index 以及每个 Gaussian/tile 的九个局部梯度均逐位相同。"
              "最终梯度的差异来自原末级归约的并行累加顺序，记录如下。", ""]
    lines += [table(["场景", "前向/局部缓冲区逐位一致", "最终梯度 max abs", "最终梯度相对 L2"],
                    [[r['name'], '是', f"{r['errors']['snapshot.gradients']['max_abs']:.3g}",
                      f"{r['errors']['snapshot.gradients']['relative_l2']:.3g}"] for r in direct]), "",
              "## 复跑", "", "```sh",
              "GI_TEST_METAL=1 .venv/bin/python -m unittest discover -s tests",
              ".venv/bin/python benchmarks/validate_training.py --output runs/performance/raster-sort-validation.json",
              ".venv/bin/python benchmarks/validate_raster_sort.py --source-root /path/to/60bf689-source \\",
              "  --capture runs/performance/raster-sort-reference",
              ".venv/bin/python benchmarks/validate_raster_sort.py --reference runs/performance/raster-sort-reference",
              ".venv/bin/python benchmarks/raster_sort_suite.py --baseline-root /path/to/60bf689-source",
              ".venv/bin/python benchmarks/compare_raster_sort.py", "```", "",
              "原始时间戳、JSON、Chrome trace、1,000 步权重与重建 PNG 位于 runs/performance/raster-sort/；"
              "直接逐位对照的基线张量位于 runs/performance/raster-sort-reference/。", ""]
    (args.output/"metal-raster-sort.md").write_text("\n".join(lines))
    print(args.output/"metal-raster-sort.md")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('runs/performance/raster-sort'))
    parser.add_argument('--validation', type=Path, default=Path('runs/performance/raster-sort-validation.json'))
    parser.add_argument('--direct', type=Path, default=Path('runs/performance/raster-sort-direct-validation.json'))
    parser.add_argument('--output', type=Path, default=Path('reports'))
    main(parser.parse_args())
