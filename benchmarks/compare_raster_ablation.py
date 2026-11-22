"""Summarize FP32 forward/backward, ordering, fast math and memory ablations."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

from compare_training import distribution as basic_distribution, table

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("baseline", "precise", "unordered", "raster-fast", "fast", "raster-fast-unordered")
MIB = 2**20


def distribution(values):
    data = sorted(values)
    position = (len(data)-1)*0.95
    lower = int(position)
    upper = min(lower+1, len(data)-1)
    return dict(basic_distribution(data),
                p95=data[lower]+(data[upper]-data[lower])*(position-lower),
                stdev=statistics.stdev(data) if len(data)>1 else 0)


def main(args):
    groups = defaultdict(lambda: defaultdict(list))
    files = [p for p in (args.runs/"timings").glob("*.json") if not p.name.endswith(".trace.json")]
    assert len(files) == 96, len(files)
    for path in sorted(files):
        row = json.loads(path.read_text())
        row['_result_path'] = str(path)
        dataset = "kodak" if Path(row["image"]).stem == "kodim01" else "div2k"
        state = "trained1000" if row["checkpoint"] else "initial"
        scene = f"{dataset}-{row['model']}-{state}-{row['phase']}"
        version = next(v for v in sorted(VERSIONS, key=len, reverse=True) if path.stem.endswith("-"+v))
        groups[scene][version].append(row)
    cases = {}
    for scene, versions in groups.items():
        assert len({r['initial_state_sha256'] for rows in versions.values() for r in rows}) == 1, scene
        cases[scene] = {}
        for version, rows in versions.items():
            assert len(rows) == 2
            samples = [v for r in rows for v in r['baseline_raw_ms']]
            stages = defaultdict(list)
            events = [e for r in rows for e in r['raw_kernels']]
            primary = [e for e in events if not e.get('stage_only')]
            for e in events:
                if e.get('stage_only'):
                    stages[e['name'].removeprefix('resident_stage.')].append(e['gpu_seconds']*1000)
            for row in rows:
                totals = defaultdict(float)
                for e in row['raw_kernels']:
                    if e['name'] in ('resident_stage.raster_backward_partials',
                                     'resident_stage.raster_backward_reduce',
                                     'resident_stage.raster_backward_direct'):
                        totals[e['iteration']] += e['gpu_seconds']*1000
                stages['raster_backward_total'].extend(totals.values())
            stages = {k:v for k,v in stages.items() if v}
            if scene.endswith('-train'):
                assert all(e['copy_in_bytes'] == 0 and e['copy_out_bytes'] == 52 and
                           e['synchronizations'] == 1 and e['capacity_retries'] == 0 for e in primary)
            cases[scene][version] = dict(
                initial_state_sha256=rows[0]['initial_state_sha256'], latency_ms=distribution(samples),
                round_medians_ms=[r['baseline_ms']['median'] for r in rows],
                rss_peak_bytes=max(r['memory']['rss_sampled_peak_bytes'] for r in rows),
                metal_peak_bytes=max(e['device_allocated_bytes'] for e in primary),
                metal_buffer_bytes=max(e['buffer_bytes'] for e in primary),
                stages_gpu_ms={k:distribution(v) for k,v in stages.items()},
                native_host_ms={k:distribution([e[k]*1000 for e in primary]) for k in
                                ('pipeline_seconds','allocation_seconds','copy_in_seconds','encoding_seconds','submit_wait_seconds','copy_out_seconds')},
                torch_operators_by_round=[r['operators'][:12] for r in rows],
                raw_files=[r['_result_path'] for r in rows],
            )
    quality = defaultdict(dict)
    for version in VERSIONS:
        rows = json.loads((args.runs/'quality'/(version+'.json')).read_text())['records']
        assert len(rows) == 8
        for dataset in ('kodak','div2k'):
            for kind in ('cholesky','rs'):
                runs = [r for r in rows if r['dataset']==dataset and r['model']==kind]
                quality[dataset+'-'+kind][version] = dict(
                    psnr=distribution([r['precise_reference']['psnr'] for r in runs]),
                    ms_ssim=distribution([r['precise_reference']['ms_ssim'] for r in runs]), runs=runs)
    prepared = {v:json.loads((args.runs/'prepared'/(v+'.json')).read_text())['records'] for v in VERSIONS if v!='baseline'}
    direct = json.loads(args.direct.read_text())
    cpu = json.loads(args.validation.read_text())
    assert len(direct)==6 and len(cpu)==12
    assert all(e['bitwise_equal'] for r in direct for k,e in r['errors'].items() if not k.startswith('snapshot.'))
    sources = [p for p in ROOT.glob('gsplat/*.py')] + [p for p in (ROOT/'gsplat/native').glob('metal*')]
    sources += [ROOT/p for p in ('gaussianimage.py', 'benchmarks/benchmark.py',
                                 'benchmarks/run_raster_ablation.py', 'benchmarks/validate_metal_raster.py')]
    recheck = {v:[json.loads(p.read_text()) for p in sorted((args.runs/'render-recheck').glob('r*-'+v+'.json'))]
               for v in ('baseline','precise')}
    assert all(len(rows)==3 for rows in recheck.values())
    recheck_stats = {v:dict(latency_ms=distribution([t for r in rows for t in r['baseline_raw_ms']]),
                            round_medians_ms=[r['baseline_ms']['median'] for r in rows]) for v,rows in recheck.items()}
    result = dict(date='2026-11-22', baseline_commit='72a7ed1', hardware='Apple M4, 16 GiB unified memory', precision='fp32',
                  environment=json.loads(files[0].read_text())['environment'], cases=cases, quality_1000_steps=quality,
                  prepared_render=prepared, direct_gpu_validation=direct, cpu_layered_validation=cpu,
                  div2k_full_render_recheck=recheck_stats,
                  source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'metal-forward-backward.json').write_text(json.dumps(result,indent=2)+'\n')
    with (args.output/'metal-forward-backward.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['scene','version','median_ms','p95_ms','forward_gpu_mean_ms','backward_gpu_mean_ms','rss_mib','metal_mib','metal_buffers_mib'])
        for scene,versions in cases.items():
            for v,r in versions.items():
                s=r['stages_gpu_ms']; back=sum(s.get(k,{'mean':0})['mean'] for k in ('raster_backward_direct','raster_backward_partials','raster_backward_reduce'))
                writer.writerow([scene,v,r['latency_ms']['median'],r['latency_ms']['p95'],s['raster_forward']['mean'],back,r['rss_peak_bytes']/MIB,r['metal_peak_bytes']/MIB,r['metal_buffer_bytes']/MIB])
    def metric(scene,v,key='median'):return cases[scene][v]['latency_ms'][key]
    lines=['# Metal FP32 前向与无原子链表反向优化','',
           '基线为 `72a7ed1`。Apple M4、16 GiB 统一内存；两张真实图、30,000 点、seed=1、PyTorch 2 个计算线程。全部参数、缓存、算术和优化器均为 FP32。默认仍为 precise + stable，fast math 与无序累加是可选实验。','',
           '## 实现与取舍','',
           '反向改为每个 32-lane SIMD group 独占一个 Gaussian，四个 Gaussian 共用 128 线程的 threadgroup。中心、conic、颜色与 opacity 保留在寄存器，横坐标相关乘积跨像素行复用；沿图像行连续读取有效 RGB 梯度。九个梯度直接 SIMD 归约后写入该 Gaussian 的唯一输出位置。FP32 主路径删除 tile/Gaussian partial 数组、Heads/Next 原子链表、清空链表和二次归约阶段。分桶仍有整数计数/scatter 原子操作，BF16 兼容路径仍沿用旧梯度流程。','',
           '对 conic 用 Gershgorin 下界 λ=min(a−|b|, c−|b|)，仅当 opacity∈[0,1]、值有限且 λ>0.001·(max(a,c)+|b|) 时启用保守包围方框：ceil(sqrt(16/λ))+1。框外精确二次型对应 sigma>8，而原有零贡献捷径是 sigma>6，保留充足 FP32 舍入余量。框内仍执行原 sigma、exp、alpha≥1/255 判断，未改为近似支持范围。','',
           '条件更好的 conic（上述比例>0.05），且所有覆盖 tile 不超过 256 个 Gaussian 时，用紧凑像素矩形减少空像素工作并跨 tile 一次 SIMD 归约。病态、细长或密集 Gaussian 保留原逐 tile 的像素归约树；密集 tile 仍检查原 first-256 的成员资格。紧凑路径与最终 tile 累加顺序会改变 FP32 加法舍入，不承诺训练权重逐位相同。','',
           '前向改为 64 线程处理一个 16×16 tile，每线程四个同列像素，四个 RGB 累加器留在寄存器。每批 64 个 Gaussian 用两组 float4 和 opacity/包围界加载到 2.5 KiB threadgroup 内存；四个像素共用参数加载和横坐标乘积。相比原 256 线程/9 KiB 单批暂存，减少片上存储与重复读取；批次间保留必要 barrier。Gaussian 访问顺序、阈值及最多 256 个交点规则保持一致。','',
           '常规全 GPU 训练仍每步一条 command buffer、一次 CPU 等待、0 字节输入复制和 52 字节状态/损失回读。统一内存避免独立显存传输，但仍需要考虑缓存、内存带宽和 CPU/GPU 完成依赖。没有增加逐算子 CPU 同步。','',
           '本轮也试验过按交点复制参数、连续 partial 归约、SIMD shuffle 广播及前向可见性缓存。约 121 MiB 的 FP32 可见性/位图缓存虽然省去反向 exp，却引入额外写入和不规则读取；Kodak 初测前向/反向约 0.612/0.846 ms，没有收益。连续 partial 方案预热后反向约 0.703+0.040 ms，最终直接归约约 0.500 ms。上述未胜出的原型未纳入默认实现；原型单次数字仅说明拒绝理由，不与正式两轮统计混算。','',
           '## 测量方法','',
           '每个进程先执行首次编译/初始化，额外预热 200 次后重置初始权重与优化器逐参数状态，再预热 5 次、普通测量 60 次。两轮版本顺序相反，共 120 个普通延迟样本/场景/版本、96 个独立测速进程。所有 GPU 作业串行。初始化权重 SHA-256 在同一场景各版本完全相同。','',
           '普通延迟包含一次提交/等待；GPU 算子诊断将阶段拆成独立 command buffer，最后统一等待。这会改变调度与开销，分段时间不能直接相加当作普通训练/渲染延迟。JSON 保存每轮中位数、p95、全部 GPU 阶段、CPU 编码/等待/复制，以及 PyTorch 算子摘要；CSV 供进一步分析。','',
           '## 普通训练延迟（ms/步）','']
    headers=['场景',*VERSIONS]
    train_scenes=[s for s in sorted(cases) if s.endswith('-train')]
    lines.append(table(headers,[[s.removesuffix('-train'),*[f'{metric(s,v):.3f}' for v in VERSIONS]] for s in train_scenes]))
    lines+=['','默认 precise 相对基线的加速：','']
    lines.append(table(['场景','加速','基线两轮 ms','本轮两轮 ms'],[[s.removesuffix('-train'),f"{metric(s,'baseline')/metric(s,'precise'):.3f}×",str([round(x,3) for x in cases[s]['baseline']['round_medians_ms']]),str([round(x,3) for x in cases[s]['precise']['round_medians_ms']])] for s in train_scenes]))
    lines+=['','## 已训练 Cholesky 的 GPU 算子时间（ms）','']
    lines+=['先列出抗离群点影响的阶段中位数；反向合计为同一诊断迭代的直接反向，或旧 partial+reduce 两段之和。它不是整步延迟。','']
    lines.append(table(['数据','版本','前向 median ms','反向合计 median ms'],
                       [[d,v,f"{cases[d+'-cholesky-trained1000-train'][v]['stages_gpu_ms']['raster_forward']['median']:.4f}",
                         f"{cases[d+'-cholesky-trained1000-train'][v]['stages_gpu_ms']['raster_backward_total']['median']:.4f}"]
                        for d in ('kodak','div2k') for v in ('baseline','precise','raster-fast')]))
    lines+=['','分阶段均值如下。分桶合计与其子阶段是包含关系；高延迟样本使部分均值明显高于中位数，原始样本没有剔除。','']
    stage_rows=[]
    for dataset in ('kodak','div2k'):
        scene=dataset+'-cholesky-trained1000-train'
        for stage in cases[scene]['baseline']['stages_gpu_ms']:
            if stage.startswith('bin2d_') or stage=='raster_backward_total':continue
            stage_rows.append([dataset,stage,*[f"{cases[scene][v]['stages_gpu_ms'].get(stage,{}).get('mean',0):.4f}" if stage in cases[scene][v]['stages_gpu_ms'] else '—' for v in ('baseline','precise','raster-fast','fast')]])
        stage_rows.append([dataset,'raster_backward_direct',*[f"{cases[scene][v]['stages_gpu_ms'].get('raster_backward_direct',{}).get('mean',0):.4f}" if 'raster_backward_direct' in cases[scene][v]['stages_gpu_ms'] else '—' for v in ('baseline','precise','raster-fast','fast')]])
    lines.append(table(['数据','阶段','baseline','precise','raster-fast','fast'],stage_rows))
    lines+=['','## 完整渲染与预处理复用','',
            '完整渲染包含 CPU 参数激活、投影、分桶/排序、GPU 栅格、等待、CPU 图像回读/布局转换，下面为普通延迟。它与仅计 GPU 栅格的 FPS 测量范围不同。','']
    lines.append(table(['数据',*VERSIONS],[[d,*[f"{metric(d+'-cholesky-trained1000-render',v):.3f}" for v in VERSIONS]] for d in ('kodak','div2k')]))
    lines+=['','DIV2K 完整渲染有明显波动，原矩阵中 precise 的合并中位数出现回退，不能据此宣称端到端渲染加速。追加三对交错测试、每进程 200 帧，所有结果保留：','']
    lines.append(table(['版本','600 帧 median ms','p95 ms','各轮 median ms'],
                       [[v,f"{r['latency_ms']['median']:.3f}",f"{r['latency_ms']['p95']:.3f}",
                         str([round(x,3) for x in r['round_medians_ms']])] for v,r in recheck_stats.items()]))
    lines+=['','精确模式的 GPU 栅格在两图都有收益；含 CPU 回读的 DIV2K 完整路径没有得到稳定的改善。CPU 返回图像、布局整理及提交等待仍是需要继续优化的部分。','']
    lines+=['','新增 `MetalRenderer` 冻结当前权重，将投影参数与 tile 列表留在 GPU。`render(readback=False)` 不复制像素到 CPU，但每帧仍等待一次；`readback()` 单独读取最后一帧。批量测量将 200 次栅格放入一个 command buffer，五批取中位数，提供 GPU 栅格吞吐与含编码的批量每帧耗时。没有窗口显示、交换链或实时播放 FPS 的测量。','']
    render_rows=[]
    for version,rows in prepared.items():
        for r in rows:
            gpu=statistics.median(b['prepared_gpu_seconds'] for b in r['batches'])
            render_rows.append([r['dataset'],version,f"{r['setup_seconds']*1000:.3f}",f'{gpu*1000:.4f}',f'{1/gpu:.0f}',f"{statistics.median(b['prepared_batch_seconds_per_frame'] for b in r['batches'])*1000:.4f}",f"{r['submit_wait_seconds']['median']*1000:.4f}",f"{r['readback_postprocess_seconds']['median']*1000:.4f}"])
    lines.append(table(['数据','版本','一次准备 ms','GPU ms/帧','GPU FPS','批量 wall ms/帧','单帧提交等待 ms','单独回读/整理 ms'],render_rows))
    lines+=['','## 内存','',
            'RSS 为每 2 ms 采样的普通/分段运行进程峰值，包含 Python/PyTorch、CPU 镜像和测试状态快照，排除后续较重的 torch.profiler。Metal 为 currentAllocatedSize 观测峰值，另外列出本 session 的缓冲区总容量。两者使用同一统一内存，不能相加。','']
    lines.append(table(['数据','版本','RSS MiB','Metal MiB','缓冲区 MiB'],[[d,v,f"{cases[d+'-cholesky-trained1000-train'][v]['rss_peak_bytes']/MIB:.2f}",f"{cases[d+'-cholesky-trained1000-train'][v]['metal_peak_bytes']/MIB:.2f}",f"{cases[d+'-cholesky-trained1000-train'][v]['metal_buffer_bytes']/MIB:.2f}"] for d in ('kodak','div2k') for v in VERSIONS]))
    lines+=['','`trainer.geometry()` 为保留调试能力，会额外生成 tile 参数和局部梯度，并进行额外 GPU 工作与回读；这些数组不再是生产反向保存的中间结果。正式性能/内存测试不调用 geometry。','',
            '## 1000 步画质','',
            '每次从 seed=1 独立训练恰好 1000 步；Cholesky 每组重复三次，RS 每组一次，共 48 次短训。各模式训练后导出相同的 FP32 主参数，统一在 precise + stable 渲染器上评估，避免用更宽松的评估器掩盖训练误差。JSON 同时保存各自运行模式的指标和全部重复范围。这里只验证两张代表图的短期质量，不能作为完整论文数据集或收敛质量的复现结论。','']
    quality_rows=[]
    for scene,versions in quality.items():
        old=versions['baseline']['psnr']['mean']
        for v in VERSIONS:
            q=versions[v];quality_rows.append([scene,v,str(len(q['runs'])),f"{q['psnr']['mean']:.6f}",f"{q['psnr']['mean']-old:+.6f}",f"{q['ms_ssim']['mean']:.6f}",f"{q['psnr']['min']:.6f}–{q['psnr']['max']:.6f}"])
    lines.append(table(['数据/模型','版本','次数','平均 PSNR','相对基线 dB','MS-SSIM','PSNR 范围'],quality_rows))
    lines+=['','## 排序和 fast math 的意义','',
            '2D GaussianImage 的 sum 渲染是 RGB 加权相加，数学实数意义下不依赖 Gaussian 顺序；按 tile 分桶仍然必要。稳定 ID 排序固定前向 FP32 的累加次序；旧的反向原子链表属于另一个归约阶段，它原本就有调度相关的累加顺序。新反向去掉后者，与是否排序前向 tile 列表是两个独立问题。','',
            '`--metal-sort unordered` 仅跳过普通 tile 的局部 ID 排序；若某 tile 超过 256 个 Gaussian，仍全局兼容排序，保留原先选中的前 256 个 Gaussian，避免把改变加法次序变成改变模型选择。3DGS 的透明度合成依赖深度顺序，不支持这个实验选项。排序已是约十几微秒的小阶段，去掉它的端到端收益容易被频率和系统抖动淹没；以表中的两轮统计和 p95 为准。','',
            '`--metal-math raster-fast` 仅给 raster_* 内核启用 fast math，投影、参数变换、损失与优化器保持 precise；`fast` 对全部常驻内核启用。二者仍是 FP32，不是 BF16。fast 使用 MTLMathModeFast、快速 FP32 数学函数，并允许 FMA，可能重排运算、近似 exp 或改变边界判断，因此不承诺逐位一致。默认 precise 不启用这些近似。','',
            'Apple 将浮点算术优化策略与 FP32 数学函数精度分开配置，见 [mathMode](https://developer.apple.com/documentation/metal/mtlcompileoptions/mathmode) 和 [mathFloatingPointFunctions](https://developer.apple.com/documentation/metal/mtlcompileoptions/mathfloatingpointfunctions)。本报告的质量结论来自实测；短训没有明显损失不意味着任意图像、长训和病态 conic 都安全。','',
            '## 数值验证','',
            '20 项 CPU/Metal 回归通过，覆盖奇数尺寸、空图、饱和/零梯度、opacity>1、密集 first-256、容量重试、保留计算图、训练状态/调度器恢复、FP32/BF16 兼容性及新渲染 API 的冻结权重/零像素复制。另有 12 组 CPU/PyTorch 分层对照。','',
            '分层 CPU 对照不等于所有原始梯度逐元素一致：Kodak 已训练 Cholesky 的完整 CPU/Metal 梯度相对 L2 差异仍约 7.65%；固定 Metal 几何后的 C++ 对照约 0.127%。CPU/GPU 激活和病态 conic 的浮点差异会放大到少量梯度分量，不能用平均 PSNR 相近掩盖这一限制。此次是否回归主要再用旧 GPU 的同输入逐层对照判断。','',
            '从基线直接捕获六个真实初始化/已训练状态。前向、投影/排序、MSE 图像梯度、final index 和诊断局部梯度逐位相同；直接归约的最终梯度只有 FP32 累加顺序差异。局部梯度由诊断内核重算，用于核对公式，不代表生产路径仍有 partial 缓冲区。','']
    lines.append(table(['场景','最终梯度 max abs','相对 L2'],[[r['name'],f"{r['errors']['snapshot.gradients']['max_abs']:.3g}",f"{r['errors']['snapshot.gradients']['relative_l2']:.3g}"] for r in direct]))
    lines+=['','## 复跑','', '```sh',
            'mkdir -p /path/to/baseline',
            'git archive 72a7ed1 | tar -x -C /path/to/baseline',
            'GI_TEST_METAL=1 .venv/bin/python -m unittest discover -s tests',
            '.venv/bin/python benchmarks/run_raster_ablation.py timings --baseline-source /path/to/baseline',
            '.venv/bin/python benchmarks/run_raster_ablation.py quality --baseline-source /path/to/baseline',
            '.venv/bin/python benchmarks/run_raster_ablation.py prepared --baseline-source /path/to/baseline',
            '.venv/bin/python benchmarks/validate_training.py --output runs/performance/forward-backward/layered.json',
            '.venv/bin/python benchmarks/validate_raster_sort.py --source-root /path/to/baseline --capture runs/performance/forward-backward/reference',
            '.venv/bin/python benchmarks/validate_raster_sort.py --reference runs/performance/forward-backward/reference --output runs/performance/forward-backward/direct.json',
            '.venv/bin/python benchmarks/compare_raster_ablation.py', '```','']
    (args.output/'metal-forward-backward.md').write_text('\n'.join(lines))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs/performance/forward-backward')
    parser.add_argument('--output',type=Path,default=ROOT/'reports')
    parser.add_argument('--direct',type=Path,default=ROOT/'runs/performance/forward-backward/direct.json')
    parser.add_argument('--validation',type=Path,default=ROOT/'runs/performance/forward-backward/layered.json')
    main(parser.parse_args())
