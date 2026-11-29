"""Audit and export the completed run without changing its measured driver/source."""
import csv
import json
import math
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from benchmarks.continuations import paper_20261129 as driver
from benchmarks.paper_full_suite import save,sha256


def main():
    root=driver.DEFAULT
    manifest=driver.verify(root)
    comparison=driver.load(root/'comparison.json')
    inference=driver.load(root/'inference-reuse/summary.json')
    details=driver.load(root/'completed-results-20261129.json')
    assert comparison['complete'] and comparison['measurement_stages']==30
    assert inference['complete']
    assert len(details['groups'])==60
    records=[]
    for stage in manifest['stages']:
        folder=Path(stage['output'])
        summary=driver.load(folder/'summary.json')
        assert summary['measurements_complete'] and summary['full_corpus']
        assert len(summary['records'])==stage['scenes']
        expected={(dataset,kind,Path(image['path']).stem) for dataset in stage['datasets']
                  for kind in stage['models'] for image in manifest['datasets'][dataset]}
        actual=set()
        for row in summary['records']:
            scene=folder/row['dataset']/row['model']/Path(row['image']).stem
            record=driver.load(scene/'measurement.json')
            key=(row['dataset'],row['model'],Path(row['image']).stem)
            assert key not in actual; actual.add(key)
            image=next(p for p in manifest['datasets'][row['dataset']] if Path(p['path']).name==row['image'])
            assert record['complete'] and record['role']=='measure'
            assert record['identity']['code_sha256']==manifest['code_sha256']
            assert record['identity']['runtime']==manifest['runtime']
            assert record['identity']['image_sha256']==image['sha256']
            assert sha256(scene/'gaussian_model.pth.tar')==record['checkpoint_sha256']
            cfg=record['identity']['config']
            assert cfg['iterations']==50000 and cfg['points']==stage['points'] and not cfg['quantized']
            assert cfg['raster_semantics']=='upstream-first-256'
            phases=record['phases']; train=phases['training']
            assert train['steps']==50000 and abs(train['final_lr']-.00025)<1e-12
            assert len(train['blocks'])==10
            assert all(b['first']==1+i*5000 and b['last']==(i+1)*5000 and b['seconds']>0
                       for i,b in enumerate(train['blocks']))
            assert all(math.isfinite(v) for v in [train['loop_seconds'],
                       phases['quality']['psnr'],phases['quality']['ms_ssim'],phases['paper_timing']['fps']])
            assert train['loop_seconds']>0 and phases['paper_timing']['repeats']==100
            records.append((stage['profile'],record))
        assert actual==expected
    inference_records=[]
    for job in driver.inference_jobs(root,manifest):
        assert driver.valid_evaluation(job,manifest)
        record=driver.load(Path(job['destination']))
        assert record['training_steps']==0 and set(record['variants'])==set(driver.VARIANTS)
        assert all(math.isfinite(v[k]) for v in record['variants'].values() for k in ('fps','seconds_per_frame'))
        inference_records.append(record)
    assert len(records)==2580 and len(inference_records)==344
    image_paths={p['path']:p['sha256'] for values in manifest['datasets'].values() for p in values}
    assert all(sha256(Path(path))==digest for path,digest in image_paths.items())
    option=[]
    for profile in details['complete_profiles']:
        rows=[r for r in comparison['option_comparisons'] if r['profile']==profile]
        ds=[r for r in details['groups'] if r['profile']==profile]
        official=[r for r in comparison['paper_comparisons'] if r['profile']==profile]
        option.append(dict(profile=profile,training_speedup_min=min(r['training_speedup'] for r in rows),
             training_speedup_max=max(r['training_speedup'] for r in rows),
             training_speed_vs_paper_min=min(r['training_speed_vs_paper'] for r in official),
             training_speed_vs_paper_max=max(r['training_speed_vs_paper'] for r in official),
             psnr_delta_current_min=min(r['psnr_delta'] for r in rows),
             psnr_delta_current_max=max(r['psnr_delta'] for r in rows),
             ms_ssim_delta_current_min=min(r['ms_ssim_delta'] for r in rows),
             ms_ssim_delta_current_max=max(r['ms_ssim_delta'] for r in rows),
             worst_image_psnr_delta=min(r['worst_image_psnr_delta_current'] for r in ds),
             images_losing_over_01db=sum(r['images_losing_over_01db'] for r in ds)))
    paired=[]
    for profile in driver.SOURCES:
        selected=[r for r in inference_records if r['job']['profile']==profile]
        for variant in ('stable-render','precise-render'):
            ratios=[r['variants'][variant]['fps']/r['variants']['fast-reference']['fps'] for r in selected]
            delta=lambda metric:[r['variants'][variant]['quality'][metric]-
                                 r['variants']['fast-reference']['quality'][metric] for r in selected]
            paired.append(dict(profile=profile,variant=variant,images=len(selected),
                  fps_ratio_geomean=statistics.geometric_mean(ratios),
                  max_abs_psnr_delta=max(map(abs,delta('psnr'))),
                  max_abs_ms_ssim_delta=max(map(abs,delta('ms_ssim')))))
    audit=dict(training_profiles=15,training_scenes=len(records),training_steps=50000*len(records),
       measurement_stages=30,paper_groups=60,inference_checkpoints=len(inference_records),
       inference_measurements=3*len(inference_records),inference_training_steps=0,
       training_loop_hours=sum(r['phases']['training']['loop_seconds'] for _,r in records)/3600,
       measured_source_sha256=manifest['code_sha256'],driver_sha256=sha256(Path(driver.__file__)),
       checkpoint_hashes_verified=True,image_hashes_verified=len(image_paths),
       finite_final_metrics=True,all_50000_steps_and_final_lr_verified=True,
       all_training_block_ranges_verified=True,
       skipped=['autograd','uncached-activations','spin-wait','auxiliary diagnostics','quantization/QAT/codec'],
       limitations=['Final metrics and recorded block timings audited; no per-step finite-gradient diagnostic was run.',
                    'Dense CPU compatibility sorting is permitted to preserve original first-256 semantics; no per-step path counters were collected.',
                    'Sequential single-seed training measurements cannot establish statistical significance of small speed differences.'])
    out=ROOT/'reports/paper-final-results-20261129'
    save(out.with_suffix('.json'),dict(audit=audit,options=option,paper_comparisons=comparison['paper_comparisons'],
          per_image_quality_extrema=details['groups'],inference_groups=inference['groups'],inference_paired=paired))
    for suffix,rows in [('training',details['groups']),('inference',inference['groups']),('options',option)]:
        with Path(str(out)+'-'+suffix+'.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    lines=['# 完整论文对照结果（2026-11-29）','','15 个配置 × 172 张图 × 50,000 步 = **2,580 张、1.29 亿步**；30/30 测量阶段完成。',
           '另有 **344 份既有权重 × 3 种推理设置 = 1,032 项推理测量**，未重复训练。',
           f"训练循环累计 {audit['training_loop_hours']:.2f} 小时（不等于总墙钟时间）；autograd 的历史部分结果不计入。",'',
           '结论：训练速度优先选 fast-combined；数值保守选 current。推理保留 fast exp，排序保持 unordered 默认，stable 可选。',
           'fast-combined 四组训练均最快，但逐图最差 PSNR 下降 0.44719 dB，172 张中 16 张下降超过 0.1 dB；不自动替换保守默认。',
           '训练配置为一次完整单种子测量，不把百分之一左右的差异当成确定收益。', '',
           '## 全部训练配置相对 current', '',
           '加速倍数 = current 耗时 / 本配置耗时；范围来自四个论文分组；质量差是组均值之差。', '',
           '|配置|训练加速范围|PSNR差/dB|MS-SSIM差|最差单图PSNR差/dB|下降>0.1dB张数/172|',
           '|---|---:|---:|---:|---:|---:|']
    for r in option:
        lines.append(f"|{r['profile']}|{r['training_speedup_min']:.3f}–{r['training_speedup_max']:.3f}×|{r['psnr_delta_current_min']:+.5f}～{r['psnr_delta_current_max']:+.5f}|{r['ms_ssim_delta_current_min']:+.7f}～{r['ms_ssim_delta_current_max']:+.7f}|{r['worst_image_psnr_delta']:+.5f}|{r['images_losing_over_01db']}|")
    lines+=['','## 所有 60 个论文分组', '',
      '论文参照仅为 Table 1 的 Kodak/DIV2K X2 Cholesky 70K，以及 Table 3 的 Kodak Cholesky/RS 30K。',
      '原文：https://arxiv.org/html/2403.08551v5 。M4/Metal 完整 CPU 输出与论文 V100/CUDA 存在硬件和输出同步差异；以下仅为报告值对照。','',
      '|配置|分组|训练秒|论文训练秒|训练加速|FPS|论文FPS占比|PSNR|PSNR差|MS-SSIM|MS-SSIM差|',
      '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in comparison['paper_comparisons']:
        o=r['observed']; ref=r['paper'];group=r['group']+f"/{r['points']//1000}K"
        lines.append(f"|{r['profile']}|{group}|{o['mean_training_seconds']:.2f}|{ref['training_seconds']:.2f}|{r['training_speed_vs_paper']:.3f}×|{o['mean_image_fps']:.1f}|{r['fps_percent_of_paper']:.1f}%|{o['mean_psnr']:.5f}|{r['psnr_delta_db']:+.5f}|{o['mean_ms_ssim']:.7f}|{r['ms_ssim_delta']:+.7f}|")
    lines+=['','## 同权重推理测试','','每份 checkpoint 在同一新进程内轮换三种设定顺序；每种设定一次画质评估后计时 100 次完整模型调用。',
      '以下 FPS 为图像 FPS 算术均值，质量改变量和相对加速用同一权重的 fast-reference 作参照。','',
      '|权重|分组|fast/unordered FPS|fast/stable FPS|precise/stable FPS|stable 成对速度比|precise 成对速度比|',
      '|---|---|---:|---:|---:|---:|---:|']
    groups={}
    for r in inference['groups']:
        groups.setdefault((r['profile'],r['table'],r['dataset'],r['model']),{})[r['variant']]=r
    for key,values in groups.items():
        profile,table,ds,kind=key; f=values['fast-reference'];s=values['stable-render'];p=values['precise-render']
        group=f"{ds}/{kind}/{'70K' if table=='table1' else '30K'}"
        lines.append(f"|{profile}|{group}|{f['fps']:.1f}|{s['fps']:.1f}|{p['fps']:.1f}|{s['paired_fps_ratio_geomean']:.4f}×|{p['paired_fps_ratio_geomean']:.4f}×|")
    lines+=['','|权重|推理设置|172张成对速度几何均值|最大单图PSNR绝对差/dB|最大单图MS-SSIM绝对差|',
            '|---|---|---:|---:|---:|']
    for r in paired:
        lines.append(f"|{r['profile']}|{r['variant']}|{r['fps_ratio_geomean']:.4f}×|{r['max_abs_psnr_delta']:.3e}|{r['max_abs_ms_ssim_delta']:.3e}|")
    lines+=['','stable 排序在 current 权重下整体约慢 2.6%，fast-combined 权重下约快 0.9%，没有一致优势；保留可选。',
            'precise 指数在两套权重下整体约慢 7.3% / 3.7%，未表现出有意义的画质收益；fast exp 默认合理。',
            '这类推理误差小于 1e-6 dB；训练累计更新产生的逐图变化与之是不同量级。', '',
            '## 光栅与配置建议','',
            '- balanced 比 legacy-raster 的四组训练快约 9.8%–18.0%；保留组合收益。',
            '- ellipse-only 在两个 Kodak 30K 分组快约 3.6%–4.3%，DIV2K 70K 快约 0.8%，Kodak 70K 慢约 1.7%；适合保留为可选。',
            '- subgroup16-only 和 ballot-only 均未超过 balanced；不建议单独作为默认。',
            '- batch 16 优于 1/4/8；BF16 的此实现更慢；raster-fast 没有速度收益。stable-reduction 与默认基本持平。',
            '- fast-combined + ellipse-only 尚未联合训练测量，不能直接相乘推算收益。', '',
            '## 完整性和解释范围','',
            '已核对全部 2,580 份 checkpoint SHA-256、124 张原图 SHA-256、测量源哈希及运行时；',
            '全部完成 50,000 步、最终学习率 0.00025、10 个连续 5,000 步计时块，最终 PSNR/MS-SSIM/FPS 均为有限数。',
            '全部 344 项推理结果通过来源权重、原始测量、驱动版本及图片哈希校验。',
            '本次没有运行每步梯度/路径诊断，不能据此宣称每一步都没有兼容性分支。密集 tile 的 CPU 兼容排序属于保留原前 256 语义的设计路径。',
            '后期半径/交点增长造成的训练变慢按正常工作量变化理解，不单凭此认定回退。',
            '量化/QAT/codec 不在本次测试范围；所有主线仍保持 upstream-first-256 语义。', '',
            '原始结果目录：`runs/paper-mainline-options-20261127/`。本报告只读取结果，不启动训练或修改任何测量数据。']
    out.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(audit,indent=2)); print(out.with_suffix('.md'))


if __name__=='__main__':
    main()
